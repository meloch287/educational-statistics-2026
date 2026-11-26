"""Reproducible SibFU debt-resolution analysis, without an expulsion target.

Notebook: from analyze_sfu import run_analysis
          results = run_analysis("sfu_results", "sfu_results")
The code uses fixed models and a fixed cohort holdout, without test-set tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import fisher_exact
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.proportion import proportion_confint

from collect_sfu import (COMMIT, CSV_NAME, PAPER, SOURCES, collect,
                         load_verified, save_json, validate_data)

SEED = 20261130
TARGET_NAME = "debt_unresolved_after_first_retake"
TARGET_FIELDS = ["num_debts_graded_exams_after_first_retakes_previous_sem",
                 "num_debts_pass/fail_exams_after_first_retakes_previous_sem"]
CATEGORICAL = ["year_of_study", "semester", "gender", "int_status", "faculty",
               "funding_type", "program_level"]
SOURCE_FEATURES = CATEGORICAL + [
    "GPA_previous_sem", "num_debts_graded_exams_previous_sem",
    "num_debts_pass/fail_exams_previous_sem", "num_courses_previous_sem",
    "active_clicks_week_18_previous_sem", "effective_clicks_week_18_previous_sem",
    "score_week_18_previous_sem", "downtime_week_18_previous_sem",
    "active_clicks_week_4", "effective_clicks_week_4", "score_week_4", "downtime_week_4",
]
FEATURE_LABELS = {
    "GPA_previous_sem": "Средний балл до пересдач", "GPA_zero": "Нулевой средний балл",
    "initial_debt_count": "Число исходных долгов", "num_courses_previous_sem": "Число дисциплин",
    "year_of_study": "Курс обучения", "semester": "Семестр", "faculty": "Факультет",
    "funding_type": "Финансирование", "gender": "Пол", "int_status": "Иностранный студент",
    "program_level": "Уровень программы", "active_clicks_week_18_previous_sem": "LMS: активность прошлого семестра",
    "effective_clicks_week_18_previous_sem": "LMS: результативные действия прошлого семестра",
    "score_week_18_previous_sem": "LMS: балл прошлого семестра",
    "downtime_week_18_previous_sem": "LMS: неактивность прошлого семестра",
    "active_clicks_week_4": "LMS: активность к неделе 4",
    "effective_clicks_week_4": "LMS: результативные действия к неделе 4",
    "score_week_4": "LMS: балл к неделе 4", "downtime_week_4": "LMS: неактивность к неделе 4",
}


def make_target(df):
    values = df[TARGET_FIELDS].apply(pd.to_numeric, errors="raise")
    if values.isna().any().any() or (values < 0).any().any():
        raise ValueError("Target debts must be observed non-negative counts, not missing values")
    return values.sum(axis=1).gt(0).astype(int).rename(TARGET_NAME)


def make_features(df):
    """Explicit allowlist: changing any unlisted future field cannot change X."""
    x = df[SOURCE_FEATURES].copy()
    x["initial_debt_count"] = (x.pop("num_debts_graded_exams_previous_sem") +
                               x.pop("num_debts_pass/fail_exams_previous_sem"))
    x["GPA_zero"] = x.GPA_previous_sem.eq(0).astype(int)
    for name in CATEGORICAL:
        x[name] = x[name].astype(str)
    return x


def split_cohorts(df):
    if set(df.ac_year.unique()) != {1, 2}:
        raise ValueError("Expected exactly the two documented academic-year codes 1 and 2")
    train, test = df.ac_year.eq(1), df.ac_year.eq(2)
    shared = len(set(df.loc[train, "code"]) & set(df.loc[test, "code"]))
    if shared:
        raise ValueError("Student code overlaps between cohorts")
    return train, test, {
        "train_ac_year_code": 1, "test_ac_year_code": 2,
        "train_n": int(train.sum()), "test_n": int(test.sum()),
        "shared_student_codes": shared, "calendar_mapping_verified": False,
        "split_description": "Годовая когорта с кодом 1 -> независимая годовая когорта с кодом 2",
        "observed_academic_years_as_published": ["2022/2023", "2023/2024"],
        "limitation": "README не задаёт соответствие ac_year=1/2 календарным годам. Хронологическое направление не доказано; это проверка переноса между кодированными годовыми когортами.",
    }


def temporal_audit(df, output_dir):
    """Written before any model fitting, independently of model performance."""
    train, test, audit = split_cohorts(df)
    audit.update({
        "source_commit": COMMIT, "source_sha256": SOURCES[CSV_NAME], "paper": PAPER,
        "prediction_point": "Конец недели 4 текущего семестра, до первой пересдачи",
        "timing_evidence": "Статья, раздел 2.4: первые пересдачи обычно после недели 8; для комиссии по долгам двухсеместровой давности срок иной. Здесь анализируется только первая пересдача долгов предыдущего семестра.",
        "GPA_evidence": "README: GPA_previous_sem - GPA in the immediately preceding semester, before retakes. Следовательно, прошлый средний балл не является GPA после целевой пересдачи.",
        "GPA_zero": "Нулевые значения неоднозначны. В модели для них предусмотрен индикатор.",
        "target_definition": "1, если сумма двух опубликованных счетчиков долгов после первой пересдачи >0; иначе 0",
        "not_expulsion": True,
        "excluded": ["code", "ac_year as predictor", "num_dismissals",
                     "all after_first / after_second columns", "all prop_debts ratios",
                     "current LMS weeks after 4", "age (undocumented transformation)",
                     "administrative history without a confirmed snapshot date"],
        "source_predictors": SOURCE_FEATURES,
        "no_future_fields": all("after_first" not in c and "after_second" not in c for c in SOURCE_FEATURES),
        "publication_comparison": "CSV yields 6803 unresolved first-retake outcomes, while article describes a 6387-record subgroup. No attempt to invent the missing Dropout target is made.",
        "model_selection": "Все алгоритмы и гиперпараметры заданы до оценки на тесте; порог 0.5. Тест не используется для подбора.",
    })
    save_json(Path(output_dir) / "temporal_audit.json", audit)
    return train, test, audit


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    corrected = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty_like(corrected)
    result[order] = corrected
    return result


def compare_groups(exposed, reference):
    """Unadjusted risk difference with Newcombe-Wilson 95% interval."""
    n1, n0 = len(exposed), len(reference)
    if not n1 or not n0:
        raise ValueError("Both prespecified comparison groups must be nonempty")
    a, c = int(np.sum(exposed)), int(np.sum(reference))
    p1, p0 = a / n1, c / n0
    l1, u1 = proportion_confint(a, n1, alpha=0.05, method="wilson")
    l0, u0 = proportion_confint(c, n0, alpha=0.05, method="wilson")
    difference = p1 - p0
    return {"exposed_n": n1, "reference_n": n0, "exposed_events": a, "reference_events": c,
            "exposed_risk": p1, "reference_risk": p0, "risk_difference": difference,
            "risk_difference_ci_low": float(difference - np.sqrt((p1 - l1)**2 + (u0 - p0)**2)),
            "risk_difference_ci_high": float(difference + np.sqrt((u1 - p1)**2 + (p0 - l0)**2)),
            "p_value_two_sided": float(fisher_exact([[a, n1 - a], [c, n0 - c]]).pvalue)}


def test_hypotheses(df, y, p5=None):
    debts = df.num_debts_graded_exams_previous_sem + df["num_debts_pass/fail_exams_previous_sem"]
    early = df.active_clicks_week_4_previous_sem
    valid = df.GPA_previous_sem.gt(0)
    definitions = [
        ("H1", "Активность к 4-й неделе и доля с GPA не ниже 4",
         "LMS к 4-й неделе ≥ 1", "LMS к 4-й неделе < 1",
         valid & early.ge(1), valid & early.lt(1), "positive"),
        ("H2", "Высокий предыдущий GPA связан с меньшей долей непогашенных долгов",
         "GPA >=4", "0<GPA<4", df.GPA_previous_sem.ge(4),
         df.GPA_previous_sem.gt(0) & df.GPA_previous_sem.lt(4), "negative"),
        ("H3", "Три и более исходных долга связаны с большей долей непогашенных долгов",
         "Исходных долгов >=3", "Исходных долгов 1-2", debts.ge(3), debts.between(1, 2), "positive"),
        ("H4", "Предыдущая LMS-активность не ниже среднего группы связана с меньшей долей непогашенных долгов",
         "active_clicks_week_18_previous_sem >=1", "Наблюдаемое значение <1",
         df.active_clicks_week_18_previous_sem.ge(1),
         df.active_clicks_week_18_previous_sem.notna() & df.active_clicks_week_18_previous_sem.lt(1), "negative"),
    ]
    rows = []
    for code, statement, exposed_label, reference_label, exposed, reference, direction in definitions:
        event = df.GPA_previous_sem.ge(4) if code == "H1" else y
        rows.append({"hypothesis": code, "outcome": "GPA ≥ 4" if code == "H1" else "D1 > 0", "statement": statement, "sample": "training_ac_year_code_1",
                     "exposed_definition": exposed_label, "reference_definition": reference_label,
                     "expected_direction": direction, "excluded_n": int((~(exposed | reference)).sum()),
                     **compare_groups(event[exposed].to_numpy(), event[reference].to_numpy())})
    result = pd.DataFrame(rows)
    raw = list(result.p_value_two_sided)
    if p5 is not None:
        raw.append(p5)
    result["p_value_holm"] = holm_adjust(raw)[:len(result)]
    result["p_value_holm_display"] = result.p_value_holm.map(
        lambda p: "<1e-300 (численное обнуление)" if p == 0 else f"{p:.4g}")
    result["significant_after_holm"] = result.p_value_holm.lt(0.05)
    result["interpretation"] = "При сравнении не учтены возможные различия между семестрами и факультетами. Причинная связь не установлена."
    return result


def metric_values(y, probability):
    prediction = np.asarray(probability) >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {"roc_auc": roc_auc_score(y, probability),
            "average_precision": average_precision_score(y, probability),
            "balanced_accuracy": balanced_accuracy_score(y, prediction),
            "f1": f1_score(y, prediction, zero_division=0),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction, zero_division=0),
            "brier": brier_score_loss(y, probability),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def model_pipeline(estimator, numeric):
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                              ("scale", StandardScaler())]), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def run_models(x_train, y_train, x_test, y_test):
    numeric = [c for c in x_train if c not in CATEGORICAL]
    algorithms = {
        "Dummy_prior": DummyClassifier(strategy="prior"),
        "LogisticRegression": LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000,
                                                   random_state=SEED),
        "DecisionTree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                                                class_weight="balanced", random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=30,
                                                class_weight="balanced", max_features="sqrt",
                                                n_jobs=2, random_state=SEED),
    }
    rows, predictions, fitted = [], {}, {}
    for name, estimator in algorithms.items():
        model = model_pipeline(estimator, numeric)
        start = time.perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        probability = model.predict_proba(x_test)[:, 1]
        predict_seconds = time.perf_counter() - start
        rows.append({"model": name, "train_n": len(y_train), "test_n": len(y_test),
                     "train_prevalence": float(y_train.mean()), "test_prevalence": float(y_test.mean()),
                     "threshold": 0.5, **metric_values(y_test, probability),
                     "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
        predictions[name] = probability
        fitted[name] = model
    return pd.DataFrame(rows), pd.DataFrame(predictions, index=x_test.index), fitted


def rate_table(df, y, factor):
    rows = []
    for (cohort, level), indices in pd.DataFrame({"ac_year": df.ac_year, "factor": factor}).groupby(
            ["ac_year", "factor"], observed=True).groups.items():
        values = y.loc[indices]
        low, high = proportion_confint(int(values.sum()), len(values), method="wilson")
        rows.append({"ac_year": cohort, "group": str(level), "n": len(values),
                     "unresolved_n": int(values.sum()), "unresolved_rate": float(values.mean()),
                     "ci_low": float(low), "ci_high": float(high)})
    return pd.DataFrame(rows)


def plot_results(output, composition, rates, metrics, importance):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 120, "savefig.dpi": 180})
    colors = ["#252525", "#bcbcbc"]
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{'Обучение' if r.ac_year == 1 else 'Тест'}\n{'Осень' if r.semester == 1 else 'Весна'}" for r in composition.itertuples()]
    ax.bar(labels, composition.resolved_n, label="Долги погашены", color=colors[0])
    ax.bar(labels, composition.unresolved_n, bottom=composition.resolved_n,
           label="Долги сохраняются", color=colors[1])
    for i, r in enumerate(composition.itertuples()):
        ax.text(i, r.n + 70, f"n={r.n:,}".replace(",", " "), ha="center", fontsize=9)
    ax.set(ylabel="Число записей", title="СФУ: состав выборки по годовому коду и семестру")
    ax.legend(loc="upper left", frameon=False)
    fig.text(.5, .01, "Календарное соответствие годовых кодов не документировано. Исход - результат первой пересдачи.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(output / "01_cohort_composition.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, table, groups) in zip(axes, rates):
        for cohort, color in zip([1, 2], colors):
            current = table.loc[table.ac_year.eq(cohort)].set_index("group").reindex(groups)
            positions = np.arange(len(groups)) + (-.08 if cohort == 1 else .08)
            ax.errorbar(positions, 100 * current.unresolved_rate,
                        yerr=[100 * (current.unresolved_rate - current.ci_low),
                              100 * (current.ci_high - current.unresolved_rate)],
                        fmt="o-", capsize=3, color=color, label=f"Год: код {cohort}")
        ax.set_xticks(np.arange(len(groups)), groups)
        ax.set(ylabel="Непогашенные долги после пересдачи, %", xlabel=name)
        ax.grid(axis="y", alpha=.2); ax.legend(frameon=False)
    axes[0].set_title("Предшествующий средний балл")
    axes[1].set_title("Исходное число задолженностей")
    fig.text(.5, .01, "95% интервалы Уилсона. Только студенты с исходной задолженностью; ассоциации не являются причинными эффектами.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(output / "02_gpa_debts_outcome.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = ["Базовая частота", "Логистическая\nрегрессия", "Дерево", "Случайный лес"]
    for ax, measures in zip(axes, [("roc_auc", "average_precision"), ("balanced_accuracy", "f1")]):
        for j, measure in enumerate(measures):
            pos = np.arange(len(metrics)) + (j - .5) * .34
            ax.bar(pos, metrics[measure], width=.32, color=colors[j], label={
                "roc_auc": "ROC-AUC", "average_precision": "Average precision (AP)",
                "balanced_accuracy": "Balanced accuracy", "f1": "F1"}[measure])
        ax.set_xticks(np.arange(len(metrics)), labels); ax.set_ylim(0, 1)
        ax.legend(frameon=False); ax.grid(axis="y", alpha=.2)
    axes[0].set_title("Ранжирование риска"); axes[1].set_title("Классификация, порог 0,5")
    fig.suptitle("Проверка на годовой когорте с кодом 2")
    fig.tight_layout(); fig.savefig(output / "03_model_comparison.png"); plt.close(fig)

    top = importance.sort_values("importance_mean", ascending=False).head(12).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.feature.map(lambda c: FEATURE_LABELS.get(c, c)), top.importance_mean,
            xerr=top.importance_std, capsize=3, color=colors[0])
    ax.axvline(0, color="black", linewidth=.7)
    ax.set(xlabel="Падение AP при перестановке признака", title="Случайный лес: важность признаков на отложенной когорте")
    fig.text(.5, .01, "Пять перестановок; отрезки - стандартное отклонение, не доверительный интервал. Важность не означает причинность.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(output / "04_permutation_importance.png"); plt.close(fig)


def cohort_summary(df, y, output):
    composition = (df[["ac_year", "semester"]].assign(unresolved=y).groupby(["ac_year", "semester"])
                   .unresolved.agg(n="size", unresolved_n="sum").reset_index())
    composition["resolved_n"] = composition.n - composition.unresolved_n
    composition["unresolved_rate"] = composition.unresolved_n / composition.n
    composition.to_csv(output / "cohort_composition.csv", index=False)
    return composition


def run_analysis(data_dir, output_dir=None, cache_dir=None, p5=None):
    output = Path(output_dir or data_dir)
    output.mkdir(parents=True, exist_ok=True)
    if not (Path(data_dir) / "sources" / CSV_NAME).exists():
        collect(data_dir, cache_dir)
    df = load_verified(data_dir)
    quality = validate_data(df)
    save_json(output / "quality_report.json", quality)
    if not quality["critical_valid"]:
        raise ValueError("Critical data quality failure; inspect quality_report.json")
    y = make_target(df)
    train, test, audit = temporal_audit(df, output)
    x = make_features(df)
    save_json(output / "analysis_plan.json", {
        "target": TARGET_NAME, "positive_class": "Непогашенная задолженность после первой пересдачи",
        "negative_class": "Все исходные задолженности погашены после первой пересдачи",
        "prediction_point": audit["prediction_point"], "source_predictors": SOURCE_FEATURES,
        "model_features": x.columns.tolist(), "random_seed": SEED,
        "hyperparameter_search": False, "classification_threshold": .5,
        "hypothesis_sample": "Обучающая годовая когорта с кодом 1",
        "hypothesis_tests": "Четыре двусторонних теста Фишера, Holm, alpha=0.05; 95% интервалы Ньюкомба для разности рисков",
        "holm_family_size": 5 if p5 is not None else 4, "p_friedman": p5, "importance_model_prespecified": "RandomForest", "importance_scoring": "average_precision",
        "interpretation": "Ассоциации и переносимость прогноза; причинные эффекты не оцениваются.",
    })
    hypotheses = test_hypotheses(df.loc[train], y.loc[train], p5)
    hypotheses.to_csv(output / "hypotheses.csv", index=False)
    metrics, predictions, models = run_models(x.loc[train], y.loc[train], x.loc[test], y.loc[test])
    metrics.to_csv(output / "model_metrics.csv", index=False)
    predictions.insert(0, TARGET_NAME, y.loc[test])
    predictions.insert(0, "code", df.loc[test, "code"])
    predictions.to_csv(output / "holdout_predictions.csv", index=False)
    permutation = permutation_importance(models["RandomForest"], x.loc[test], y.loc[test],
                                         scoring="average_precision", n_repeats=5, random_state=SEED,
                                         n_jobs=2)
    importance = pd.DataFrame({"feature": x.columns, "importance_mean": permutation.importances_mean,
                               "importance_std": permutation.importances_std})
    importance.to_csv(output / "permutation_importance.csv", index=False)
    composition = cohort_summary(df, y, output)
    gpa = pd.cut(df.GPA_previous_sem, bins=[0, np.nextafter(0., 1.), 3.5, 4, 4.5, 5.01], right=False,
                 labels=["0", "(0;3,5)", "[3,5;4)", "[4;4,5)", "[4,5;5]"])
    debt_count = df.num_debts_graded_exams_previous_sem + df["num_debts_pass/fail_exams_previous_sem"]
    debts = pd.cut(debt_count, bins=[0, 1, 2, 4, 8, np.inf], labels=["1", "2", "3-4", "5-8", "9+"])
    gpa_rates, debt_rates = rate_table(df, y, gpa), rate_table(df, y, debts)
    gpa_rates.to_csv(output / "gpa_outcome_rates.csv", index=False)
    debt_rates.to_csv(output / "debt_outcome_rates.csv", index=False)
    subgroup_rows = []
    for name, model in models.items():
        for semester in [1, 2]:
            mask = test & df.semester.eq(semester)
            subgroup_rows.append({"model": name, "semester": semester, "n": int(mask.sum()),
                                  "prevalence": float(y[mask].mean()),
                                  **metric_values(y[mask], predictions.loc[mask, name])})
    pd.DataFrame(subgroup_rows).to_csv(output / "model_metrics_by_semester.csv", index=False)
    plot_results(output, composition,
                 [("GPA до пересдач", gpa_rates, list(gpa.cat.categories)),
                  ("Число долгов до пересдач", debt_rates, list(debts.cat.categories))], metrics, importance)
    summary = {"source_commit": COMMIT, "source_sha256": SOURCES[CSV_NAME],
               "rows": len(df), "unique_codes": int(df.code.nunique()), "source_columns": len(df.columns),
               "feature_count": len(x.columns), "positive_n": int(y.sum()), "positive_rate": float(y.mean()),
               "split": audit, "models": metrics.to_dict("records"),
               "hypotheses": hypotheses.to_dict("records"),
               "package_versions": {"python": platform.python_version(), "pandas": pd.__version__,
                                    "numpy": np.__version__, "scipy": scipy.__version__,
                                    "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
               "limitations": ["Не факт отчисления, не средняя доля неуспевающих во всём университете.",
                   "Календарное направление кодов года не доказано: split нельзя выдавать за подтверждённую временную проверку.",
                   "Идентификаторы уникальны; возможное присутствие одного физического человека под разными кодами между годами проверить нельзя.",
                   "Отсутствие LMS-значения может отражать отсутствие записи или активности; заполнение пропусков и индикатор пропуска обучаются только на train.",
                   "Балансировка классов влияет на вероятности; без отдельной калибровки их нельзя выдавать за индивидуальную вероятность события.",
                   "Сильная неоднородность между годовыми кодами и семестрами; оценки по семестрам сохранены отдельно."]}
    save_json(output / "analysis_summary.json", summary)
    artifacts = [file for file in sorted(output.iterdir()) if file.is_file()
                 and file.name != "analysis_manifest.json"]
    save_json(output / "analysis_manifest.json", {
        "run_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "source_commit": COMMIT, "source_sha256": SOURCES[CSV_NAME],
        "files": [{"name": file.name, "bytes": file.stat().st_size,
                   "sha256": hashlib.sha256(file.read_bytes()).hexdigest()} for file in artifacts],
        "code": [{"name": name, "sha256": hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()}
                 for name in ["collect_sfu.py", "analyze_sfu.py"]],
    })
    return {"data": df, "target": y, "features": x, "metrics": metrics,
            "hypotheses": hypotheses, "importance": importance, "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed/sfu")
    parser.add_argument("--output")
    parser.add_argument("--cache")
    args = parser.parse_args()
    result = run_analysis(args.data_dir, args.output, args.cache)
    print(result["metrics"].to_string(index=False))
    print(result["hypotheses"][["hypothesis", "risk_difference", "risk_difference_ci_low",
                                "risk_difference_ci_high", "p_value_holm"]].to_string(index=False))
