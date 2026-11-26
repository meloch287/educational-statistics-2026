"""Download and audit the pinned public SibFU academic-retake dataset.

Notebook API: manifest = collect("sfu_results", cache_dir="source_cache")
             df = load_verified("sfu_results")
Only anonymous source data are used. The outcome is not an expulsion record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

COMMIT = "f4b4817c028dfd03a12a04264686759cbe4979e8"
REPOSITORY = "https://github.com/TaK-analytics/XAI-for-academic-failure-prediction"
PAPER = "https://doi.org/10.3390/educsci16060842"
CSV_NAME = "academic_retake_outcomes.csv"
README_NAME = "Academic retake outcomes_README.md"
SOURCES = {
    CSV_NAME: "7d9aa38e8dd0dafcaa7ab44a4272d948d46b5f969e0f9b15dcb16d5c8fa7483e",
    README_NAME: "20ba8bfa8fff2c413820666ab9069cd14041091cabddab491f03cebb40adff56",
}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def verify_sha256(path, expected):
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {Path(path).name}: {actual} != {expected}")
    return actual


def source_url(name):
    return ("https://raw.githubusercontent.com/TaK-analytics/"
            f"XAI-for-academic-failure-prediction/{COMMIT}/data/{quote(name)}")


def load_verified(data_dir):
    path = Path(data_dir) / "sources" / CSV_NAME
    verify_sha256(path, SOURCES[CSV_NAME])
    return pd.read_csv(path, dtype={"code": "string"})


def build_dictionary(df, readme):
    """Expand the source README templates to every exact CSV field name."""
    exact = {}
    for line in Path(readme).read_text(encoding="utf-8").splitlines():
        if not line.startswith("| "):
            continue
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(cells) == 3:
            name = cells[0].replace("<br>", "")
            exact[name] = (re.sub(r"<br>|\*", " ", cells[2]).strip(),
                           re.sub(r"<br>|\\", " ", cells[1]).strip())
    rows = []
    for name in df:
        description, declared_type = exact.get(name, ("", "numeric"))
        unit = "количество"
        period = "профиль; точная дата снимка не опубликована"
        eligibility = "не включено в выбранный набор признаков"
        notes = ""
        canonical = name.replace("downtime_sem2_week_", "downtime_week_")
        if name.startswith("downtime_sem2_week_"):
            canonical += "_2sem_prior"
            notes = "Сохранено исходное нетипичное имя; sem2 соответствует two semesters prior."
        match = re.fullmatch(r"(active_clicks|effective_clicks|score|downtime)_week_(\d+)(.*)", canonical)
        if match:
            kind, week, suffix = match.groups()
            period = ("предыдущий семестр" if suffix == "_previous_sem" else
                      "два семестра назад" if suffix == "_2sem_prior" else "текущий семестр")
            labels = {"active_clicks": "Количество взаимодействий с LMS",
                      "effective_clicks": "Количество результативных действий в LMS",
                      "score": "Средний балл по электронным курсам",
                      "downtime": "Продолжительность отсутствия активности в LMS"}
            description = f"{labels[kind]} к неделе {week}; {period}."
            unit = "недели" if kind == "downtime" else "отношение к среднему своей учебной группы"
            declared_type = "non-negative numeric; missing allowed"
            eligibility = "до первой пересдачи" if suffix or int(week) <= 4 else "поздний текущий показатель; исключён"
            if kind == "effective_clicks":
                notes += " Результативные действия: отправка задания, попытка теста и другие изменения содержимого курса."
        elif name.startswith("GPA"):
            unit = "баллы исходной пятибалльной системы; 0 - отдельное значение"
            notes = "По статье 0 означает отсутствие сданных экзаменов. В CSV есть 22 положительных значения <3; они сохранены."
        elif name.startswith("prop_"):
            unit = "доля несданных дисциплин от числа дисциплин семестра"
        elif name == "age":
            unit = "безразмерная монотонная трансформация в [0,1]"
            notes = "Не возраст в годах; формула преобразования не опубликована."
        elif name in {"code", "ac_year", "semester", "gender", "int_status", "faculty", "funding_type", "program_level"}:
            unit = "категория / код"
        if not match and ("previous_sem" in name or "2sem_prior" in name):
            period = "предыдущий семестр" if "previous_sem" in name else "два семестра назад"
            eligibility = "до первой пересдачи"
        if "after_first" in name or "after_second" in name:
            eligibility = "исход/последующий показатель; исключён из X"
        if name == "ac_year":
            notes = "Коды 1 и 2. Соответствие кодов календарным годам не документировано."
        if name == "num_dismissals":
            notes = "Число прошлых отчислений, не текущий и не будущий исход. Исключено из X."
        numeric = pd.api.types.is_numeric_dtype(df[name])
        rows.append({"field": name, "description": description,
                     "declared_type_and_codes": declared_type, "unit": unit,
                     "period": period, "temporal_role": eligibility, "notes": notes.strip(),
                     "missing_n": int(df[name].isna().sum()),
                     "unique_n": int(df[name].nunique()),
                     "observed_min": float(df[name].min()) if numeric else None,
                     "observed_max": float(df[name].max()) if numeric else None,
                     "documentation": source_url(README_NAME)})
    result = pd.DataFrame(rows)
    if result.description.eq("").any():
        raise ValueError("Undocumented columns: " + ", ".join(result.loc[result.description.eq(""), "field"]))
    return result


def validate_data(df):
    violations = []
    categories = {"ac_year": {1, 2}, "semester": {1, 2}, "gender": {0, 1},
                  "int_status": {0, 1}, "year_of_study": set(range(1, 7)),
                  "funding_type": {"SF", "TP", "TT"},
                  "program_level": {"Bachelor", "Specialist"}}
    for name, allowed in categories.items():
        invalid = ~df[name].isin(allowed)
        if invalid.any():
            violations.append({"field": name, "rule": "documented category", "n": int(invalid.sum())})
    for name in df.select_dtypes(include="number"):
        values = df[name].dropna()
        invalid = ~np.isfinite(values)
        if name.startswith(("num_", "GPA", "prop_", "active_", "effective_", "score_", "downtime_")):
            invalid |= values < 0
        if name.startswith("num_"):
            invalid |= values != np.floor(values)
        if name.startswith("GPA"):
            invalid |= values > 5
        if name.startswith("prop_") or name == "age":
            invalid |= (values < 0) | (values > 1)
        if invalid.any():
            violations.append({"field": name, "rule": "range/integrality/finite", "n": int(invalid.sum())})
    before = df.num_debts_graded_exams_previous_sem + df["num_debts_pass/fail_exams_previous_sem"]
    after = df.num_debts_graded_exams_after_first_retakes_previous_sem + df["num_debts_pass/fail_exams_after_first_retakes_previous_sem"]
    required = ["code", "ac_year", "semester", "GPA_previous_sem",
                "num_debts_graded_exams_after_first_retakes_previous_sem",
                "num_debts_pass/fail_exams_after_first_retakes_previous_sem"]
    report = {"rows": len(df), "columns": len(df.columns), "unique_codes": int(df.code.nunique()),
              "full_row_duplicates": int(df.duplicated().sum()),
              "feature_duplicates_without_code": int(df.drop(columns="code").duplicated().sum()),
              "duplicate_codes": int(df.code.duplicated().sum()),
              "missing_required": {k: int(df[k].isna().sum()) for k in required},
              "range_violations": violations,
              "no_debts_at_baseline": int(before.le(0).sum()),
              "debts_increased_after_first_retakes": int(after.gt(before).sum()),
              "debt_count_exceeds_courses": int(before.gt(df.num_courses_previous_sem).sum()),
              "GPA_zero_n": int(df.GPA_previous_sem.eq(0).sum()),
              "GPA_positive_below_three_n": int(df.GPA_previous_sem.between(0, 3, inclusive="neither").sum()),
              "first_retake_unresolved_n": int(after.gt(0).sum()),
              "first_retake_resolved_n": int(after.eq(0).sum()),
              "notes": ["Исход относится только к студентам, уже имевшим задолженности.",
                        "Отдельной метки фактического отчисления в CSV нет.",
                        "В статье названы 6387 записей поднабора; по опубликованным полям получаются 6803 после первой пересдачи. Это самостоятельный анализ CSV, не точное воспроизведение статьи.",
                        "LMS пропуски не заменяются нулём при описании данных."]}
    # Invalid future GPA values remain visible; they never enter X or the debt target.
    critical_violations = [v for v in violations if not
                           (v["field"].startswith("GPA_after_") or v["field"].startswith("prop_debts_after_"))]
    report["critical_range_violations"] = critical_violations
    report["excluded_field_violations"] = [v for v in violations if v not in critical_violations]
    report["critical_valid"] = not (critical_violations or report["duplicate_codes"] or
        any(report["missing_required"].values()) or report["no_debts_at_baseline"] or
        report["debts_increased_after_first_retakes"])
    return report


def collect(output_dir, cache_dir=None):
    output = Path(output_dir)
    sources = output / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    manifest = {"repository": REPOSITORY, "commit": COMMIT, "paper": PAPER,
                "observed_academic_years": ["2022/2023", "2023/2024"],
                "observation_year_source": "Article section 2.2; not publication year 2026",
                "calendar_mapping_verified": False,
                "license": "No separate repository license. Authors explicitly describe data as openly available; article is CC BY.",
                "retrieved_utc": datetime.now(timezone.utc).isoformat(), "files": []}
    session = requests.Session()
    retry = Retry(total=3, connect=3, read=2, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504], allowed_methods=['GET'])
    session.mount('https://', HTTPAdapter(max_retries=retry))
    for name, expected in SOURCES.items():
        target = sources / name
        provenance = "existing_verified"
        if not target.exists():
            cached = Path(cache_dir) / name if cache_dir else None
            if cached and cached.exists():
                verify_sha256(cached, expected)
                shutil.copy2(cached, target)
                provenance = "verified_cache"
            else:
                with session.get(source_url(name), timeout=(20, 90), stream=True) as response:
                    response.raise_for_status()
                    temporary = target.with_suffix(target.suffix + ".part")
                    with temporary.open("wb") as handle:
                        for chunk in response.iter_content(1024 * 1024):
                            handle.write(chunk)
                verify_sha256(temporary, expected)
                temporary.replace(target)
                provenance = "downloaded"
        verify_sha256(target, expected)
        manifest["files"].append({"name": name, "url": source_url(name), "sha256": expected,
                                  "bytes": target.stat().st_size, "method": provenance})
    session.close()
    df = load_verified(output)
    build_dictionary(df, sources / README_NAME).to_csv(output / "dictionary.csv", index=False)
    quality = validate_data(df)
    save_json(output / "quality_report.json", quality)
    missing = pd.DataFrame({"field": df.columns, "missing_n": df.isna().sum().to_numpy(),
                            "missing_pct": 100 * df.isna().mean().to_numpy()})
    missing.to_csv(output / "missingness.csv", index=False)
    save_json(output / "source_manifest.json", manifest)
    if not quality["critical_valid"]:
        raise ValueError("Critical data quality failure; inspect quality_report.json")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/processed/sfu")
    parser.add_argument("--cache")
    args = parser.parse_args()
    print(json.dumps(collect(args.output, args.cache), ensure_ascii=False, indent=2))
