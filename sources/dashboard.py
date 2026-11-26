"""Local/Colab ipywidgets dashboard. No external JavaScript or CDN required.

API: display(build(sf, metrics, hypotheses, orel=None, rudn=None))
registry and get_state() expose controls and aggregate state for verification.
"""
from base64 import b64encode
from copy import deepcopy
from html import escape
from io import BytesIO
import re

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, clear_output, display

ALL = ""
SF_FILTERS = ["ac_year", "semester", "year_of_study", "faculty", "funding_type", "program_level"]
SF_LABELS = {"ac_year": "Выборка", "semester": "Семестр", "year_of_study": "Курс",
             "faculty": "Факультет", "funding_type": "Финансирование", "program_level": "Уровень"}
OREL_COLUMNS = ["program_code", "program_name", "academic_year", "session", "study_form",
                "absolute_pct", "quality_pct", "passed_n"]
OREL_FILTERS = ["academic_year", "session", "study_form", "program_level", "program_code"]
OREL_LABELS = {"academic_year": "Учебный год", "session": "Сессия", "study_form": "Форма",
               "program_level": "Уровень", "program_code": "Код программы"}
registry = {}
_current = None


def get_state():
    return deepcopy(_current.state) if _current is not None else {}


def prepare_sfu(sf):
    required = SF_FILTERS + ["GPA_previous_sem", "num_debts_graded_exams_previous_sem",
        "num_debts_pass/fail_exams_previous_sem",
        "num_debts_graded_exams_after_first_retakes_previous_sem",
        "num_debts_pass/fail_exams_after_first_retakes_previous_sem"]
    missing = set(required) - set(sf.columns)
    if missing:
        raise ValueError("В таблице СФУ отсутствуют поля: " + ", ".join(sorted(missing)))
    frame = sf.copy(deep=True)
    targets = frame[["num_debts_graded_exams_after_first_retakes_previous_sem",
                     "num_debts_pass/fail_exams_after_first_retakes_previous_sem"]]
    if targets.isna().any().any() or targets.lt(0).any().any():
        raise ValueError("Исход СФУ требует наблюдаемых неотрицательных счетчиков долгов")
    frame["y"] = targets.sum(axis=1).gt(0).astype(int)
    frame["initial_debt_count"] = (frame.num_debts_graded_exams_previous_sem +
                                    frame["num_debts_pass/fail_exams_previous_sem"])
    return frame


def prepare_orel(orel):
    frame = pd.DataFrame(columns=OREL_COLUMNS) if orel is None else orel.copy(deep=True)
    missing = set(OREL_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError("В таблице ОГУ отсутствуют поля: " + ", ".join(sorted(missing)))
    for name in ["program_code", "program_name", "academic_year", "session", "study_form"]:
        frame[name] = frame[name].fillna("Не указано").astype(str)
    for name in ["absolute_pct", "quality_pct", "passed_n"]:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    for name in ["absolute_pct", "quality_pct"]:
        if (~frame[name].dropna().between(0, 100)).any():
            raise ValueError(f"ОГУ: значения {name} должны лежать в диапазоне 0-100%")
    level = frame.program_code.str.extract(r"^\d{2}\.(\d{2})\.", expand=False)
    frame["program_level"] = level.map({"03": "Бакалавриат", "04": "Магистратура", "05": "Специалитет"}).fillna("Другой уровень")
    frame["period"] = frame.academic_year + ", " + frame.session
    return frame


def filter_data(frame, selections):
    selected = frame
    for key, value in selections.items():
        if value != ALL and key in selected:
            selected = selected.loc[selected[key].eq(value)]
    return selected.copy()


def _session_kind(value):
    session = str(value).strip().lower()
    if any(term in session for term in ["winter", "зим", "осен"]) or session == "1":
        return "winter"
    if any(term in session for term in ["summer", "лет", "весен"]) or session == "2":
        return "summer"
    return None


def make_orel_pairs(frame, metric):
    """Winter/summer within the same academic year, program name/code and study form."""
    meta = {"before_period": "Зимняя сессия", "after_period": "Летняя сессия", "ambiguous_keys": 0,
            "pair_years": []}
    key = ["academic_year", "program_code", "program_name", "study_form"]
    selected = frame.copy()
    if "included_independence_sample" in selected:
        selected = selected.loc[selected.included_independence_sample.eq(True)].copy()
    key += [name for name in ["source_key", "unit_id"] if name in selected]
    selected["session_kind"] = selected.session.map(_session_kind)
    selected = selected.loc[selected.session_kind.notna()]
    duplicate = selected.duplicated(key + ["session_kind"], keep=False)
    ambiguous = set(map(tuple, selected.loc[duplicate, key].to_numpy()))
    meta["ambiguous_keys"] = len(ambiguous)
    if ambiguous:
        selected = selected.loc[[tuple(row) not in ambiguous for row in selected[key].to_numpy()]]
    first = selected.loc[selected.session_kind.eq("winter"), key + [metric]].rename(columns={metric: "before"})
    second = selected.loc[selected.session_kind.eq("summer"), key + [metric]].rename(columns={metric: "after"})
    pairs = first.merge(second, on=key, validate="one_to_one").dropna(subset=["before", "after"])
    meta["pair_years"] = sorted(pairs.academic_year.unique().tolist())
    return pairs, meta


def _label(field, value):
    mappings = {
        "semester": {1: "Осень", 2: "Весна"},
        "session": {"summer": "Летняя", "winter": "Зимняя", "unknown": "Не указана", "Не указано": "Не указана"},
        "study_form": {"unknown": "Не указана", "Не указано": "Не указана"},
        "funding_type": {"SF": "Бюджет", "TP": "Платное обучение", "TT": "Целевое обучение"},
        "program_level": {"Bachelor": "Бакалавриат", "Specialist": "Специалитет"},
    }
    if field == "ac_year":
        return {1: "Обучающая", 2: "Тестовая"}.get(value, str(value))
    if field == "faculty":
        return f"Факультет: код {value}"
    return mappings.get(field, {}).get(value, str(value))


def _safe_number(value, suffix=""):
    return "нет данных" if pd.isna(value) else f"{value:.2f}{suffix}"


class Dashboard:
    def __init__(self, sf, metrics, hypotheses, orel=None, rudn=None, render=True):
        self.sf, self.orel = prepare_sfu(sf), prepare_orel(orel)
        self.metrics = metrics.copy(deep=True) if metrics is not None else pd.DataFrame()
        self.hypotheses = hypotheses.copy(deep=True) if hypotheses is not None else pd.DataFrame()
        self.rudn = rudn.copy(deep=True) if rudn is not None else None
        self.render = render
        self.busy = False
        self.colors = ["#282828", "#606060", "#999999"]
        self.state = {"sfu": {}, "orel": {}, "models": {}, "rudn": {}, "errors": []}
        self.controls = {key: self.dropdown(SF_LABELS[key]) for key in SF_FILTERS}
        self.group_control = self.dropdown("Группировка", [(SF_LABELS[k], k) for k in SF_FILTERS], "year_of_study")
        self.output, self.orel_output, self.model_output = self.new_output(), self.new_output(), self.new_output()
        self.reset_button = widgets.Button(description="Сбросить фильтры", icon="undo", layout=widgets.Layout(width="185px", height="38px"))
        self.reset_button.on_click(self.reset_sfu)
        self.orel_controls = {key: self.dropdown(OREL_LABELS[key]) for key in OREL_FILTERS}
        self.orel_metric = self.dropdown("Показатель", [("Абсолютная успеваемость", "absolute_pct"),
                                                         ("Качественная успеваемость", "quality_pct")], "absolute_pct")
        self.orel_reset = widgets.Button(description="Сбросить фильтры", icon="undo", layout=widgets.Layout(width="185px", height="38px"))
        self.orel_reset.on_click(self.reset_orel)
        css = """<style>
        .coursework-dashboard .p-TabBar-tab,.coursework-dashboard .lm-TabBar-tab {background:#f2f2f2!important;color:#202020!important;border-bottom:3px solid transparent}
        .coursework-dashboard .p-TabBar-tabLabel,.coursework-dashboard .lm-TabBar-tabLabel {color:#202020!important}
        .coursework-dashboard .p-TabBar-tab.p-mod-current,.coursework-dashboard .lm-TabBar-tab.lm-mod-current {background:#e2e2e2!important;border-bottom-color:#202020!important}
        .coursework-dashboard .study-panel {background:#fff;color:#202020;padding:12px;box-sizing:border-box;max-width:100%}
        .coursework-dashboard .study-panel h3,.coursework-dashboard .study-panel h4,.coursework-dashboard .study-panel p,.coursework-dashboard .study-panel small {color:#202020!important}
        .coursework-dashboard .study-panel p {line-height:1.5}
        .coursework-dashboard .study-filters {gap:8px}
        .coursework-dashboard .study-panel .widget-label {color:#202020}
        .coursework-dashboard .study-table th,.coursework-dashboard .study-table td {padding:8px 10px;border-bottom:1px solid #d9d9d9;text-align:right;vertical-align:top;font-variant-numeric:tabular-nums}
        .coursework-dashboard .study-table th {background:#f2f2f2;color:#202020}
        .coursework-dashboard .study-table th:first-child,.coursework-dashboard .study-table td:first-child {text-align:left}
        .coursework-dashboard .study-table {border-collapse:collapse;width:100%;color:#202020;background:#fff}
        .coursework-dashboard .table-scroll:focus-visible,.coursework-dashboard button:focus-visible,.coursework-dashboard select:focus-visible {outline:3px solid #222222;outline-offset:2px}
        @media (max-width:600px) {
            .coursework-dashboard .study-panel,.coursework-dashboard .study-filters {min-width:0!important;max-width:100%;box-sizing:border-box}
            .coursework-dashboard .study-filters .widget-dropdown {display:flex!important;flex-direction:column!important;align-items:stretch;flex:0 1 100%;width:100%!important;min-width:0!important;max-width:100%;height:auto!important;margin:0!important;box-sizing:border-box;overflow:visible}
            .coursework-dashboard .study-filters .widget-dropdown .widget-label {display:block;flex:0 0 auto;width:100%!important;min-width:0!important;max-width:100%;height:auto!important;margin:0 0 4px!important;padding:0;text-align:left;white-space:normal;line-height:1.4;box-sizing:border-box}
            .coursework-dashboard .study-filters .widget-dropdown select {display:block;flex:0 0 auto;width:100%!important;min-width:0!important;max-width:100%;height:36px!important;min-height:36px;margin:0!important;box-sizing:border-box}
        }
        </style>"""
        sfu = self.panel([
            widgets.HTML(css + "<h3>СФУ. Результаты первой пересдачи</h3><p>В выборке студенты с задолженностью по итогам сессии за 2022/23 и 2023/24 годы. Над столбцами указано число записей (n).</p>"),
            self.filter_box(self.controls), self.filter_box({"group": self.group_control, "reset": self.reset_button}), self.output,
        ])
        orel_panel = self.panel([
            widgets.HTML("<h3>ОГУ: успеваемость образовательных программ</h3><p>Графики и таблица используют один отбор. Проценты относятся к программам и формам обучения, а не к отдельным студентам СФУ.</p>"),
            self.filter_box(self.orel_controls), self.filter_box({"metric": self.orel_metric, "reset": self.orel_reset}), self.orel_output,
        ])
        model_panel = self.panel([
            widgets.HTML("<h3>Модели и проверка гипотез</h3><p><b>Фиксированные результаты полного исследования.</b> Фильтры вкладки СФУ не пересчитывают модели, метрики или статистическую значимость.</p>"), self.model_output,
        ])
        children, titles = [sfu, orel_panel, model_panel], ["СФУ", "ОГУ", "Модели"]
        if self.rudn is not None:
            self.rudn_output = self.new_output()
            children.append(self.panel([widgets.HTML("<h3>РУДН: численность обучающихся</h3><p>Отдельная контекстная таблица. Изменение численности не приравнивается к отчислению и не объединяется с индивидуальными исходами СФУ.</p>"), self.rudn_output]))
            titles.append("РУДН")
        self.widget = widgets.Tab(children=children, layout=widgets.Layout(width="100%"))
        self.widget.add_class("coursework-dashboard")
        for i, title in enumerate(titles):
            self.widget.set_title(i, title)
        for control in [*self.controls.values(), self.group_control]:
            control.observe(self.update_sfu, names="value")
        for control in [*self.orel_controls.values(), self.orel_metric]:
            control.observe(self.update_orel, names="value")
        self.update_sfu()
        self.update_orel()
        self.update_models()
        if self.rudn is not None:
            self.update_rudn()

    @staticmethod
    def dropdown(label, options=None, value=ALL):
        return widgets.Dropdown(options=options or [("Все", ALL)], value=value, description=label,
                                style={"description_width": "120px"},
                                layout=widgets.Layout(width="min(100%, 376px)", min_width="250px", height="42px"))

    @staticmethod
    def new_output():
        return widgets.Output(layout=widgets.Layout(width="100%", overflow="auto"))

    @staticmethod
    def panel(children):
        panel = widgets.VBox(children, layout=widgets.Layout(width="100%"))
        panel.add_class("study-panel")
        return panel

    @staticmethod
    def filter_box(controls):
        box = widgets.Box(list(controls.values()), layout=widgets.Layout(display="flex", flex_flow="row wrap", width="100%"))
        box.add_class("study-filters")
        return box

    @staticmethod
    def linked_selection(frame, controls):
        selected = frame
        for field, control in controls.items():
            values = sorted(selected[field].dropna().unique().tolist(), key=lambda x: (str(type(x)), x))
            previous = control.value
            control.options = [("Все", ALL)] + [(_label(field, value), value) for value in values]
            control.value = previous if previous in values else ALL
            if control.value != ALL:
                selected = selected.loc[selected[field].eq(control.value)]
        return selected.copy()

    @staticmethod
    def show_table(frame, caption="Таблица агрегированных данных"):
        html = frame.to_html(index=False, border=0, classes="study-table", na_rep="нет данных",
                             float_format=lambda value: f"{value:.3f}".rstrip("0").rstrip(".").replace(".", ","))
        display(HTML(f'<div class="table-scroll" tabindex="0" role="region" aria-label="{escape(caption)}" style="overflow:auto;max-height:460px">{html}</div>'))

    @staticmethod
    def show_kpis(values):
        cards = [f'<div style="padding:10px 14px;border:1px solid #cdcdcd;border-radius:6px;min-width:150px"><div style="font-size:12px">{escape(label)}</div><b style="font-size:21px">{escape(str(value))}</b></div>' for label, value in values]
        display(HTML('<div role="status" aria-live="polite" style="display:flex;flex-wrap:wrap;gap:10px;margin:8px 0 14px">' + "".join(cards) + '</div>'))

    @staticmethod
    def show_plot(figure, alt):
        stream = BytesIO()
        figure.tight_layout()
        figure.savefig(stream, format="png", dpi=120, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        encoded = b64encode(stream.getvalue()).decode("ascii")
        display(HTML(f'<img src="data:image/png;base64,{encoded}" alt="{escape(alt)}" style="max-width:100%;height:auto"/>'))

    def reset_sfu(self, _):
        self.busy = True
        for control in self.controls.values():
            control.value = ALL
        self.group_control.value = "year_of_study"
        self.busy = False
        self.update_sfu()

    def reset_orel(self, _):
        self.busy = True
        for control in self.orel_controls.values():
            control.value = ALL
        self.orel_metric.value = "absolute_pct"
        self.busy = False
        self.update_orel()

    def update_sfu(self, change=None):
        if self.busy:
            return
        self.busy = True
        try:
            frame = self.linked_selection(self.sf, self.controls)
            group = self.group_control.value
            aggregate = frame.groupby(group, dropna=False).agg(
                records=("y", "size"), unresolved=("y", "sum"),
                mean_gpa=("GPA_previous_sem", lambda s: s[s.gt(0)].mean()), mean_debts=("initial_debt_count", "mean")).reset_index()
            aggregate["unresolved_pct"] = 100 * aggregate.unresolved / aggregate.records
            self.state["sfu"] = {"filters": {key: w.value for key, w in self.controls.items()},
                "rows": len(frame), "unresolved_n": int(frame.y.sum()),
                "resolved_n": int(len(frame) - frame.y.sum()),
                "unresolved_rate": float(frame.y.mean()) if len(frame) else None,
                "group_by": group, "aggregate_rows": len(aggregate),
                "render_count": self.state["sfu"].get("render_count", 0) + 1}
            if not self.render:
                return
            with self.output:
                clear_output(wait=True)
                self.show_kpis([("Записей", len(frame)), ("Осталась задолженность", int(frame.y.sum())),
                               ("Доля с задолженностью", _safe_number(100 * frame.y.mean(), "%").replace(".",",")), ("Средний балл", _safe_number(frame.GPA_previous_sem.where(frame.GPA_previous_sem.gt(0)).mean()).replace(".",","))])
                if frame.empty:
                    display(HTML("<p>В текущем отборе нет наблюдений. Сбросьте фильтры или загрузите данные СФУ.</p>"))
                    return
                figure, axes = plt.subplots(1, 2, figsize=(10.8, 4))
                bins = [pd.cut(frame.GPA_previous_sem, [0, np.nextafter(0., 1.), 3.5, 4, 4.5, 5.01], right=False, labels=["0", "(0;3,5)", "[3,5;4)", "[4;4,5)", "[4,5;5]"]),
                        pd.cut(frame.initial_debt_count, [0, 1, 2, 4, 8, np.inf], labels=["1", "2", "3-4", "5-8", "9+"])]
                for ax, factor, title, color in zip(axes, bins, ["Средний балл до пересдачи", "Несданные экзамены и зачёты, ед."], self.colors):
                    values = frame.groupby(factor, observed=True).y.agg(["size", "mean"])
                    ax.bar(values.index.astype(str), 100 * values["mean"], color=color)
                    for i, row in enumerate(values.itertuples()):
                        ax.text(i, 100 * row.mean + 2, f"{100*row.mean:.1f}%\nn={row.size}".replace(".",","), ha="center", fontsize=8)
                    ax.set(title=title, ylabel="Доля с задолженностью, %", ylim=(0, 118))
                    ax.grid(axis="y", alpha=.2)
                self.show_plot(figure, "Доля студентов с задолженностью в группах по предыдущему GPA и исходному числу долгов; над столбцами указан размер группы.")
                aggregate[group] = aggregate[group].map(lambda value: _label(group, value))
                self.show_table(aggregate.rename(columns={group: SF_LABELS[group], "records": "Записей", "unresolved": "Осталась задолженность",
                    "mean_gpa": "Средний балл", "mean_debts": "Среднее исходное число долгов", "unresolved_pct": "С задолженностью, %"}))
                display(HTML("<p><small>В таблице средний балл рассчитан по положительным значениям GPA. На графике нулевые значения выделены отдельно. Связи на графиках не доказывают причинного влияния. Индивидуальные идентификаторы и решения об отчислении не отображаются.</small></p>"))
        except Exception as error:
            self.state["errors"].append(f"sfu: {error}")
            raise
        finally:
            self.busy = False

    def update_orel(self, change=None):
        if self.busy:
            return
        self.busy = True
        try:
            frame = self.linked_selection(self.orel, self.orel_controls)
            metric = self.orel_metric.value
            pairs, pair_meta = make_orel_pairs(frame, metric)
            self.state["orel"] = {"filters": {key: w.value for key, w in self.orel_controls.items()},
                "rows": len(frame), "programs": int(frame.program_code.nunique()), "pair_rows": len(pairs),
                "metric": metric, **pair_meta, "render_count": self.state["orel"].get("render_count", 0) + 1}
            if not self.render:
                return
            with self.orel_output:
                clear_output(wait=True)
                if frame.empty:
                    message = "Данные ОГУ пока не загружены." if self.orel.empty else "По выбранным условиям нет наблюдений ОГУ. Сбросьте фильтры."
                    display(HTML(f"<p>{message}</p>"))
                    return
                label = "Абсолютная успеваемость" if metric == "absolute_pct" else "Качественная успеваемость"
                self.show_kpis([("Наблюдений программ", len(frame)), ("Кодов программ", frame.program_code.nunique()),
                               ("Сопоставленных пар", len(pairs)), ("Медиана показателя", _safe_number(frame[metric].median(), "%"))])
                figure, axes = plt.subplots(1, 2, figsize=(10.8, 4))
                observed = frame[metric].dropna()
                if len(observed):
                    axes[0].hist(observed, bins=np.linspace(0, 100, 11), color=self.colors[0], edgecolor="white")
                else:
                    axes[0].text(.5, .5, "Показатель не опубликован", ha="center", transform=axes[0].transAxes)
                axes[0].set(xlabel=f"{label}, %", ylabel="Наблюдений программ", xlim=(0, 100), title="Распределение текущего отбора")
                axes[1].plot([0, 100], [0, 100], linestyle="--", color="#777777", linewidth=1)
                if len(pairs):
                    axes[1].scatter(pairs.before, pairs.after, color=self.colors[1], s=32)
                else:
                    axes[1].text(50, 60, "Нет сопоставимых пар", ha="center")
                axes[1].set(xlabel=(pair_meta["before_period"] or "Ранний период") + ", %",
                            ylabel=(pair_meta["after_period"] or "Поздний период") + ", %",
                            xlim=(0, 105), ylim=(0, 105), title="Зима и лето одного учебного года")
                self.show_plot(figure, "Распределение показателя успеваемости ОГУ и сравнение зимней и летней сессий одного учебного года для одинаковых программ и форм обучения.")
                columns = OREL_COLUMNS[:5] + ["program_level", "absolute_pct", "quality_pct", "passed_n"]
                table = frame[columns].copy()
                for field in ["session", "study_form"]:
                    table[field] = table[field].map(lambda value: _label(field, value))
                self.show_table(table.rename(columns={"program_code": "Код", "program_name": "Программа",
                    "academic_year": "Учебный год", "session": "Сессия", "study_form": "Форма", "program_level": "Уровень",
                    "absolute_pct": "Абсолютная успеваемость, %", "quality_pct": "Качественная успеваемость, %", "passed_n": "Успешно аттестованы, человек"}))
                display(HTML(f"<p><small>Медиана не взвешена. Парный график сравнивает зимнюю и летнюю сессии одного учебного года при совпадении программы и формы. При наличии полей источника дополнительно совпадают документ и учебная подгруппа; кандидаты на общий агрегат исключены. Неоднозначных ключей исключено: {pair_meta['ambiguous_keys']}. Успешно аттестованы - опубликованное число студентов с положительными результатами; это не общий знаменатель и не вес процентов.</small></p>"))
        except Exception as error:
            self.state["errors"].append(f"orel: {error}")
            raise
        finally:
            self.busy = False

    def update_models(self):
        train_n = int(self.metrics.train_n.iloc[0]) if "train_n" in self.metrics and len(self.metrics) else None
        test_n = int(self.metrics.test_n.iloc[0]) if "test_n" in self.metrics and len(self.metrics) else None
        self.state["models"] = {"metric_rows": len(self.metrics), "hypothesis_rows": len(self.hypotheses),
                                "train_n": train_n, "test_n": test_n, "filtered": False, "render_count": 1}
        if not self.render:
            return
        with self.model_output:
            clear_output(wait=True)
            base = (f"Обучение: годовой код 1, n={train_n}; тест: годовой код 2, n={test_n}."
                    if train_n is not None and test_n is not None else "Размеры обучающей и тестовой базы в переданных метриках не указаны.")
            display(HTML(f"<p>{base} Класс 1 - сохраняется задолженность после первой пересдачи. Порог 0,5 задан до проверки. Хронологическое направление кодов года не подтверждено.</p>"))
            if self.metrics.empty:
                display(HTML("<p>Метрики моделей ещё не переданы.</p>"))
            else:
                cols = [c for c in ["model", "roc_auc", "average_precision", "balanced_accuracy", "f1", "precision", "recall", "brier", "fit_seconds"] if c in self.metrics]
                self.show_table(self.metrics[cols].rename(columns={"model": "Модель", "roc_auc": "ROC-AUC", "average_precision": "AP",
                    "balanced_accuracy": "Balanced accuracy", "f1": "F1", "precision": "Precision", "recall": "Recall", "brier": "Brier", "fit_seconds": "Обучение, с"}))
                display(HTML("<p><small>AP - average precision. Для Brier меньше означает лучше. Оценки относятся к полной отложенной когорте; качество может существенно различаться по семестрам. Вероятности не являются индивидуальными решениями об отчислении.</small></p>"))
            display(HTML("<h4>Четыре проверки по данным СФУ</h4><p>H1 - доля с баллом не ниже 4. H2-H4 - доля с задолженностью. В поправке Холма учтена и H5 по сводам ВПО-1. Интервалы 95% даны для каждой разности отдельно.</p>"))
            if self.hypotheses.empty:
                display(HTML("<p>Результаты гипотез ещё не переданы.</p>"))
            else:
                table = self.hypotheses.copy()
                for name in ["exposed_definition", "reference_definition"]:
                    if name in table:
                        table[name] = table[name].replace({
                            "active_clicks_week_18_previous_sem >=1": "Предыдущая LMS-активность не ниже среднего группы",
                            "Наблюдаемое значение <1": "Наблюдаемая LMS-активность ниже среднего группы",
                        })
                for key in ["risk_difference", "risk_difference_ci_low", "risk_difference_ci_high"]:
                    if key in table:
                        table[key] *= 100
                if "p_value_holm_display" not in table and "p_value_holm" in table:
                    table["p_value_holm_display"] = table.p_value_holm.map(lambda p: "<1e-300" if p == 0 else f"{p:.3g}")
                cols = [c for c in ["hypothesis", "exposed_definition", "reference_definition", "exposed_n", "reference_n", "risk_difference", "risk_difference_ci_low", "risk_difference_ci_high", "p_value_holm_display"] if c in table]
                self.show_table(table[cols].rename(columns={"hypothesis": "Проверка", "exposed_definition": "Сравниваемая группа",
                    "reference_definition": "Базовая группа", "exposed_n": "n группы", "reference_n": "n базы", "risk_difference": "Разность, п.п.",
                    "risk_difference_ci_low": "95% ДИ: низ", "risk_difference_ci_high": "95% ДИ: верх", "p_value_holm_display": "p Холма"}))

    def update_rudn(self):
        self.state["rudn"] = {"rows": len(self.rudn), "render_count": 1}
        if self.render:
            with self.rudn_output:
                clear_output(wait=True)
                if self.rudn.empty:
                    display(HTML("<p>Таблица численности РУДН пуста.</p>"))
                else:
                    # RUDN is an aggregate input contract, never a source of individual predictions.
                    self.show_table(self.rudn, "Контекстная таблица численности РУДН")


def build(sf, metrics, hypotheses, orel=None, rudn=None):
    global _current
    _current = Dashboard(sf, metrics, hypotheses, orel, rudn)
    registry.clear()
    registry.update(_current.controls)
    registry.update({"sfu": _current.controls, "output": _current.output,
                     "sfu_output": _current.output, "tabs": _current.widget,
                     "group_by": _current.group_control, "reset": _current.reset_button,
                     "orel": _current.orel_controls, "orel_metric": _current.orel_metric,
                     "orel_reset": _current.orel_reset, "orel_output": _current.orel_output,
                     "models_output": _current.model_output})
    return _current.widget
