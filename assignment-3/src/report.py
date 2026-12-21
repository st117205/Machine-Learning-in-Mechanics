"""Сборка PDF-отчёта по сохранённым результатам."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm as CM
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "report.pdf"


def styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle(name="BodyJ", parent=ss["Normal"], fontName="DejaVuSans", fontSize=9, leading=12, alignment=TA_JUSTIFY, spaceAfter=6))
    ss.add(ParagraphStyle(name="BodyJSmall", parent=ss["Normal"], fontName="DejaVuSans", fontSize=8.5, leading=11, alignment=TA_JUSTIFY, spaceAfter=4))
    ss.add(ParagraphStyle(name="TitleRu", parent=ss["Title"], fontName="DejaVuSans-Bold", fontSize=15, leading=19, alignment=TA_CENTER, spaceAfter=12))
    ss.add(ParagraphStyle(name="Sub", parent=ss["Normal"], fontName="DejaVuSans", fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=12, textColor=colors.HexColor("#333333")))
    ss.add(ParagraphStyle(name="H1c", parent=ss["Normal"], fontName="DejaVuSans-Bold", fontSize=11, leading=14, spaceBefore=8, spaceAfter=4))
    ss.add(ParagraphStyle(name="Cap", parent=ss["Normal"], fontName="DejaVuSans", fontSize=8.2, leading=10, alignment=TA_CENTER, spaceAfter=6, textColor=colors.HexColor("#333333")))
    ss.add(ParagraphStyle(name="Small", parent=ss["Normal"], fontName="DejaVuSans", fontSize=8, leading=10, spaceAfter=3))
    return ss


def P(text, style):
    return Paragraph(text, style)


def bullets(items, style="BodyJSmall"):
    ss = styles()
    return ListFlowable(
        [ListItem(P(item, ss[style]), leftIndent=10) for item in items],
        bulletType="bullet",
        leftIndent=12,
        bulletFontName="DejaVuSans",
        bulletFontSize=7,
    )


def fmt(value, digits=3):
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if abs(value) >= 100:
        return f"{value:.1f}".replace(".", ",")
    if abs(value) >= 10:
        return f"{value:.2f}".replace(".", ",")
    return f"{value:.{digits}f}".replace(".", ",")


def pfmt(value):
    if value is None or pd.isna(value):
        return "—"
    return f"{value:.4f}".replace(".", ",")


def tbl(data, col_widths=None, fontsize=7.5, header=True):
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "DejaVuSans"),
        ("FONTSIZE", (0, 0), (-1, -1), fontsize),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor("#f6f6f6")]),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6")),
            ("FONTNAME", (0, 0), (-1, 0), "DejaVuSans-Bold"),
        ]
    table = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    table.setStyle(TableStyle(style))
    return table


def fig(name, width=16 * CM, caption=""):
    path = RESULTS / name
    if not path.exists():
        return []
    image = Image(str(path))
    image.drawHeight = image.imageHeight * width / image.imageWidth
    image.drawWidth = width
    return [image, P(caption, styles()["Cap"])] if caption else [image]


def register_fonts():
    import matplotlib

    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for name, filename in [
        ("DejaVuSans", "DejaVuSans.ttf"),
        ("DejaVuSans-Bold", "DejaVuSans-Bold.ttf"),
        ("DejaVuSans-Oblique", "DejaVuSans-Oblique.ttf"),
    ]:
        font_path = font_dir / filename
        if font_path.exists():
            pdfmetrics.registerFont(TTFont(name, str(font_path)))


def build():
    register_fonts()
    ss = styles()
    story = []

    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    cluster_ctx = json.loads((RESULTS / "clustering_context.json").read_text(encoding="utf-8"))
    audit_ctx = json.loads((RESULTS / "audit_context.json").read_text(encoding="utf-8"))
    audit = pd.read_csv(RESULTS / "data_audit.csv").set_index("показатель")["значение"]
    cmp = pd.read_csv(RESULTS / "model_comparison.csv")
    ds = pd.read_csv(RESULTS / "dataset_summary.csv").iloc[0]
    split = pd.read_csv(RESULTS / "split_summary.csv")
    iso = pd.read_csv(RESULTS / "isolation_forest.csv").iloc[0]
    time_df = pd.read_csv(RESULTS / "time_split_comparison.csv")
    fa = pd.read_csv(RESULTS / "factor_analysis.csv")
    common = pd.read_csv(RESULTS / "pca_fa_reconstruction.csv")
    recon = pd.read_csv(RESULTS / "reconstruction_error.csv")
    spectrum = pd.read_csv(RESULTS / "pca_spectrum.csv")
    cluster = pd.read_csv(RESULTS / "clustering_metrics.csv")
    profiles = pd.read_csv(RESULTS / "clustering_profiles.csv")
    best = cmp[cmp["model"] == summary["best_model"]].iloc[0]

    usable = profiles[(profiles["cluster"] != "шум") & (profiles["n"] >= 20)]
    worst = usable.loc[usable["fail_share"].idxmax()]
    cluster_valid = cluster[cluster["silhouette"].notna()]
    best_cluster = cluster_valid.loc[cluster_valid["silhouette"].idxmax()]
    stable_cluster = cluster.loc[cluster["stability_ari"].idxmax()]
    selected_sizes = [int(v) for v in str(cluster.iloc[0]["cluster_sizes"]).split(",")]
    min_selected_size = min(selected_sizes)
    pca_std_5 = common[
        (common["method"] == "PCA: стандартизация, общие признаки") & (common["n_components"] == 5)
    ].iloc[0]
    fa_5 = fa[fa["n_factors"] == 5].iloc[0]
    recon30 = recon[(recon["method"] == "PCA: стандартизация") & (recon["n_components"] == 30)].iloc[0]
    total_variance_30 = float(spectrum[spectrum["component"] <= 30]["cumulative_ratio"].iloc[-1])

    story.append(Spacer(1, 2.0 * CM))
    story.append(P("МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ", ss["Small"]))
    story.append(Spacer(1, 0.3 * CM))
    story.append(P("Отчёт по заданию 3", ss["TitleRu"]))
    story.append(P("Латентные факторы, кластеры и редкий брак в данных SECOM", ss["Sub"]))
    story.append(P("Дисциплина: «Машинное обучение в механике»", ss["BodyJ"]))
    story.append(P("Исполнитель: студент", ss["BodyJ"]))
    story.append(Spacer(1, 7.5 * CM))
    story.append(P("2026 г.", ss["Sub"]))

    story.append(P("Аннотация", ss["H1c"]))
    story.append(P(
        f"Рассмотрены данные технологического контроля: {int(ds['n_total'])} независимых изделий, "
        f"{int(ds['n_features_raw'])} измерительных каналов, брак отмечен в {int(ds['n_fail'])} случаях "
        f"({fmt(ds['fail_share'] * 100, 1)} %). Проведён аудит данных, сравнены центрирование и стандартизация "
        f"в методе главных компонент, выполнен факторный анализ на том же подмножестве исходных признаков. "
        "Три обязательных алгоритма — k-средних, агломеративный с правилом Варда и кластеризация по плотности — "
        "получили одну подвыборку и одни латентные координаты. Ошибка восстановления измерена в общей "
        f"стандартизованной шкале. Лучший классификатор по кросс-валидации — {summary['best_label']}; "
        f"на тесте PR-AUC {fmt(best['test_pr_auc'])}, F1 {fmt(best['test_f1'])}.", ss["BodyJ"]
    ))

    story.append(P("1 Постановка задачи и аудит данных", ss["H1c"]))
    story.append(P(
        "Проверялись два вопроса. Первый: восстанавливаются ли отложенные бракованные изделия хуже годных "
        "по общим каналам измерений? Второй: существует ли устойчивая группа режимов, в которой доля брака "
        "выше средней по партии? Оба вопроса сформулированы так, чтобы на них можно было ответить числами "
        "на отложенных данных, а не рассуждением по внешнему виду рисунков.", ss["BodyJ"]
    ))
    story.append(P(
        "Источник — набор технологических измерений изделий. Каждая строка описывает одно изделие, поэтому "
        "число независимых объектов равно числу строк. Каналы анонимны: их физический смысл известен только "
        "на уровне «показание датчика технологического процесса», единицы измерения в источнике не указаны. "
        "Метка контроля, дата и время не включены в признаки без учителя. Временное разбиение выполнено по "
        "меткам времени целиком: строки с одинаковой меткой не попадают в разные части. Заполнение пропусков "
        "и масштабирование заданы по обучающей части и перенесены на тест без пересчёта.", ss["BodyJ"]
    ))

    audit_rows = [["Показатель", "Значение"]]
    for key in [
        "Источник", "Независимые объекты", "Физический смысл", "Единицы измерения",
        "Исключённые из признаков величины", "Постоянные столбцы", "Пропуски", "Возможные выбросы",
    ]:
        audit_rows.append([key, str(audit[key])])
    story.append(tbl(audit_rows, col_widths=[4.2 * CM, 13.0 * CM], fontsize=7.2))
    story.append(P("Таблица 1 — Результаты содержательного аудита.", ss["Cap"]))

    rows = [["Часть", "Строк", "Годные", "Брак", "Доля брака"]]
    for _, row in split[split["split"] == "random"].iterrows():
        label = "Обучение" if row["part"] == "train" else "Тест"
        rows.append([label, str(int(row["rows"])), str(int(row["pass"])), str(int(row["fail"])),
                     f"{fmt(row['fail_share'] * 100, 1)} %"])
    for _, row in split[split["split"] == "time"].iterrows():
        label = "По времени: обучение" if row["part"] == "train" else "По времени: тест"
        rows.append([label, str(int(row["rows"])), str(int(row["pass"])), str(int(row["fail"])),
                     f"{fmt(row['fail_share'] * 100, 1)} %"])
    story.append(tbl(rows, col_widths=[4.4 * CM, 2.0 * CM, 2.0 * CM, 2.0 * CM, 2.6 * CM]))
    story.append(P("Таблица 2 — Разбиения на обучение и тест.", ss["Cap"]))
    story += fig("class_balance.png", width=11 * CM,
                 caption="Рисунок 1 — Брак занимает малую долю, поэтому основная метрика классификации — PR-AUC.")
    story += fig("missingness.png", width=14 * CM,
                 caption="Рисунок 2 — Пропуски распределены неравномерно; медианное заполнение задано по обучению.")
    story += fig("secom_raw_signal.png", width=15 * CM,
                 caption="Рисунок 3 — Физическая диагностика: сырой сигнал в хронологическом порядке с отметками брака. "
                         "По одному каналу не видно надёжного правила, поэтому дальше используются все каналы вместе.")

    story.append(P("2 Латентные представления: PCA и факторный анализ", ss["H1c"]))
    story.append(P(
        f"Неинформативные столбцы удалены по обучающей части, осталось {int(ds['n_features_after_const'])} признаков. "
        f"Общая PCA построена на {int(summary['n_pca_rows'])} строках обучения, что не превышает установленный предел "
        f"в 10 000 наблюдений. Ошибка восстановления считается как средний квадрат разности между исходным и "
        "восстановленным значением после приведения обеих матриц к одной шкале через PCA.inverse_transform; "
        "сама шкала задана только по обучению. Поэтому варианты с центрированием и со стандартизацией "
        "сравниваются в одинаковых единицах, и результат не зависит от исходного масштаба канала.", ss["BodyJ"]
    ))
    story.append(P(
        f"Первые 30 компонент стандартизованной PCA объясняют {fmt(total_variance_30 * 100, 1)} % дисперсии; "
        f"на отложенных данных ошибка восстановления при 30 компонентах равна {fmt(recon30['recon_test'])} "
        f"(годные {fmt(recon30['recon_pass'])}, брак {fmt(recon30['recon_fail'])}) в стандартизованных единицах. "
        "Увеличение числа компонент снижает ошибку, но после нескольких первых компонент прирост замедляется.",
        ss["BodyJ"],
    ))
    story += fig("pca_spectrum.png", width=14 * CM,
                 caption="Рисунок 4 — Спектр PCA: по столбцам доля каждой компоненты, линией — накопленная доля. "
                         "Основная изменчивость сосредоточена в первых компонентах.")
    story += fig("explained_variance.png", width=14 * CM,
                 caption="Рисунок 5 — Накопленная доля объяснённой дисперсии при центрировании, стандартизации и усечённом разложении.")
    story += fig("reconstruction_error.png", width=14 * CM,
                 caption="Рисунок 6 — Ошибка PCA.inverse_transform на отложенных наблюдениях при нескольких размерностях; "
                         "бракованные изделия восстанавливаются в среднем хуже, но распределения сильно перекрываются.")
    story += fig("reconstruction_distribution.png", width=14 * CM,
                 caption="Рисунок 7 — Физическая диагностика: распределение ошибки восстановления для годных и бракованных изделий.")

    story.append(P(
        "Факторный анализ применён к тем же исходным каналам, что и PCA, а не к компонентам PCA. Для обеих моделей "
        f"взяты одни и те же {int(summary['fa_features'])} исходных признаков "
        f"с наименьшей долей пропусков; на обучении использовано не более {int(summary['fa_rows'])} строк. "
        "Разница моделей принципиальна: PCA максимизирует объяснённую дисперсию и минимизирует ошибку "
        "ортогональной реконструкции, тогда как факторный анализ описывает общие латентные факторы и отдельный "
        "шум каждого измерительного канала. Поэтому факторный анализ не является «ещё одной объяснённой дисперсией», "
        "а его факторы не следует объявлять однозначно определёнными физическими механизмами.", ss["BodyJ"]
    ))
    story += fig("pca_fa_reconstruction.png", width=14 * CM,
                 caption="Рисунок 8 — Сравнение PCA и факторного анализа на одинаковом наборе исходных признаков.")
    story += fig("factor_loadings.png", width=15 * CM,
                 caption="Рисунок 9 — Нагрузки первых двух компонент PCA и трёх факторов; цвет показывает вклад исходного канала.")

    fa_rows = [["Факторов", "Признаков", "Шум: средн.", "Шум: мин.", "Шум: макс.", "Правдоподобие: обуч.", "Правдоподобие: тест", "MSE тест"]]
    for _, row in fa.iterrows():
        fa_rows.append([
            str(int(row["n_factors"])), str(int(row["n_features"])),
            fmt(row["noise_variance_mean"]), fmt(row["noise_variance_min"]), fmt(row["noise_variance_max"]),
            fmt(row["score_train"]), fmt(row["score_test"]), fmt(row["recon_test"]),
        ])
    story.append(tbl(fa_rows, col_widths=[1.4 * CM, 1.5 * CM, 1.7 * CM, 1.5 * CM, 1.5 * CM, 2.7 * CM, 2.6 * CM, 1.7 * CM], fontsize=6.5))
    story.append(P("Таблица 3 — Факторный анализ: нагрузки, собственные шумовые дисперсии и среднее лог-правдоподобие "
                   "на обучении и отложенных данных.", ss["Cap"]))
    story.append(P(
        f"На пяти факторах средняя шумовая дисперсия равна {fmt(fa_5['noise_variance_mean'])}, а правдоподобие "
        f"на отложенных данных {fmt(fa_5['score_test'])}. Для сравнения, ошибка восстановления на тех же признаках "
        f"составляет {fmt(pca_std_5['recon_test'])} у стандартизованной PCA с пятью компонентами и "
        f"{fmt(fa_5['recon_test'])} у факторного анализа. Модели отвечают на разные вопросы, поэтому сравнение "
        "делается по ошибке и правдоподобию, а не по набору «объяснённых дисперсий».", ss["BodyJSmall"]
    ))

    story.append(P("3 Кластеризация латентных режимов", ss["H1c"]))
    story.append(P(
        f"Три алгоритма — k-средних, агломеративный с механизмом Варда и кластеризация по плотности — получили "
        f"одну фиксированную подвыборку из {int(cluster_ctx['n_objects'])} объектов и одни и те же "
        f"{int(cluster_ctx['n_latent_components'])} компонент PCA. Координаты стандартизованы по этой же подвыборке; "
        "объём подвыборки задан заранее и не превышает 1200 объектов. Для первых двух алгоритмов проверены числа "
        "групп от 2 до 6, значение выбрано по силуэту с учётом устойчивости. "
        "Параметр близости для кластеризации по плотности выбран из квантилей расстояния до k-го соседа; "
        "число соседей принято равным удвоенной размерности латентного пространства, но не менее пяти. "
        "Метки брака не участвовали в выборе числа групп: они использованы только позже для проверки "
        "состава найденных групп.", ss["BodyJ"]
    ))
    story.append(P(
        "Метки шума исключены из расчёта силуэта и индекса Дэвиса—Болдина: показатели считаются отдельно на точках, "
        "не отнесённых к шуму. Если остаётся одна группа или почти сплошной шум, метрики не выводятся. "
        "Доля отброшенных точек указывается отдельно.", ss["BodyJSmall"]
    ))

    cluster_rows = [["Метод", "Параметры", "Групп", "Размеры", "Шум, %", "Силуэт", "Дэвис—Болдин", "Устойчивость", "ARI брак", "Макс. брак, %"]]
    for _, row in cluster.iterrows():
        cluster_rows.append([
            str(row["method"]),
            str(row["params"]).replace("'", ""),
            str(int(row["n_clusters"])),
            str(row["cluster_sizes"]),
            fmt(row["noise_share"] * 100, 1),
            fmt(row["silhouette"]),
            fmt(row["davies_bouldin"]),
            fmt(row["stability_ari"]),
            fmt(row["ari_fail"]),
            fmt(row["max_fail_share"] * 100, 1),
        ])
    story.append(tbl(cluster_rows, col_widths=[2.6 * CM, 2.4 * CM, 1.0 * CM, 2.0 * CM, 1.1 * CM, 1.3 * CM, 1.6 * CM, 1.5 * CM, 1.2 * CM, 1.5 * CM], fontsize=6.1))
    story.append(P("Таблица 4 — Сравнение трёх алгоритмов на одной подвыборке. Прочерк означает, что метрика не определена.", ss["Cap"]))
    story += fig("cluster_selection.png", width=15 * CM,
                 caption="Рисунок 10 — Подбор числа групп по силуэту и устойчивости; для кластеризации по плотности показаны силуэт и доля шума.")
    story += fig("ward_dendrogram.png", width=14 * CM,
                 caption="Рисунок 11 — Дерево слияний агломеративного алгоритма на 60 наблюдениях; по оси ординат расстояние объединения.")
    story += fig("dbscan_k_distance.png", width=14 * CM,
                 caption="Рисунок 12 — Расстояние до k-го соседа и рассмотренные значения радиуса; излом используется для обоснования диапазона.")
    story += fig("cluster_plane.png", width=16 * CM,
                 caption="Рисунок 13 — Все три алгоритма в одной плоскости PCA; серые треугольники показывают шум, красный контур — брак.")
    story += fig("cluster_fail_share.png", width=15 * CM,
                 caption="Рисунок 14 — Доля брака внутри групп; сравнение выполнено для групп не менее 20 наблюдений.")
    story += fig("cluster_reconstruction.png", width=15 * CM,
                 caption="Рисунок 15 — Средняя ошибка восстановления внутри групп в стандартизованных единицах.")

    story.append(P(
        f"Наибольший силуэт среди алгоритмов с определённой метрикой у {best_cluster['method']} "
        f"({fmt(best_cluster['silhouette'])}); наибольшая устойчивость к повторным выборкам у "
        f"{stable_cluster['method']} (ARI {fmt(stable_cluster['stability_ari'])}). Кластеризация по плотности "
        f"отнесла к шуму {fmt(cluster[cluster['method'] == 'DBSCAN']['noise_share'].iloc[0] * 100, 1)} % точек; "
        "метрики для неё считались только на оставшихся точках. Самую высокую долю брака среди групп не менее "
        f"20 наблюдений имеет группа {worst['cluster']} алгоритма {worst['method']}: {fmt(worst['fail_share'] * 100, 1)} % "
        f"из {int(worst['n'])} изделий (p = {pfmt(summary['p_value_cluster_fail_share'])} по точному критерию Фишера). "
        f"При выбранном числе групп вторая группа содержит {min_selected_size} наблюдение, поэтому говорить о двух "
        "полноценных режимах нельзя: найдена одна основная группа и отдельная редкая точка. Отсутствие двух "
        "устойчивых групп допустимо; устойчивость проверена числами, а не желаемой картинкой.", ss["BodyJSmall"]
    ))

    story.append(P("4 Модели и подбор параметров", ss["H1c"]))
    story.append(P(
        "Базой служит простая модель, предсказывающая большинство классов. Сравнены логистическая регрессия, "
        "k-ближайшие соседи, метод опорных векторов с RBF-ядром, решающее дерево, случайный лес и градиентный "
        "бустинг. Гиперпараметры подобраны только на обучении; основная метрика — PR-AUC. Модели получают латентное "
        "представление из 30 компонент, порог выбран по вневыборочным оценкам на обучающей части.", ss["BodyJ"]
    ))

    cmp_rows = [["Модель", "CV PR-AUC", "Test PR-AUC", "ROC-AUC", "F1", "Recall", "Precision", "Bal. acc."]]
    for _, row in cmp.sort_values("cv_pr_auc_mean", ascending=False).iterrows():
        cmp_rows.append([
            row["label"],
            f"{fmt(row['cv_pr_auc_mean'])}±{fmt(row['cv_pr_auc_std'])}",
            fmt(row["test_pr_auc"]), fmt(row["test_roc_auc"]), fmt(row["test_f1"]),
            fmt(row["test_recall"]), fmt(row["test_precision"]), fmt(row["test_balanced_accuracy"]),
        ])
    story.append(tbl(cmp_rows, col_widths=[3.1 * CM, 1.8 * CM, 1.4 * CM, 1.2 * CM, 1.0 * CM, 1.1 * CM, 1.2 * CM, 1.2 * CM], fontsize=6.8))
    story.append(P("Таблица 5 — Сводка моделей. Порог выбран по максимуму F1 на обучающей части.", ss["Cap"]))
    story += fig("cv_comparison.png", width=14 * CM, caption="Рисунок 16 — Сравнение моделей по PR-AUC в кросс-валидации.")
    story += fig("search_tree_heatmap.png", width=11 * CM, caption="Рисунок 17 — Поиск по дереву: средний PR-AUC от глубины и числа листьев.")
    story += fig("search_hgb_heatmap.png", width=11 * CM, caption="Рисунок 18 — Поиск по бустингу: шаг обучения и число итераций.")

    story.append(P("5 Поведение деревьев и ансамблей", ss["H1c"]))
    story += fig("tree_complexity.png", width=15 * CM, caption="Рисунок 19 — Рост сложности дерева сильнее повышает качество на обучении, чем на проверке.")
    story += fig("forest_estimators.png", width=13 * CM, caption="Рисунок 20 — Качество случайного леса стабилизируется при увеличении числа деревьев.")
    story += fig("boosting_iterations.png", width=13 * CM, caption="Рисунок 21 — Влияние числа итераций и шага обучения на градиентный бустинг.")

    story.append(P("6 Качество на тесте", ss["H1c"]))
    story += fig("roc_curves.png", width=12.5 * CM, caption="Рисунок 22 — ROC-кривые на тесте.")
    story += fig("pr_curves.png", width=12.5 * CM, caption="Рисунок 23 — Precision-Recall кривые; пунктир равен доле брака.")
    story.append(P(
        f"Итоговая модель — {summary['best_label']}. Порог {fmt(best['threshold'])} выбран по максимуму F1 на "
        f"вневыборочных оценках обучения. На тесте: precision {fmt(best['test_precision'])}, recall "
        f"{fmt(best['test_recall'])}, F1 {fmt(best['test_f1'])}, ROC-AUC {fmt(best['test_roc_auc'])}, "
        f"PR-AUC {fmt(best['test_pr_auc'])}.", ss["BodyJ"],
    ))

    cm = pd.read_csv(RESULTS / "confusion_matrix.csv", index_col=0)
    cm_rows = [
        ["", "Предсказан годный", "Предсказан брак"],
        ["Факт годный", str(int(cm.loc["pass", "pred_pass"])), str(int(cm.loc["pass", "pred_fail"]))],
        ["Факт брак", str(int(cm.loc["fail", "pred_pass"])), str(int(cm.loc["fail", "pred_fail"]))],
    ]
    story.append(tbl(cm_rows, col_widths=[3.5 * CM, 3.5 * CM, 3.5 * CM]))
    story.append(P("Таблица 6 — Матрица ошибок итоговой модели на тесте.", ss["Cap"]))
    story += fig("confusion_matrix.png", width=10 * CM, caption="Рисунок 24 — Нормированная матрица ошибок.")
    story += fig("threshold_curve.png", width=14 * CM, caption="Рисунок 25 — Precision, recall и F1 в зависимости от порога.")
    story += fig("permutation_importance.png", width=14 * CM, caption="Рисунок 26 — Важность каналов для итоговой модели.")

    story.append(P("7 Аномалии и разбиение по времени", ss["H1c"]))
    story.append(P(
        f"Поиск аномалий обучен без меток. На тесте ROC-AUC {fmt(iso['roc_auc'])}, PR-AUC {fmt(iso['pr_auc'])}, "
        f"recall {fmt(iso['recall'])}, precision {fmt(iso['precision'])}. Метод выделяет редкие наблюдения; "
        "совпадение с браком оценивается по метрикам, а не по визуальному впечатлению.", ss["BodyJ"],
    ))
    t_rows = [["Модель", "PR-AUC случайное", "PR-AUC по времени", "F1 случайное", "F1 по времени"]]
    for _, row in time_df.iterrows():
        t_rows.append([
            row["label"], fmt(row["random_split_pr_auc"]), fmt(row["time_split_pr_auc"]),
            fmt(row["random_split_f1"]), fmt(row["time_split_f1"]),
        ])
    story.append(tbl(t_rows, col_widths=[3.6 * CM, 2.6 * CM, 2.6 * CM, 2.2 * CM, 2.2 * CM]))
    story.append(P("Таблица 7 — Случайное и хронологическое разбиение.", ss["Cap"]))
    story += fig("time_split_comparison.png", width=14 * CM, caption="Рисунок 27 — Сравнение случайного и хронологического разбиения.")

    story.append(P("8 Выводы", ss["H1c"]))
    story.append(P(
        f"Обнаруженное свойство системы: изменчивость сотен каналов описывается малым числом общих направлений. "
        f"Первые 30 компонент объясняют {fmt(total_variance_30 * 100, 1)} % дисперсии, а отложенные бракованные "
        f"изделия в среднем восстанавливаются хуже годных: {fmt(recon30['recon_fail'])} против {fmt(recon30['recon_pass'])} "
        f"в стандартизованных единицах, но различие не статистически значимо (p = {pfmt(summary['p_value_reconstruction'])}). "
        f"Кластеризация указывает на одну основную группу: при выбранном числе групп вторая содержит "
        f"{min_selected_size} наблюдение. Доля брака в основной группе — {fmt(worst['fail_share'] * 100, 1)} %, "
        "что близко к общей доле; это не превращает кластер в физический механизм брака.",
        ss["BodyJ"],
    ))
    story.append(P(
        "Часть результата — артефакт масштаба и алгоритма. Каналы с большим исходным размахом доминируют без "
        "стандартизации, поэтому сравнение восстановления выполнено в общей шкале. Метод k-средних и "
        "агломеративный алгоритм ищут компактные выпуклые группы, а кластеризация по плотности дополнительно помечает "
        "разреженные точки как шум. Нагрузки факторного анализа показывают вклад канала в латентную модель, но не "
        "именуют физический механизм.",
        ss["BodyJ"],
    ))
    story.append(P(
        f"Устойчивость проверена повторными выборками и отдельным хронологическим разбиением. Лучшее значение "
        f"устойчивости — {fmt(stable_cluster['stability_ari'])} у {stable_cluster['method']}. На тесте PR-AUC "
        f"итоговой модели равен {fmt(best['test_pr_auc'])}; при переносе на будущие партии качество может измениться, "
        "поэтому выводы об устойчивости ограничены этим набором данных.", ss["BodyJ"],
    ))
    story.append(P(
        "Нельзя утверждать, что компоненты или факторы являются конкретными физическими механизмами: каналы "
        "анонимны, единицы не описаны, а факторы определены не однозначно. Нельзя переносить метки кластеризации "
        "по плотности и агломеративного алгоритма на новые изделия без отдельной процедуры. Нельзя делать "
        "причинный вывод из связи группы с браком: это результат после выбора числа групп, а не независимая проверка гипотезы.",
        ss["BodyJ"],
    ))

    story.append(P("9 Ограничения", ss["H1c"]))
    story.append(bullets([
        "Названия и единицы измерительных каналов в источнике не раскрыты.",
        "Брак редкий: 104 случая из 1567, поэтому метрики зависят от разбиения.",
        "Число групп и параметры плотности выбраны по обучающей подвыборке; метки брака использованы только для последующей проверки состава групп.",
        "Сравнение доли брака выполнено для групп не менее 20 наблюдений и носит постфактумный характер.",
        "Часть строк имеет одинаковую метку времени; идентификаторы партий в наборе отсутствуют.",
        "Кластеризация по плотности и агломеративный алгоритм не имеют стандартной процедуры переноса на новые объекты.",
        "Дополнительные методы сокращения размерности не применялись: в этих данных они не дают проверяемой физической интерпретации.",
        "Хронологический тест показывает возможный дрейф процесса и ограничивает перенос на будущие партии.",
    ], "BodyJSmall"))

    story.append(P("Литература", ss["H1c"]))
    story.append(bullets([
        "McCann M., Johnston A. SECOM [Dataset]. UCI Machine Learning Repository, 2008. https://doi.org/10.24432/C54305",
        "Pedregosa F. et al. Scikit-learn: Machine Learning in Python // Journal of Machine Learning Research. 2011. Vol. 12. P. 2825–2830.",
        "ГОСТ 7.32-2017. Отчёт о научно-исследовательской работе. Общие требования и правила оформления.",
    ], "BodyJSmall"))

    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4, leftMargin=1.8 * CM, rightMargin=1.8 * CM,
        topMargin=1.5 * CM, bottomMargin=1.5 * CM,
        title="SECOM: латентные факторы и кластеры", author="Machine Learning in Mechanics",
    )
    doc.build(story)
    print("Report:", OUT)
    return OUT


if __name__ == "__main__":
    build()
