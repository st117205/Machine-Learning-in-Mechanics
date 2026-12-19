"""Сборка PDF-отчёта по заданию 2 из сохранённых результатов.

Запуск из каталога assignment-2: py -m src.report
Обычный сценарий: py -m src.main (расчёт и сборка PDF).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PDF_PATH = OUT / "report.pdf"

def _register_fonts() -> tuple[str, str, str]:
    # ГОСТ 7.32-2017 обычно оформляют шрифтом Times New Roman.
    candidates = [
        (Path(r"C:\Windows\Fonts\times.ttf"), Path(r"C:\Windows\Fonts\timesbd.ttf"), Path(r"C:\Windows\Fonts\timesi.ttf")),
        (Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf", Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf", Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Oblique.ttf"),
    ]
    for regular, bold, italic in candidates:
        if regular.exists() and bold.exists() and italic.exists():
            pdfmetrics.registerFont(TTFont("BodyFont", str(regular)))
            pdfmetrics.registerFont(TTFont("BodyFont-Bold", str(bold)))
            pdfmetrics.registerFont(TTFont("BodyFont-Italic", str(italic)))
            return "BodyFont", "BodyFont-Bold", "BodyFont-Italic"
    raise RuntimeError("No usable TTF fonts found")

FONT, FONT_BOLD, FONT_ITALIC = _register_fonts()

styles = getSampleStyleSheet()
styles.add(ParagraphStyle("TitleRU", parent=styles["Title"], fontName=FONT_BOLD, fontSize=16, leading=22, alignment=TA_CENTER, spaceAfter=10))
styles.add(ParagraphStyle("SubRU", parent=styles["Normal"], fontName=FONT, fontSize=12, leading=16, alignment=TA_CENTER, spaceAfter=6))
styles.add(ParagraphStyle("Body", parent=styles["Normal"], fontName=FONT, fontSize=12, leading=18, alignment=TA_JUSTIFY, spaceAfter=2, firstLineIndent=12.5 * mm))
styles.add(ParagraphStyle("BodyNoIndent", parent=styles["Normal"], fontName=FONT, fontSize=12, leading=18, alignment=TA_JUSTIFY, spaceAfter=2))
styles.add(ParagraphStyle("H1", parent=styles["Normal"], fontName=FONT_BOLD, fontSize=14, leading=20, spaceBefore=6, spaceAfter=6, alignment=TA_CENTER))
styles.add(ParagraphStyle("H2", parent=styles["Normal"], fontName=FONT_BOLD, fontSize=13, leading=18, spaceBefore=4, spaceAfter=4))
styles.add(ParagraphStyle("Caption", parent=styles["Normal"], fontName=FONT, fontSize=11, leading=14, alignment=TA_CENTER, spaceBefore=2, spaceAfter=6))
styles.add(ParagraphStyle("Cell", fontName=FONT, fontSize=9, leading=11))
styles.add(ParagraphStyle("CellSmall", fontName=FONT, fontSize=8.5, leading=10))
styles.add(ParagraphStyle("CellHead", fontName=FONT_BOLD, fontSize=9, leading=11, textColor=colors.white))


def p(text: str, style: str = "Body") -> Paragraph:
    return Paragraph(text, styles[style])


def fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, (float, np.floating)) and pd.isna(value)):
        return "-"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}".replace(",", " ")
    if isinstance(value, (float, np.floating)):
        if abs(value) >= 1000:
            return f"{value:,.0f}".replace(",", " ")
        if 0 < abs(value) < 0.001:
            return f"{value:.2e}".replace(".", ",")
        return f"{value:.{digits}f}".replace(".", ",")
    return str(value)


def pct(value, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%".replace(".", ",")


def table(data: pd.DataFrame, widths: list[float], font_size: str = "Cell") -> Table:
    header = [p(html.escape(str(column)), "CellHead") for column in data.columns]
    body = []
    for row in data.itertuples(index=False):
        body.append([p(html.escape(fmt(value)), font_size) for value in row])
    result = Table([header] + body, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F6A")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#777777")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return result


def figure(name: str, width: float) -> Image:
    image = Image(str(OUT / name))
    image.drawHeight = image.imageHeight * width / image.imageWidth
    image.drawWidth = width
    return image


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont(FONT, 12)
    canvas.setFillColor(colors.HexColor("#333333"))
    canvas.drawCentredString(A4[0] / 2, 10 * mm, str(doc.page))
    canvas.restoreState()


def build_report() -> Path:
    comparison = pd.read_csv(OUT / "model_comparison.csv")
    data_summary = pd.read_csv(OUT / "data_summary.csv")
    confusion = pd.read_csv(OUT / "confusion_counts.csv")
    threshold_effect = pd.read_csv(OUT / "threshold_effect.csv")
    search_space = pd.read_csv(OUT / "search_space.csv")
    importance = pd.read_csv(OUT / "permutation_importance.csv")
    error_shift = pd.read_csv(OUT / "error_feature_shift.csv")
    scaling = pd.read_csv(OUT / "scaling_check.csv")
    tree_depth = pd.read_csv(OUT / "tree_depth.csv")
    tree_leaf = pd.read_csv(OUT / "tree_leaf.csv")
    forest_estimators = pd.read_csv(OUT / "forest_estimators.csv")
    hgb_search = pd.read_csv(OUT / "cv_results_hgb.csv")
    boosting_curve = pd.read_csv(OUT / "boosting_iterations.csv")
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))

    final = comparison.iloc[0]
    final_name = final["label"]
    final_metrics = summary["selected_metrics"]
    train_row = data_summary[data_summary["split"] == "train"].iloc[0]
    test_row = data_summary[data_summary["split"] == "test"].iloc[0]
    missing_share = train_row["missing_cells"] / (train_row["rows"] * train_row["features"])
    default_row = threshold_effect.iloc[1]
    f1_row = threshold_effect.iloc[2]
    unrestricted_tree = tree_depth[tree_depth["max_depth"] == -1].iloc[0]
    best_leaf = tree_leaf.loc[tree_leaf["validation_error"].idxmin()]
    forest_best = forest_estimators.loc[forest_estimators["mean_error"].idxmin()]
    forest_stable = forest_estimators.loc[forest_estimators["std_error"].idxmin()]
    boosting_best = boosting_curve.loc[boosting_curve["validation_log_loss"].idxmin()]
    hgb_best_values = {
        name: hgb_search.groupby(f"param_model__{name}")["mean_test_score"].mean().idxmax()
        for name in ["learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf"]
    }
    boost_rates = sorted(boosting_curve["learning_rate"].unique())
    boost_slow = boosting_curve[boosting_curve["learning_rate"] == boost_rates[0]].loc[
        boosting_curve[boosting_curve["learning_rate"] == boost_rates[0]]["validation_log_loss"].idxmin()
    ]
    boost_fast = boosting_curve[boosting_curve["learning_rate"] == boost_rates[-1]].loc[
        boosting_curve[boosting_curve["learning_rate"] == boost_rates[-1]]["validation_log_loss"].idxmin()
    ]
    best_acc = comparison.loc[comparison["test_accuracy"].idxmax()]
    best_auc = comparison.loc[comparison["test_roc_auc"].idxmax()]
    cheapest = comparison.loc[comparison["test_cost"].idxmin()]

    model_table = comparison[
        ["label", "cv_pr_auc", "test_pr_auc", "test_roc_auc", "test_precision", "test_recall", "test_f1", "test_cost", "test_accuracy"]
    ].copy()
    model_table["cv_pr_auc"] = comparison.apply(
        lambda row: f"{row['cv_pr_auc']:.3f} ± {row['cv_pr_auc_std']:.3f}".replace(".", ","),
        axis=1,
    )
    model_table = model_table.rename(columns={
        "label": "Модель",
        "cv_pr_auc": "CV PR-AUC",
        "test_pr_auc": "PR-AUC",
        "test_roc_auc": "ROC-AUC",
        "test_precision": "Precision",
        "test_recall": "Recall",
        "test_f1": "F1",
        "test_cost": "Стоимость",
        "test_accuracy": "Accuracy",
    })

    confusion_table = confusion.rename(columns={"label": "Модель", "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP", "test_cost": "Стоимость"})
    threshold_table = threshold_effect[["rule", "threshold", "accuracy", "precision", "recall", "f1", "cost"]].rename(
        columns={"rule": "Правило", "threshold": "Порог", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "cost": "Стоимость"}
    )
    data_table = data_summary.copy()
    data_table["positive_share"] = data_table["positive_share"].map(lambda value: pct(value))
    data_table["missing_share"] = (data_table["missing_cells"] / (data_table["rows"] * data_table["features"])).map(lambda value: pct(value))
    data_table = data_table[["split", "rows", "positive", "positive_share", "features", "missing_share"]].rename(
        columns={"split": "Часть", "rows": "Строк", "positive": "APS", "positive_share": "Доля APS", "features": "Признаков", "missing_share": "Доля пропусков"}
    )
    data_table["Часть"] = data_table["Часть"].map({"train": "Обучение", "test": "Проверка"})

    scaling_table = scaling.rename(columns={"model": "Модель", "variant": "Вариант", "cv_pr_auc_mean": "CV PR-AUC", "cv_pr_auc_std": "Ст. откл."})
    error_table = error_shift.head(8).rename(columns={"group": "Группа", "feature": "Признак", "median_error": "Медиана (ошибки)", "median_reference": "Медиана (сравнение)", "robust_shift": "Сдвиг", "n_error": "n ошибок", "n_reference": "n сравнение"})

    story = []
    # Title page
    story.append(Spacer(1, 35 * mm))
    story.append(p("Федеральное государственное автономное образовательное учреждение<br/>высшего образования", "SubRU"))
    story.append(Spacer(1, 10 * mm))
    story.append(p("ОТЧЁТ", "TitleRU"))
    story.append(p("по заданию 2 по дисциплине<br/>«Машинное обучение в механике»", "SubRU"))
    story.append(Spacer(1, 8 * mm))
    story.append(p("Тема: классификация отказов пневмосистемы Scania APS", "SubRU"))
    story.append(Spacer(1, 65 * mm))
    story.append(p("Исполнитель: ST117205", "BodyNoIndent"))
    story.append(p("Год: 2026", "BodyNoIndent"))
    story.append(PageBreak())

    # Summary
    story.append(p("Реферат", "H1"))
    story.append(p(
        f"Отчёт по классификации отказов на наборе Scania APS Failure (UCI IDA2016Challenge). "
        f""
        f"Цель работы: сравнить модели классификации при сильном дисбалансе классов и выбрать рабочий порог по стоимости ошибок. "
        f"Использованы исходные данные UCI, библиотеки pandas, scikit-learn, matplotlib, reportlab. "
        f"Лучшая модель по CV PR-AUC: {final_name}. На проверочной части PR-AUC {fmt(final['test_pr_auc'])}, "
        f"ROC-AUC {fmt(final['test_roc_auc'])}, recall {fmt(final['test_recall'])}, precision {fmt(final['test_precision'])}, "
        f"стоимость ошибок {fmt(final['test_cost'])} при пороге {fmt(final['threshold'])}. "
        f"При пороге 0,5 стоимость возрастает до {fmt(final['test_cost_default'])} из-за роста числа пропущенных отказов APS.", "Body"))

    story.append(p("Содержание", "H1"))
    for line in [
        "Введение",
        "1 Постановка задачи",
        "2 Данные",
        "3 Метод",
        "4 Результаты",
        "5 Выводы",
        "Список использованных источников",
        "Приложение А Параметры поиска",
    ]:
        story.append(p(line, "BodyNoIndent"))

    story.append(PageBreak())
    story.append(p("Введение", "H1"))
    story.append(p(
        "В задаче нужно отличать отказ пневмосистемы APS грузовика Scania от отказов других подсистем по анонимным показаниям датчиков. "
        "Цена ошибок несимметрична: ложная проверка стоит 10 условных единиц, а пропуск отказа APS стоит 500. "
        "Поэтому модель выбиралась не по accuracy, а по PR-AUC и по стоимости ошибок на проверке.", "Body"))
    story.append(p(
        "Проверка на данных, которые не участвовали в обучении и подборе параметров, использована один раз после выбора модели.", "Body"))

    story.append(p("1 Постановка задачи", "H1"))
    story.append(p(
        "Исходные данные: обучающая и проверочная выборки Scania APS Failure. Целевой класс 1 соответствует отказу APS, класс 0 : отказу другой подсистемы. "
        "Нужно было выполнить следующее:", "Body"))
    for item in [
        "сравнить DummyClassifier и не менее трёх базовых классификаторов, а также дерево решений, случайный лес и градиентный бустинг;",
        "подобрать гиперпараметры по обучающей выборке с кросс-валидацией;",
        "выбрать рабочий порог по стоимости ошибок;",
        "оценить качество на отложенной проверочной выборке и собрать воспроизводимый отчёт.",
    ]:
        story.append(p(item, "BodyNoIndent",) if False else Paragraph(f"• {html.escape(item)}", styles["BodyNoIndent"]))

    story.append(p("2 Данные", "H1"))
    story.append(p(
        f"В обучающей части {int(train_row['rows']):,} строк, из них {int(train_row['positive'])} отказов APS ({pct(train_row['positive_share'])}). ".replace(",", " ") +
        f"В проверочной части {int(test_row['rows']):,} строк, из них {int(test_row['positive'])} отказов APS ({pct(test_row['positive_share'])}). ".replace(",", " ") +
        f"Всего признаков: {int(train_row['features'])}. Доля пропусков в обучающей части: {pct(missing_share)}. "
        f"Признаки анонимизированы, поэтому интерпретация ограничена статистическими связями в данных.", "Body"))
    story.append(p("Таблица 1 : Сводка по данным", "Caption"))
    story.append(table(data_table, [35*mm, 25*mm, 20*mm, 25*mm, 25*mm, 30*mm]))
    story.append(Spacer(1, 2*mm))
    story.append(figure("class_balance.png", 120 * mm))
    story.append(p("Рисунок 1 : Распределение классов. Доля отказов APS мала, поэтому accuracy плохо отражает качество.", "Caption"))
    story.append(figure("missing_values.png", 125 * mm))
    story.append(p("Рисунок 2 : Доля пропусков по наиболее неполным признакам.", "Caption"))

    story.append(p("3 Метод", "H1"))
    story.append(p(
        "Пропуски заполнены медианой по обучающей части, отдельно добавлены индикаторы пропусков. "
        "Для логистической регрессии, kNN и SVM признаки масштабировались. "
        "Для дерева, случайного леса и градиентного бустинга масштабирование не применялось.", "Body"))
    story.append(p(
        "Сравнивались DummyClassifier, LogisticRegression, KNeighborsClassifier, SVC с RBF-ядром, DecisionTreeClassifier, RandomForestClassifier и HistGradientBoostingClassifier. "
        "Gradient boosting выбран как реализация градиентного бустинга в scikit-learn (HistGradientBoostingClassifier).", "Body"))
    story.append(p(
        "Подбор параметров выполнялся только на обучающей части: GridSearchCV для простых моделей и RandomizedSearchCV (8 вариантов) для градиентного бустинга. "
        "Кросс-валидация стратифицированная, 3 фолда. Основная метрика выбора: PR-AUC (average precision). "
        "Дополнительно считались ROC-AUC, precision, recall, F1, balanced accuracy и стоимость ошибок.", "Body"))
    story.append(p(
        "Порог выбирался по out-of-fold оценкам обучающей выборки по минимуму стоимости `10*FP + 500*FN`. "
        "Порог 0,5 показан как контрольная точка. Проверочная выборка использована один раз после выбора модели и порога.", "Body"))
    story.append(p(
        "Случайные состояния зафиксированы (`random_state=42`). Зависимости перечислены в `requirements.txt`. "
        "Одна команда `py -m src.main` выполняет чтение данных, подготовку, разбиение, подбор параметров, обучение, расчёт метрик, построение рисунков и таблиц и сборку PDF.", "BodyNoIndent"))

    story.append(p("4 Результаты", "H1"))
    story.append(p(
        f"По CV PR-AUC лучшая модель: {final_name}. "
        f"На проверочной части при рабочем пороге {fmt(final['threshold'])}: PR-AUC {fmt(final['test_pr_auc'])}, ROC-AUC {fmt(final['test_roc_auc'])}, "
        f"precision {fmt(final['test_precision'])}, recall {fmt(final['test_recall'])}, F1 {fmt(final['test_f1'])}, accuracy {fmt(final['test_accuracy'])}, "
        f"стоимость {fmt(final['test_cost'])}.", "Body"))
    story.append(p("Таблица 2 : Сравнение моделей на проверочной части", "Caption"))
    story.append(table(model_table, [28*mm, 20*mm, 14*mm, 14*mm, 15*mm, 13*mm, 12*mm, 18*mm, 16*mm], font_size="CellSmall"))
    story.append(Spacer(1, 2*mm))
    story.append(p(
        f"Самая высокая accuracy у модели {best_acc['label']} ({fmt(best_acc['test_accuracy'])}), но она пропускает {int(best_acc['fn'])} отказов APS. "
        f"Самый высокий ROC-AUC у модели {best_auc['label']} ({fmt(best_auc['test_roc_auc'])}). "
        f"Наименьшая стоимость у модели {cheapest['label']} ({fmt(cheapest['test_cost'])}). "
        f"Для этой задачи приоритетна стоимость ошибок, поэтому итоговая модель выбрана по CV PR-AUC и затем проверена по стоимости на отложенной выборке.", "Body"))
    story.append(figure("cv_comparison.png", 150 * mm))
    story.append(p("Рисунок 3 : PR-AUC по кросс-валидации (среднее и разброс).", "Caption"))

    story.append(p("4.1 Матрицы ошибок и порог", "H2"))
    story.append(p("Таблица 3 : Матрица ошибок на проверочной части (рабочий порог)", "Caption"))
    story.append(table(confusion_table, [40*mm, 18*mm, 18*mm, 18*mm, 18*mm, 25*mm]))
    story.append(p(
        f"У итоговой модели {int(final['fn'])} пропусков APS и {int(final['fp'])} ложных тревог. "
        f"DummyClassifier не даёт ложных тревог, но пропускает все {int(comparison[comparison['model']=='dummy'].iloc[0]['fn'])} отказов APS, "
        f"поэтому его стоимость максимальна ({fmt(comparison[comparison['model']=='dummy'].iloc[0]['test_cost'])}).", "Body"))
    story.append(p("Таблица 4 : Влияние порога для итоговой модели", "Caption"))
    story.append(table(threshold_table, [45*mm, 22*mm, 18*mm, 18*mm, 16*mm, 16*mm, 20*mm]))
    story.append(p(
        f"Рабочий порог {fmt(final['threshold'])} даёт стоимость {fmt(final['test_cost'])}. "
        f"Порог 0,5 повышает precision до {fmt(default_row['precision'])}, но recall падает до {fmt(default_row['recall'])}, "
        f"а стоимость растёт до {fmt(default_row['cost'])}. Порог по максимуму F1 также хуже по стоимости ({fmt(f1_row['cost'])}).", "Body"))
    story.append(figure("confusion_matrix.png", 95 * mm))
    story.append(p("Рисунок 4 : Нормированная матрица ошибок итоговой модели.", "Caption"))
    story.append(figure("threshold_metrics.png", 150 * mm))
    story.append(p("Рисунок 5 : Precision, recall и F1 в зависимости от порога. Вертикальные линии показывают рабочий порог и 0,5.", "Caption"))
    story.append(figure("cost_vs_threshold.png", 150 * mm))
    story.append(p("Рисунок 6 : Стоимость ошибок на обучающей (OOF) и проверочной частях. Минимум по OOF близок к минимуму на проверке.", "Caption"))
    story.append(figure("roc_curves.png", 120 * mm))
    story.append(p("Рисунок 7 : ROC-кривые на проверочной части.", "Caption"))
    story.append(figure("pr_curves.png", 120 * mm))
    story.append(p("Рисунок 8 : PR-кривые на проверочной части. Пунктир : доля положительного класса.", "Caption"))

    story.append(p("4.2 Поведение дерева, леса и бустинга", "H2"))
    story.append(figure("tree_complexity.png", 150 * mm))
    story.append(p(
        f"Рисунок 9 : Ошибка одного дерева на обучении и валидации. При неограниченной глубине ошибка на обучении равна {fmt(unrestricted_tree['train_error'])}, "
        f"а ошибка на валидации {fmt(unrestricted_tree['validation_error'])}. "
        f"По min_samples_leaf лучший результат на валидации получен при значении {int(best_leaf['min_samples_leaf'])}.", "Caption"))
    story.append(figure("forest_estimators.png", 145 * mm))
    story.append(p(
        f"Рисунок 10 : Ошибка случайного леса при разном числе деревьев. Лучшее среднее значение по пяти запускам достигнуто при {int(forest_best['n_estimators'])} деревьях "
        f"({fmt(forest_best['mean_error'])}), наименьший разброс : при {int(forest_stable['n_estimators'])} ({fmt(forest_stable['std_error'])}).", "Caption"))
    story.append(figure("boosting_iterations.png", 145 * mm))
    story.append(p(
        f"Рисунок 11 : Log loss градиентного бустинга на валидации. Для learning_rate={boost_fast['learning_rate']:g} минимум достигнут около {int(boost_fast['max_iter'])} итераций, "
        f"для learning_rate={boost_slow['learning_rate']:g} : около {int(boost_slow['max_iter'])}.", "Caption"))
    story.append(figure("forest_grid.png", 120 * mm))
    story.append(p("Рисунок 12 : Влияние max_depth и min_samples_leaf на CV PR-AUC случайного леса.", "Caption"))
    story.append(figure("forest_hyperparameters.png", 150 * mm))
    story.append(p("Рисунок 13 : Влияние параметров случайного леса.", "Caption"))
    story.append(figure("boosting_hyperparameters.png", 150 * mm))
    story.append(p(
        f"Рисунок 14 : Влияние параметров градиентного бустинга. По среднему CV PR-AUC лучшие значения: learning_rate={hgb_best_values['learning_rate']:g}, "
        f"max_iter={int(hgb_best_values['max_iter'])}, max_leaf_nodes={int(hgb_best_values['max_leaf_nodes'])}, min_samples_leaf={int(hgb_best_values['min_samples_leaf'])}.", "Caption"))

    story.append(p("4.3 Интерпретация", "H2"))
    story.append(figure("permutation_importance.png", 145 * mm))
    story.append(p("Рисунок 15 : Permutation importance итоговой модели (снижение PR-AUC после перестановки признака).", "Caption"))
    story.append(p("Таблица 5 : Признаки с наибольшим сдвигом между ошибками и контрольной группой", "Caption"))
    story.append(table(error_table, [20*mm, 18*mm, 28*mm, 30*mm, 20*mm, 18*mm, 20*mm], font_size="CellSmall"))
    story.append(figure("score_distribution.png", 145 * mm))
    story.append(p("Рисунок 16 : Распределение оценок итоговой модели для нормальных и отказных наблюдений.", "Caption"))
    story.append(p(
        "Важность признаков и сдвиги распределений показывают, какие каналы связаны с ошибками модели. "
        "Из-за анонимизации признаков это показывает связь в данных, но не физическую причину отказа.", "Body"))
    story.append(figure("class_metrics.png", 120 * mm))
    story.append(p("Рисунок 17 : Precision, recall и F1 для положительного и отрицательного класса.", "Caption"))
    story.append(p("Таблица 6 : Проверка влияния масштабирования", "Caption"))
    story.append(table(scaling_table, [45*mm, 55*mm, 30*mm, 25*mm]))
    story.append(p("Для дерева масштабирование не улучшило результат, поэтому в итоговом сравнении дерево использовано без масштабирования.", "BodyNoIndent"))
    story.append(figure("scaling_check.png", 120 * mm))
    story.append(p("Рисунок 18 : Проверка масштабирования для дерева решений.", "Caption"))

    story.append(p("5 Выводы", "H1"))
    conclusions = [
        f"Лучшая модель по CV PR-AUC: {final_name}. На проверочной части PR-AUC {fmt(final['test_pr_auc'])}, ROC-AUC {fmt(final['test_roc_auc'])}, стоимость {fmt(final['test_cost'])}.",
        f"Рабочий порог {fmt(final['threshold'])} выбран по out-of-fold стоимости и даёт recall {fmt(final['test_recall'])} при precision {fmt(final['test_precision'])}. Порог 0,5 увеличивает стоимость до {fmt(final['test_cost_default'])}.",
        f"Accuracy вводит в заблуждение: DummyClassifier имеет accuracy {fmt(comparison[comparison['model']=='dummy'].iloc[0]['test_accuracy'])}, но пропускает все отказы APS.",
        "Одно дерево быстро переобучается. Случайный лес и градиентный бустинг дают более устойчивый результат.",
        "Стоимость ошибок задана условием. Признаки анонимны. Проверка выполнена на одном отложенном разбиении исходного набора; перенос на другие парки и режимы эксплуатации требует отдельной проверки.",
    ]
    for i, item in enumerate(conclusions, start=1):
        story.append(p(f"{i}. {html.escape(item)}", "BodyNoIndent"))

    story.append(p("Список использованных источников", "H1"))
    refs = [
        "IDA2016Challenge [Dataset]. UCI Machine Learning Repository, 2016. DOI: 10.24432/C5V60Q.",
        "Scania CV AB. APS Failure at Scania Trucks. Industrial Challenge, IDA 2016.",
        "Pedregosa F. et al. Scikit-learn: Machine Learning in Python // Journal of Machine Learning Research. 2011. Vol. 12. P. 2825-2830.",
        "Breiman L. Random Forests // Machine Learning. 2001. Vol. 45. P. 5-32.",
        "Friedman J. H. Greedy Function Approximation: A Gradient Boosting Machine // Annals of Statistics. 2001. Vol. 29, No. 5. P. 1189-1232.",
        "Saito T., Rehmsmeier M. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets // PLoS ONE. 2015. Vol. 10, No. 3. e0118432.",
        "ГОСТ 7.32-2017. Отчёт о научно-исследовательской работе. Структура и правила оформления. М.: Стандартинформ, 2017.",
    ]
    for i, ref in enumerate(refs, start=1):
        story.append(p(f"{i}. {html.escape(ref)}", "BodyNoIndent"))

    story.append(PageBreak())
    story.append(p("Приложение А", "H1"))
    story.append(p("Параметры поиска", "H2"))
    story.append(table(search_space.rename(columns={"model": "Модель", "search": "Метод", "space": "Пространство поиска"}), [42*mm, 35*mm, 88*mm], font_size="CellSmall"))

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=30 * mm,
        rightMargin=15 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title="Отчёт по заданию 2. Scania APS failure",
        author="ST117205",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return PDF_PATH


if __name__ == "__main__":
    print(build_report())
