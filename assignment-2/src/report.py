"""Build the PDF report from the saved result tables and figures.

Run from assignment-2:  py -m src.report
The normal command ``py -m src.main`` calls this builder at the end, so the
report is always produced from the same reproducible run.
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

font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVuSans", str(font_dir / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(font_dir / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSans-Oblique", str(font_dir / "DejaVuSans-Oblique.ttf")))

styles = getSampleStyleSheet()
styles.add(ParagraphStyle("TitleRU", parent=styles["Title"], fontName="DejaVuSans-Bold", fontSize=18, leading=23, alignment=TA_CENTER, spaceAfter=12))
styles.add(ParagraphStyle("SubtitleRU", parent=styles["Normal"], fontName="DejaVuSans", fontSize=12, leading=16, alignment=TA_CENTER, spaceAfter=8))
styles.add(ParagraphStyle("H1", parent=styles["Heading1"], fontName="DejaVuSans-Bold", fontSize=13, leading=16, spaceBefore=12, spaceAfter=6))
styles.add(ParagraphStyle("H2", parent=styles["Heading2"], fontName="DejaVuSans-Bold", fontSize=10.5, leading=13, spaceBefore=9, spaceAfter=4))
styles.add(ParagraphStyle("Body", parent=styles["BodyText"], fontName="DejaVuSans", fontSize=8.7, leading=12.0, alignment=TA_JUSTIFY, spaceAfter=5))
styles.add(ParagraphStyle("Small", parent=styles["BodyText"], fontName="DejaVuSans", fontSize=7.4, leading=9.6, spaceAfter=3))
styles.add(ParagraphStyle("Caption", parent=styles["BodyText"], fontName="DejaVuSans-Oblique", fontSize=7.2, leading=9.2, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8))
styles.add(ParagraphStyle("Cell", fontName="DejaVuSans", fontSize=6.7, leading=8.1))
styles.add(ParagraphStyle("CellSmall", fontName="DejaVuSans", fontSize=6.2, leading=7.5))
styles.add(ParagraphStyle("CellHead", fontName="DejaVuSans-Bold", fontSize=6.7, leading=8.1, textColor=colors.white))
styles.add(ParagraphStyle("BulletRU", parent=styles["BodyText"], fontName="DejaVuSans", fontSize=8.7, leading=12.0, leftIndent=14, bulletIndent=4, spaceAfter=3))


def p(text: str, style: str = "Body") -> Paragraph:
    return Paragraph(text, styles[style])


def fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, (float, np.floating)) and pd.isna(value)):
        return "—"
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
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c4d0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")]),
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
    canvas.setFont("DejaVuSans", 7)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(18 * mm, 9 * mm, "Отчёт по заданию 2. Отказ пневмосистемы Scania")
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"стр. {doc.page}")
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
        ["label", "cv_pr_auc", "test_roc_auc", "test_pr_auc", "test_cost", "test_accuracy", "test_balanced_accuracy", "test_precision", "test_recall", "test_f1"]
    ].copy()
    model_table["cv_pr_auc"] = comparison.apply(
        lambda row: f"{row['cv_pr_auc']:.3f} ± {row['cv_pr_auc_std']:.3f}".replace(".", ","),
        axis=1,
    )
    model_table = model_table.rename(
        columns={
            "label": "Модель",
            "cv_pr_auc": "CV PR-AUC ± СКО",
            "test_roc_auc": "ROC-AUC",
            "test_pr_auc": "PR-AUC",
            "test_cost": "Стоимость",
            "test_accuracy": "Accuracy",
            "test_balanced_accuracy": "Bal. acc.",
            "test_precision": "Precision",
            "test_recall": "Recall",
            "test_f1": "F1",
        }
    )

    params_table = comparison[["label", "best_params"]].rename(columns={"label": "Модель", "best_params": "Выбранные параметры"})
    confusion_table = confusion.rename(
        columns={"label": "Модель", "tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP", "test_cost": "Стоимость"}
    )
    threshold_table = threshold_effect[["rule", "threshold", "accuracy", "precision", "recall", "f1", "cost"]].rename(
        columns={
            "rule": "Правило",
            "threshold": "Порог",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "cost": "Стоимость",
        }
    )
    data_table = data_summary.copy()
    data_table["positive_share"] = data_table["positive_share"].map(lambda value: pct(value))
    data_table["missing_share"] = data_table["missing_cells"] / (
        data_table["rows"] * data_table["features"]
    )
    data_table = data_table[["split", "rows", "positive", "positive_share", "features", "missing_cells", "missing_share"]].rename(
        columns={
            "split": "Часть",
            "rows": "Строк",
            "positive": "APS",
            "positive_share": "Доля APS",
            "features": "Признаков",
            "missing_cells": "Пропусков",
            "missing_share": "Доля пропусков",
        }
    )
    data_table["Часть"] = data_table["Часть"].map({"train": "Обучение", "test": "Тест"})

    scaling_table = scaling.rename(
        columns={
            "model": "Модель",
            "variant": "Вариант",
            "cv_pr_auc_mean": "CV PR-AUC",
            "cv_pr_auc_std": "СКО",
        }
    )
    error_table = error_shift.head(8).rename(
        columns={
            "group": "Группа",
            "feature": "Признак",
            "median_error": "Медиана ошибки",
            "median_reference": "Медиана сравнения",
            "robust_shift": "Сдвиг",
            "n_error": "n ошибок",
            "n_reference": "n сравнения",
        }
    )

    story: list = []
    story.append(Spacer(1, 55))
    story.append(p("ОТЧЁТ", "TitleRU"))
    story.append(p("по заданию 2", "SubtitleRU"))
    story.append(Spacer(1, 10))
    story.append(p("Машинное обучение в механике", "SubtitleRU"))
    story.append(Spacer(1, 22))
    story.append(p("<b>Вариант 6</b>", "SubtitleRU"))
    story.append(p("Отказ пневмосистемы тяжёлого грузовика", "SubtitleRU"))
    story.append(Spacer(1, 80))
    story.append(p("Исполнитель: ST117205", "SubtitleRU"))
    story.append(p("2026", "SubtitleRU"))
    story.append(PageBreak())

    story.append(p("Аннотация", "H1"))
    story.append(
        p(
            f"По исходным 60 000 учебным и 16 000 тестовым записям Scania я сравнил семь классификаторов "
            f"для выявления отказа пневмосистемы APS. Лучшей по PR-AUC на кросс-валидации стала модель "
            f"«{final_name}». На тесте она даёт PR-AUC {fmt(final['test_pr_auc'])}, ROC-AUC "
            f"{fmt(final['test_roc_auc'])} и стоимость {fmt(final['test_cost'])} при рабочем пороге "
            f"{fmt(final['threshold'])}. Порог 0,5 для той же модели даёт стоимость "
            f"{fmt(final['test_cost_default'])}. Это показывает, что accuracy и ROC-AUC сами по себе "
            f"не задают цену диагностических ошибок."
        )
    )

    story.append(p("Введение", "H1"))
    story.append(
        p(
            "В парке тяжёлых грузовиков отказ пневмосистемы APS приводит к потере тормозной и вспомогательной "
            "функций. Производитель скрыл физический смысл отдельных датчиков, поэтому главный вопрос здесь "
            "не в названии признака, а в том, насколько устойчиво модель отделяет APS-отказ от отказа другой "
            "подсистемы и какую цену имеет ошибка."
        )
    )
    story.append(
        p(
            "Цена задана в условиях задачи: ложная тревога стоит 10, пропуск APS-отказа стоит 500. "
            "Один пропуск эквивалентен 50 ложным тревогам. Поэтому модель, которая экономит на проверках "
            "и пропускает отказы, может выглядеть хорошо по accuracy и плохо по инженерной стоимости."
        )
    )
    story.append(
        p(
            "Работа добавляет к обычному сравнению классификаторов явный выбор рабочего порога по стоимости "
            "и проверку того, что высокая accuracy или ROC-AUC не гарантируют минимум стоимости."
        )
    )

    story.append(p("Постановка задачи", "H1"))
    story.append(
        p(
            "Нужно построить бинарный классификатор: положительный класс — отказ APS, отрицательный — отказ "
            "другой подсистемы. Используется исходное разделение Scania: 60 000 строк для обучения и 16 000 "
            "для окончательной проверки. Пропуски нельзя удалять без количественного обоснования, поэтому "
            "они заполняются внутри обучающего конвейера."
        )
    )
    story.append(p("Задачи работы:", "Body"))
    for item in [
        "сравнить Dummy, логистическую регрессию, kNN, SVM, решающее дерево, случайный лес и градиентный бустинг;",
        "подобрать гиперпараметры только на обучающей части по PR-AUC;",
        "проверить переобучение дерева, поведение леса и бустинга отдельными экспериментами;",
        "выбрать рабочий порог по out-of-fold оценкам и цене 10·FP + 500·FN;",
        "один раз оценить окончательную модель на 16 000 тестовых строках и разобрать ошибки.",
    ]:
        story.append(p(f"• {item}", "BulletRU"))

    story.append(p("Данные", "H1"))
    story.append(
        p(
            "Источник — UCI IDA2016Challenge, данные Scania CV AB по эксплуатации тяжёлых грузовиков. "
            "В таблице 170 анонимизированных признаков: счётчики и гистограммы. Положительный класс "
            f"составляет {pct(train_row['positive_share'])} обучения и {pct(test_row['positive_share'])} теста. "
            f"В обучающей части пропущено {pct(missing_share)} ячеек; строки с пропусками сохранены."
        )
    )
    story.append(p("Таблица 1. Размеры исходных частей и пропуски", "Caption"))
    story.append(table(data_table, [48, 50, 42, 53, 52, 52, 55]))
    story.append(figure("class_balance.png", 360))
    story.append(p("Рисунок 1. Число объектов двух классов в логарифмической шкале.", "Caption"))
    story.append(
        p(
            "Дисбаланс сильный: на 59 000 отрицательных объектов обучения приходится 1 000 положительных. "
            "Поэтому accuracy 98% у модели, которая всегда выбирает отрицательный класс, не говорит о "
            "диагностической полезности."
        )
    )
    story.append(figure("missing_values.png", 355))
    story.append(p("Рисунок 2. Двадцать признаков с наибольшей долей пропусков.", "Caption"))

    story.append(p("Метод", "H1"))
    story.append(
        p(
            "Все конвейеры начинаются с медианного заполнения пропусков и индикаторов их наличия. "
            "Для логистической регрессии, kNN и SVM добавлена стандартизация. Дерево и лес обучались без "
            "масштабирования; отдельная проверка показывает, что стандартизация не меняет их качество."
        )
    )
    story.append(
        p(
            "Сравнивались DummyClassifier, LogisticRegression, KNeighborsClassifier, SVC с RBF-ядром, "
            "DecisionTreeClassifier, RandomForestClassifier и HistGradientBoostingClassifier. Бустинг выбран "
            "из класса современных градиентных методов: он работает с табличными данными, не требует "
            "отдельной внешней библиотеки и устойчиво показывает лучший PR-AUC в этом наборе."
        )
    )
    story.append(
        p(
            "Основная метрика — PR-AUC, средняя точность по положительному классу. Она чувствительна к "
            "редкому APS-отказу, тогда как accuracy в таком дисбалансе почти не наказывает за пропуски. "
            "ROC-AUC, precision, recall, F1 и стоимость приводятся как дополнительные характеристики."
        )
    )
    story.append(
        p(
            "Гиперпараметры подбирались на 3-фолдовой стратифицированной кросс-валидации только по 60 000 "
            "обучающим строкам. Для компактных сеток использовался GridSearchCV, для бустинга — "
            "RandomizedSearchCV на 8 вариантах. Тестовые 16 000 строк не участвовали ни в подборе, ни в "
            "выборе порога."
        )
    )
    story.append(
        p(
            "Рабочий порог выбирался по out-of-fold оценкам: для каждого порога считалась стоимость "
            "10·FP + 500·FN, минимум задавал правило. Только после этого модель и порог проверялись на "
            "тесте. Порог 0,5 сохранён как точка сравнения, а не как обязательное правило."
        )
    )
    story.append(
        p(
            "Все числа, таблицы и рисунки отчёта строятся одной командой <font face='DejaVuSans-Bold'>py -m src.main</font> "
            "из каталога задания. Она заново читает исходные CSV, обучает модели, подбирает параметры, "
            "считает метрики и собирает этот PDF, поэтому ручные правки результатов не нужны."
        )
    )

    story.append(p("Результаты", "H1"))
    story.append(
        p(
            f"Лучшая модель по CV PR-AUC — <b>{final_name}</b>. На тесте при рабочем пороге "
            f"{fmt(final['threshold'])}: accuracy {fmt(final['test_accuracy'])}, balanced accuracy "
            f"{fmt(final['test_balanced_accuracy'])}, precision {fmt(final['test_precision'])}, recall "
            f"{fmt(final['test_recall'])}, F1 {fmt(final['test_f1'])}, ROC-AUC {fmt(final['test_roc_auc'])}, "
            f"PR-AUC {fmt(final['test_pr_auc'])}, стоимость {fmt(final['test_cost'])}."
        )
    )
    story.append(p("Таблица 2. Сравнение моделей на кросс-валидации и тесте", "Caption"))
    story.append(table(model_table, [70, 58, 46, 42, 52, 42, 38, 42, 38, 30], font_size="CellSmall"))
    story.append(
        p(
            f"По accuracy лучшая модель — {best_acc['label']} ({fmt(best_acc['test_accuracy'])}), "
            f"по ROC-AUC — {best_auc['label']} ({fmt(best_auc['test_roc_auc'])}), "
            f"по стоимости — {cheapest['label']} ({fmt(cheapest['test_cost'])}). "
            f"Максимальная accuracy у {best_acc['label']} обманчива: модель помечает все объекты как "
            f"отрицательные и пропускает {int(best_acc['fn'])} отказов APS. Стоимость зависит от порога "
            "и цены ошибок, а не только от accuracy или ранжирования объектов."
        )
    )
    story.append(figure("cv_comparison.png", 430))
    story.append(p("Рисунок 3. Средний PR-AUC на кросс-валидации и разброс по фолдам.", "Caption"))

    story.append(p("Матрицы ошибок", "H2"))
    story.append(p("Таблица 3. Матрицы ошибок всех моделей на тесте при их рабочих порогах", "Caption"))
    story.append(table(confusion_table, [95, 48, 48, 48, 48, 55]))
    story.append(
        p(
            "Dummy при рабочем пороге помечает все объекты как отрицательные: TP и FP равны нулю, а все "
            "375 отказов APS пропущены. Вероятность положительного класса у Dummy постоянна и равна "
            "доле APS в обучении, поэтому порог 0,5 тоже ничего не меняет. У сильных "
            "моделей цена ниже за счёт того, что большая часть отрицательных объектов остаётся ниже порога."
        )
    )

    story.append(p("Дерево, лес и бустинг", "H2"))
    story.append(figure("tree_complexity.png", 470))
    story.append(
        p(
            "Рисунок 4. Ошибка одного дерева на обучении и проверке при разной глубине и разном минимуме "
            "объектов в листе. С ростом глубины обучение почти исчезает, а проверка перестаёт улучшаться.",
            "Caption",
        )
    )
    story.append(
        p(
            "Одно дерево быстро переобучается: при глубине без ограничения ошибка обучения равна "
            f"{fmt(unrestricted_tree['train_error'])}, а ошибка проверки вырастает до "
            f"{fmt(unrestricted_tree['validation_error'])}. Увеличение минимума в листе снижает "
            f"переобучение — лучше всего результат при {int(best_leaf['min_samples_leaf'])} объектах в "
            f"листе ({fmt(best_leaf['validation_error'])}), но слишком крупный лист снова ведёт к "
            "недообучению."
        )
    )
    story.append(figure("forest_estimators.png", 430))
    story.append(
        p(
            "Рисунок 5. Ошибка случайного леса при разном числе деревьев; полоса показывает разброс по "
            "random_state, штриховая линия — одно дерево.",
            "Caption",
        )
    )
    story.append(
        p(
            f"Уже при {int(forest_best['n_estimators'])} деревьях ошибка проверки минимальна "
            f"({fmt(forest_best['mean_error'])}); до 200 деревьев она почти не меняется. Разброс по "
            f"random_state меньше всего при {int(forest_stable['n_estimators'])} деревьях "
            f"({fmt(forest_stable['std_error'])}), затем снова растёт."
        )
    )
    story.append(figure("boosting_iterations.png", 430))
    story.append(
        p(
            f"Рисунок 6. Log loss бустинга на проверке при двух темпах обучения. При "
            f"learning_rate = {boost_fast['learning_rate']:g} минимум достигнут на "
            f"{int(boost_fast['max_iter'])} итерациях, при {boost_slow['learning_rate']:g} — на "
            f"{int(boost_slow['max_iter'])}; после минимума большой темп начинает переобучаться.",
            "Caption",
        )
    )

    story.append(p("Гиперпараметры", "H2"))
    story.append(figure("forest_grid.png", 380))
    story.append(
        p(
            "Рисунок 7. CV PR-AUC случайного леса по глубине и минимуму объектов в листе. Ограничение "
            "глубины и рост минимума в листе снижают PR-AUC.",
            "Caption",
        )
    )
    story.append(figure("forest_hyperparameters.png", 470))
    story.append(
        p(
            "Рисунок 8. Влияние трёх существенных параметров леса: глубины, минимума в листе и числа "
            "деревьев. Первые два задают средний уровень PR-AUC, число деревьев меняет разброс.",
            "Caption",
        )
    )
    story.append(figure("hgb_random_search.png", 470))
    story.append(
        p(
            "Рисунок 9. Результаты случайного поиска бустинга. Звезда отмечает лучшую комбинацию; "
            "качество меняется по learning_rate, max_iter, max_leaf_nodes и min_samples_leaf.",
            "Caption",
        )
    )
    story.append(figure("boosting_hyperparameters.png", 470))
    story.append(
        p(
            "Рисунок 10. Влияние четырёх параметров бустинга на CV PR-AUC. Лучшие средние значения: "
            f"learning_rate = {hgb_best_values['learning_rate']:g}, max_iter = "
            f"{int(hgb_best_values['max_iter'])}, max_leaf_nodes = "
            f"{int(hgb_best_values['max_leaf_nodes'])}, min_samples_leaf = "
            f"{int(hgb_best_values['min_samples_leaf'])}; зависимость немонотонна.",
            "Caption",
        )
    )

    story.append(p("Окончательная модель", "H2"))
    story.append(figure("confusion_matrix.png", 300))
    story.append(p("Рисунок 11. Нормированная матрица ошибок окончательной модели на тесте.", "Caption"))
    story.append(figure("class_metrics.png", 380))
    story.append(p("Рисунок 12. Precision, recall и F1 по классам для окончательной модели.", "Caption"))
    story.append(p("Таблица 4. Влияние рабочего порога на окончательную модель", "Caption"))
    story.append(table(threshold_table, [105, 53, 52, 55, 52, 43, 58]))
    story.append(
        p(
            f"Рабочий порог {fmt(final['threshold'])} даёт стоимость {fmt(final['test_cost'])}. "
            f"Правило «{default_row['rule']}» даёт accuracy {fmt(default_row['accuracy'])} и стоимость "
            f"{fmt(default_row['cost'])}. Порог, максимизирующий F1 на OOF, даёт стоимость "
            f"{fmt(f1_row['cost'])}. Это тот же вывод в числах: accuracy и F1 не заменяют цену ошибки."
        )
    )
    story.append(figure("threshold_metrics.png", 430))
    story.append(
        p(
            "Рисунок 13. Precision, recall и F1 как функции порога. Рабочий порог выбран по минимуму "
            "стоимости на out-of-fold оценках, а не по порогу 0,5.",
            "Caption",
        )
    )
    story.append(figure("cost_vs_threshold.png", 470))
    story.append(
        p(
            "Рисунок 14. Стоимость 10·FP + 500·FN как функция порога. Слева выбор по OOF, справа "
            "проверка на тесте; вертикальные линии отмечают рабочий порог и порог 0,5.",
            "Caption",
        )
    )
    story.append(figure("roc_curves.png", 360))
    story.append(p("Рисунок 15. ROC-кривые основных моделей на тесте.", "Caption"))
    story.append(figure("pr_curves.png", 360))
    story.append(p("Рисунок 16. Precision–recall кривые на тесте; штриховая линия — доля APS.", "Caption"))
    story.append(p("Таблица 5. Выбранные гиперпараметры", "Caption"))
    story.append(table(params_table, [95, 390], font_size="CellSmall"))

    story.append(p("Ошибки и инженерный смысл", "H2"))
    story.append(
        p(
            f"У окончательной модели {int(final['fn'])} пропусков APS и {int(final['fp'])} ложных тревог. "
            f"Пропуска дают {fmt(500 * int(final['fn']))} единиц стоимости, ложные тревоги — "
            f"{fmt(10 * int(final['fp']))}. Поэтому даже небольшое снижение числа FN важнее для "
            "стоимости, чем сокращение FP."
        )
    )
    story.append(
        p(
            "Признаки анонимизированы, поэтому таблица ниже показывает только направление сдвига анонимных "
            "счётчиков между ошибочными и правильными объектами. Она помогает увидеть, какие режимы "
            "смешиваются, но не называет физический датчик."
        )
    )
    story.append(p("Таблица 6. Признаки, сильнее всего различающие ошибки и правильные решения", "Caption"))
    story.append(table(error_table, [35, 52, 70, 75, 50, 45, 52], font_size="CellSmall"))
    story.append(figure("score_distribution.png", 430))
    story.append(
        p(
            "Рисунок 17. Распределение оценок на тесте. Пересечение красного и серого распределений "
            "задаёт неизбежный обмен между ложными тревогами и пропусками.",
            "Caption",
        )
    )
    story.append(figure("permutation_importance.png", 430))
    story.append(
        p(
            "Рисунок 18. Перестановочная важность признаков окончательной модели на тестовой подвыборке. "
            "Широкие интервалы означают, что вклад признака нестабилен.",
            "Caption",
        )
    )
    story.append(
        p(
            "Наиболее важные анонимные признаки связаны с работой пневмосистемы косвенно: по ним видно, "
            "что модель опирается на несколько счётчиков, а не на один датчик. Это согласуется с "
            "постановкой Scania, где физический смысл признаков скрыт."
        )
    )

    story.append(p("Таблица 7. Проверка стандартизации для деревьев", "Caption"))
    story.append(table(scaling_table, [120, 150, 100, 70]))
    story.append(
        p(
            "Для дерева и леса стандартизация не даёт выигрыша: разница в CV PR-AUC лежит в пределах "
            "разброса по фолдам. Масштабирование нужно для линейной модели, kNN и SVM."
        )
    )

    story.append(p("Выводы", "H1"))
    conclusions = [
        f"Лучшая по CV PR-AUC модель — {final_name}; на тесте PR-AUC {fmt(final['test_pr_auc'])}, "
        f"ROC-AUC {fmt(final['test_roc_auc'])}, стоимость {fmt(final['test_cost'])}.",
        f"Рабочий порог {fmt(final['threshold'])} снижает стоимость до {fmt(final['test_cost'])}; "
        f"порог 0,5 даёт {fmt(final['test_cost_default'])}.",
        f"Максимальная accuracy у {best_acc['label']} ({fmt(best_acc['test_accuracy'])}), но она "
        f"пропускает все {int(best_acc['fn'])} отказов APS. Максимальный ROC-AUC у «{best_auc['label']}» "
        f"({fmt(best_auc['test_roc_auc'])}), минимальная стоимость у «{cheapest['label']}» "
        f"({fmt(cheapest['test_cost'])}). Эти критерии не совпадают автоматически.",
        "Пропуск APS стоит 500, ложная тревога 10. При таком соотношении модель должна работать с низким "
        "порогом и допускать больше ложных тревог.",
        "Ансамбли устойчивее одного дерева; случайный лес и бустинг дают лучший PR-AUC, чем линейные "
        "модели, kNN и SVM.",
    ]
    for item in conclusions:
        story.append(p(f"• {item}", "BulletRU"))

    story.append(p("Ограничения", "H1"))
    for item in [
        "Физический смысл признаков скрыт производителем, поэтому интерпретация остаётся статистической.",
        "Стоимости 10 и 500 взяты из условий задачи и не проверялись на реальном парке.",
        "Порог выбран по out-of-fold оценкам на той же обучающей выборке; отдельная калибровка не проводилась.",
        "Использовано одно исходное разделение без группировки по машинам или времени.",
        "Проверка на других парках и режимах эксплуатации — следующий шаг.",
    ]:
        story.append(p(f"• {item}", "BulletRU"))

    story.append(p("Литература", "H1"))
    references = [
        "IDA2016Challenge [Dataset]. UCI Machine Learning Repository, 2016. DOI: 10.24432/C5V60Q.",
        "Scania CV AB. APS Failure at Scania Trucks. Industrial Challenge, IDA 2016.",
        "Pedregosa F. et al. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2011, pp. 2825–2830.",
        "Breiman L. Random Forests. Machine Learning, 45, 2001, pp. 5–32. DOI: 10.1023/A:1010933404324.",
        "Friedman J. H. Greedy Function Approximation: A Gradient Boosting Machine. Annals of Statistics, 29(5), 2001, pp. 1189–1232.",
        "Saito T., Rehmsmeier M. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. PLoS ONE, 10(3), 2015, e0118432.",
        "ГОСТ 7.32-2017. Система стандартов по информации, библиотечному и издательскому делу. Отчёт о научно-исследовательской работе. Структура и правила оформления.",
    ]
    for number, reference in enumerate(references, start=1):
        story.append(p(f"{number}. {html.escape(reference)}", "Small"))

    story.append(p("Приложение А. Пространства поиска", "H1"))
    story.append(table(search_space, [100, 120, 270], font_size="CellSmall"))
    story.append(
        p(
            "Основная метрика выбора — PR-AUC. Для каждой модели в таблице 5 указана лучшая комбинация, "
            "найденная на обучающей части.",
            "Small",
        )
    )

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Отказ пневмосистемы Scania: задание 2",
        author="ST117205",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return PDF_PATH


if __name__ == "__main__":
    print(build_report())
