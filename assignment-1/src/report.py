"""Сборка короткого PDF-отчёта по сохранённым результатам."""

from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib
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
    KeepTogether,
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

font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVuSans", str(font_dir / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(font_dir / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuSans-Italic", str(font_dir / "DejaVuSerif-Italic.ttf")))

styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        "TitleRU",
        parent=styles["Title"],
        fontName="DejaVuSans-Bold",
        fontSize=16,
        leading=20,
        alignment=TA_CENTER,
        spaceAfter=10,
    )
)
styles.add(
    ParagraphStyle(
        "SubRU",
        parent=styles["Normal"],
        fontName="DejaVuSans",
        fontSize=9,
        leading=12,
        alignment=TA_CENTER,
        spaceAfter=10,
        textColor=colors.HexColor("#333333"),
    )
)
styles.add(
    ParagraphStyle(
        "H",
        parent=styles["Heading2"],
        fontName="DejaVuSans-Bold",
        fontSize=11,
        leading=14,
        spaceBefore=8,
        spaceAfter=4,
    )
)
styles.add(
    ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="DejaVuSans",
        fontSize=8.8,
        leading=11.8,
        alignment=TA_JUSTIFY,
        spaceAfter=4,
    )
)
styles.add(
    ParagraphStyle(
        "Small",
        parent=styles["Normal"],
        fontName="DejaVuSans",
        fontSize=7.6,
        leading=9.8,
        spaceAfter=3,
    )
)
styles.add(ParagraphStyle("Cell", fontName="DejaVuSans", fontSize=6.8, leading=8.5))
styles.add(
    ParagraphStyle(
        "CellHead",
        fontName="DejaVuSans-Bold",
        fontSize=6.8,
        leading=8.5,
        textColor=colors.white,
    )
)

NOTES = {
    "ridge_poly2": "Лучший перенос, выбрана итоговой",
    "poly2_physical": "Перенос близок к Ridge",
    "poly3_physical": "Лучший CV, но худший перенос на U=71,3",
    "lasso_poly2": "L1 не дал выигрыша",
    "elasticnet_poly2": "Хуже Ridge и Lasso",
    "ols_raw": "База на исходных признаках",
    "ols_physical": "Логарифмы без взаимодействий",
    "ols_strouhal": "Параметризация через f·c/U",
    "ols_physical_u2": "Добавленный U² не помог",
    "baseline": "Только среднее",
}


def p(text: str, style: str = "Body") -> Paragraph:
    return Paragraph(text, styles[style])


def fmt(value, digits: int = 3) -> str:
    if pd.isna(value):
        return "—"
    if abs(value) >= 100 or digits == 0:
        return f"{value:.{digits}f}".replace(".", ",")
    return f"{value:.{digits}f}".replace(".", ",")


def table(data: pd.DataFrame, widths: list[float], digits: int = 3) -> Table:
    head = [p(html.escape(str(c)), "CellHead") for c in data.columns]
    body = []
    for row in data.itertuples(index=False):
        cells = []
        for value in row:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                text = fmt(value, digits)
            else:
                text = str(value)
            cells.append(p(html.escape(text), "Cell"))
        body.append(cells)
    tbl = Table([head] + body, colWidths=widths, repeatRows=1, hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F5597")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B7B7B7")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5FA")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return tbl


def figure(name: str, width: float) -> Image:
    image = Image(str(OUT / name))
    image.drawHeight = image.imageHeight * width / image.imageWidth
    image.drawWidth = width
    return image


def bullets(items: list[str], style: str = "Small") -> ListFlowable:
    return ListFlowable(
        [ListItem(p(text, style), leftIndent=8) for text in items],
        bulletType="bullet",
        leftIndent=10,
        bulletFontName="DejaVuSans",
        bulletFontSize=7,
    )


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("DejaVuSans", 7)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(18 * mm, 9 * mm, "Аэроакустика профиля NACA 0012, вариант 1")
    canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"стр. {doc.page}")
    canvas.restoreState()


def build_report() -> Path:
    comparison = pd.read_csv(OUT / "model_comparison.csv")
    selection = pd.read_csv(OUT / "model_selection.csv")
    final_metrics = pd.read_csv(OUT / "final_metrics.csv")
    degree = pd.read_csv(OUT / "cv_degree.csv")
    boot = pd.read_csv(OUT / "bootstrap_coefficients.csv")
    scale = pd.read_csv(OUT / "target_scale_cv.csv")
    residual_summary = pd.read_csv(OUT / "residual_summary.csv")
    transfer_summary = pd.read_csv(OUT / "transfer_residual_summary.csv")
    worst_point = pd.read_csv(OUT / "worst_transfer_point.csv").iloc[0]
    data_desc = pd.read_csv(OUT / "data_description.csv")
    split = pd.read_csv(OUT / "split_summary.csv")
    context = json.loads((OUT / "analysis_context.json").read_text(encoding="utf-8"))

    final_name = str(selection.loc[0, "model"])
    final_row = comparison[comparison["model"] == final_name].iloc[0]
    cv_best = str(comparison.sort_values("cv_rmse").iloc[0]["model"])

    comp_view = selection[
        ["model", "cv_rmse", "rmse_U55.5", "rmse_U71.3", "worst_rmse", "mean_rmse"]
    ].copy()
    comp_view["примечание"] = comp_view["model"].map(NOTES)
    comp_view.columns = [
        "Модель",
        "CV RMSE",
        "RMSE, U=55,5",
        "RMSE, U=71,3",
        "Худший RMSE",
        "Средний RMSE",
        "Комментарий",
    ]

    final_view = final_metrics.rename(
        columns={"subset": "Выборка", "mae": "MAE, дБ", "rmse": "RMSE, дБ", "mape": "MAPE, %", "r2": "R²"}
    )

    degree_view = degree[["degree", "train_rmse", "cv_rmse", "gap"]].copy()
    degree_view.columns = ["Степень", "RMSE train, дБ", "RMSE CV, дБ", "Разрыв CV-train, дБ"]

    boot_view = pd.DataFrame(
        {
            "Признак": boot["feature"],
            "Медиана": boot["raw_median"],
            "5–95 %": [
                f"[{fmt(a,2)}, {fmt(b,2)}]" for a, b in zip(boot["raw_q05"], boot["raw_q95"])
            ],
            "P(коэф.>0)": boot["positive_fraction"],
        }
    )

    data_view = pd.DataFrame(
        {
            "Переменная": data_desc["variable"],
            "Единица": data_desc["unit"],
            "Диапазон": [
                f"{fmt(lo, 5).rstrip('0').rstrip(',')} – {fmt(hi, 5).rstrip('0').rstrip(',')}"
                for lo, hi in zip(data_desc["min"], data_desc["max"])
            ],
        }
    )

    scale_view = pd.DataFrame(
        {
            "Масштаб цели": ["SPL, дБ", "SPL/20 (логарифм давления)"],
            "CV MAE, дБ": [scale.loc[0, "mae"], scale.loc[1, "mae"]],
            "CV RMSE, дБ": [scale.loc[0, "rmse"], scale.loc[1, "rmse"]],
            "CV MAPE, %": [scale.loc[0, "mape"], scale.loc[1, "mape"]],
            "CV R²": [scale.loc[0, "r2"], scale.loc[1, "r2"]],
        }
    )

    worst_transfer = transfer_summary.iloc[transfer_summary["mean_residual"].abs().idxmax()]
    worst_test = residual_summary.iloc[residual_summary["mean_residual"].abs().idxmax()]

    story = []
    story.append(p("Аэроакустика профиля NACA 0012: эмпирическая модель шума", "TitleRU"))
    story.append(
        p(
            f"Вариант 1. Обучающая часть: {int(split.loc[0, 'n'])} наблюдений, "
            f"финальный тест: {int(split.loc[1, 'n'])} наблюдений. Итоговая модель: {final_name}.",
            "SubRU",
        )
    )

    story.append(p("1. Данные и постановка", "H"))
    story.append(
        p(
            "Использован набор NASA Airfoil Self-Noise из репозитория UCI (донор NASA, Brooks, Pope, Marcolini; "
            "ссылка на набор: https://doi.org/10.24432/C5VW2C). Данные получены в безэховой аэродинамической трубе "
            "NASA для профилей NACA 0012 разного размера при разных скоростях и углах атаки. "
            "Целевая величина SPL — масштабированный уровень звукового давления, дБ. "
            "Модель линейна по коэффициентам; нелинейность задаётся преобразованиями признаков.",
            "Body",
        )
    )
    story.append(table(data_view, [120, 70, 280], 3))
    story.append(
        p(
            "Перед обучением приняты две проверяемые гипотезы. Первая: при прочих равных уровень шума растёт с "
            "логарифмом скорости набегающего потока. Вторая: зависимость от частоты нелинейна, поэтому полезны "
            "логарифм частоты и безразмерная частота f·c/U, а не только сама частота.",
            "Body",
        )
    )

    story.append(p("2. Схема проверки", "H"))
    story.append(
        p(
            "Сначала 20 % наблюдений отложены как финальный тест со стратификацией по скорости. "
            "Внутри оставшихся 80 % выполнены сравнение моделей, подбор степени полинома и силы регуляризации, "
            "а также проверка переноса. Для переноса из обучающей части полностью исключались скорости "
            "U=55,5 м/с и U=71,3 м/с. После выбора модели её параметры зафиксированы, модель обучена на всех 80 % "
            "и один раз проверена на финальном тесте. "
            "Поскольку SPL задана в децибелах, обучение велось в масштабе SPL/20; метрики и графики показаны в дБ.",
            "Body",
        )
    )

    story.append(p("3. Сравнение моделей и выбор", "H"))
    story.append(table(comp_view, [78, 42, 50, 50, 48, 48, 154], 3))
    story.append(
        p(
            f"Критерий выбора: наименьший худший RMSE на отложенных скоростях внутри обучающей части. "
            f"По обычной CV лучший результат у {cv_best} (RMSE {fmt(comparison.loc[comparison['model']==cv_best, 'cv_rmse'].iloc[0],3)} дБ), "
            f"но на скорости U=71,3 м/с его ошибка возрастает до {fmt(selection.loc[selection['model']=='poly3_physical', 'rmse_U71.3'].iloc[0],3)} дБ. "
            f"Поэтому итоговой выбрана {final_name}: худший RMSE по переносу {fmt(selection.loc[0,'worst_rmse'],3)} дБ. "
            f"Lasso и Elastic Net не улучшили перенос относительно Ridge.",
            "Small",
        )
    )

    story.append(p("4. Итоговая оценка", "H"))
    story.append(table(final_view, [95, 75, 75, 75, 75], 3))
    story.append(
        p(
            f"Итоговая модель: полином второй степени по признакам log10(f), log10(U), log10(δ*), α, log10(c) "
            f"с гребневой регуляризацией (alpha={fmt(0.01,2)}). Степень 3 даёт меньшую ошибку на CV, "
            f"но ухудшает перенос на незнакомую скорость; это признак лишней сложности для данной проверки.",
            "Body",
        )
    )

    story.append(PageBreak())
    story.append(p("5. Сложность, регуляризация и масштаб цели", "H"))
    story.append(table(degree_view, [70, 120, 110, 130], 3))
    story.append(figure("degree_vs_error.png", 360))
    story.append(p("Рис. 1. Ошибка обучения и CV при росте степени полинома.", "Small"))
    story.append(figure("cv_regularization.png", 390))
    story.append(p("Рис. 2. CV RMSE в зависимости от силы регуляризации.", "Small"))
    story.append(Spacer(1, 4))
    story.append(table(scale_view, [150, 75, 75, 75, 75], 3))
    story.append(
        p(
            "Сравнение масштабов цели показывает почти одинаковую CV-ошибку в дБ и в масштабе SPL/20. "
            "Для итогового расчёта оставлен логарифмический по давлению масштаб, так как он согласован с природой децибел.",
            "Small",
        )
    )

    story.append(p("6. Графики ошибок", "H"))
    story.append(figure("measured_vs_predicted.png", 340))
    story.append(p("Рис. 3. Измеренные и предсказанные значения SPL на финальном тесте.", "Small"))
    story.append(figure("residual_diagnostics.png", 455))
    story.append(
        p(
            "Рис. 4. Остатки на финальном тесте. Положительный остаток означает недооценку уровня шума.",
            "Small",
        )
    )
    story.append(
        p(
            f"На финальном тесте наибольший по модулю средний остаток {fmt(worst_test['mean_residual'],2)} дБ "
            f"наблюдается в интервале признака {worst_test['feature']} "
            f"от {fmt(worst_test['low'],3)} до {fmt(worst_test['high'],3)}.",
            "Small",
        )
    )

    story.append(PageBreak())
    story.append(p("7. Устойчивость коэффициентов", "H"))
    story.append(
        p(
            "Для интерпретации знаков использована линейная модель OLS в физическом базисе "
            "(log10(f), log10(U), log10(δ*), α, log10(c)) с бутстрепом 400 повторов на обучающей части. "
            "Коэффициенты ниже показаны в дБ на единицу соответствующего признака.",
            "Body",
        )
    )
    story.append(table(boot_view, [90, 70, 130, 70], 3))
    story.append(
        p(
            "Знак log10(U) положительный во всех повторных выборках: рост скорости даёт рост SPL. "
            "Знак log10(f) отрицательный. Для log10(δ*) и α знак менее устойчив, что согласуется с их корреляцией. "
            "При параметризации через f·c/U коэффициент при log10(c) меняет знак относительно базовой модели, "
            "поэтому интерпретацию отдельных коэффициентов нужно делать только вместе с выбранным набором признаков.",
            "Small",
        )
    )

    story.append(p("8. Проверка переноса и область систематической ошибки", "H"))
    story.append(
        p(
            f"На отложенной скорости U=71,3 м/с худшая ошибка получена в диапазоне {worst_transfer['feature']} "
            f"от {fmt(worst_transfer['low'],3)} до {fmt(worst_transfer['high'],3)} "
            f"(средний остаток {fmt(worst_transfer['mean_residual'],2)} дБ, {int(worst_transfer['count'])} точек). "
            f"Самая большая отдельная недооценка на этом режиме составляет {fmt(worst_point['residual'],1)} дБ "
            f"при f={fmt(worst_point['frequency_hz'],0)} Гц, α={fmt(worst_point['angle_deg'],1)}°, "
            f"c={fmt(worst_point['chord_m'],4)} м, δ*={fmt(worst_point['delta_star_m'],5)} м. "
            f"Эта область высоких скоростей и больших углов атаки оказалась самой трудной для выбранной линейной по коэффициентам модели.",
            "Body",
        )
    )
    story.append(
        p(
            "Главная наблюдаемая зависимость: рост log10(U) устойчиво связан с ростом уровня шума. "
            "При этом зависимость от частоты лучше описывается через логарифм частоты и взаимодействия, "
            "чем через одну линейную частоту.",
            "Body",
        )
    )

    story.append(p("9. Ограничения", "H"))
    story.append(
        bullets(
            [
                "Набор содержит дискретные значения скорости и одну геометрию профиля NACA 0012; перенос на другие профили здесь не проверялся.",
                "Проверка переноса выполнена по двум скоростным режимам внутри обучающей части; это сильнее обычной случайной CV, но не покрывает все режимы.",
                "Коэффициенты физической линейной модели чувствительны к корреляции признаков, особенно для толщины вытеснения и угла атаки.",
            ]
        )
    )

    story.append(p("Источники", "H"))
    story.append(
        bullets(
            [
                "Brooks T. F., Pope D. S., Marcolini M. A. Airfoil Self-Noise and Prediction. NASA Reference Publication 1218, 1989.",
                "UCI Machine Learning Repository. Airfoil Self-Noise [Dataset]. https://doi.org/10.24432/C5VW2C",
            ],
            "Small",
        )
    )

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="Airfoil Self-Noise, вариант 1",
        author="Machine Learning in Mechanics",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return PDF_PATH


if __name__ == "__main__":
    print(build_report())
