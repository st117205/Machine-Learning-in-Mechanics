from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm as CM
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, KeepTogether, ListFlowable, ListItem
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS
OUT = RESULTS / "report.pdf"


_STYLES = None

def styles():
    global _STYLES
    if _STYLES is not None:
        return _STYLES
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle(name='BodyJ', parent=ss['Normal'], fontName='DejaVuSans', fontSize=9, leading=12, alignment=TA_JUSTIFY, spaceAfter=6))
    ss.add(ParagraphStyle(name='BodyJSmall', parent=ss['Normal'], fontName='DejaVuSans', fontSize=8.5, leading=11, alignment=TA_JUSTIFY, spaceAfter=4))
    ss.add(ParagraphStyle(name='TitleRu', parent=ss['Title'], fontName='DejaVuSans', fontSize=14, leading=18, alignment=TA_CENTER, spaceAfter=12))
    ss.add(ParagraphStyle(name='Sub', parent=ss['Normal'], fontName='DejaVuSans', fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=12, textColor=colors.HexColor('#333333')))
    ss.add(ParagraphStyle(name='H1c', parent=ss['Normal'], fontName='DejaVuSans-Bold', fontSize=11, leading=14, spaceBefore=6, spaceAfter=4))
    ss.add(ParagraphStyle(name='H2c', parent=ss['Normal'], fontName='DejaVuSans-Bold', fontSize=9.5, leading=12, spaceBefore=4, spaceAfter=3))
    ss.add(ParagraphStyle(name='Cap', parent=ss['Normal'], fontName='DejaVuSans', fontSize=8.5, leading=10, alignment=TA_CENTER, spaceAfter=6, textColor=colors.HexColor('#333333')))
    ss.add(ParagraphStyle(name='Small', parent=ss['Normal'], fontName='DejaVuSans', fontSize=8, leading=10, spaceAfter=3))
    _STYLES = ss
    return ss


def P(txt, style):
    return Paragraph(txt, style)


def tbl(data, col_widths=None, fontsize=7.5, header=True):
    st = [
        ('FONTNAME', (0,0), (-1,-1), 'DejaVuSans'),
        ('FONTSIZE', (0,0), (-1,-1), fontsize),
        ('INNERGRID', (0,0), (-1,-1), 0.25, colors.grey),
        ('BOX', (0,0), (-1,-1), 0.5, colors.grey),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('ROWBACKGROUNDS', (0,1 if header else 0), (-1,-1), [colors.white, colors.HexColor('#f6f6f6')]),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]
    if header:
        st += [('BACKGROUND', (0,0), (-1,0), colors.HexColor('#eef2f7')), ('FONTNAME',(0,0),(-1,0),'DejaVuSans-Bold')]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    t.setStyle(TableStyle(st))
    return t


def fig(path, width=16*CM, caption=""):
    story = []
    if Path(path).exists():
        story.append(Image(str(path), width=width, height=width*0.62, kind='proportional'))
        if caption:
            story.append(P(caption, styles()['Cap']))
    return story


import numpy as np


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if abs(x) >= 100:
        return f"{x:.1f}"
    if abs(x) >= 10:
        return f"{x:.2f}"
    return f"{x:.{nd}f}".replace('.', ',')


def build():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import matplotlib
    font_dir = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
    for name, fname in [('DejaVuSans','DejaVuSans.ttf'), ('DejaVuSans-Bold','DejaVuSans-Bold.ttf'), ('DejaVuSans-Oblique','DejaVuSans-Oblique.ttf')]:
        registered = False
        try:
            pdfmetrics.registerFont(TTFont(name, str(font_dir / fname)))
            registered = True
        except Exception:
            pass
        if not registered:
            for fp in [f"C:/Windows/Fonts/{fname}", f"/usr/share/fonts/truetype/dejavu/{fname}"]:
                if Path(fp).exists():
                    pdfmetrics.registerFont(TTFont(name, fp))
                    registered = True
                    break

    ss = styles()
    story = []

    summary = json.loads((RESULTS / 'summary.json').read_text(encoding='utf-8'))
    cmp = pd.read_csv(RESULTS / 'model_comparison.csv')
    ds = pd.read_csv(RESULTS / 'dataset_summary.csv').iloc[0]
    split = pd.read_csv(RESULTS / 'split_summary.csv')
    iso = pd.read_csv(RESULTS / 'isolation_forest.csv').iloc[0]
    time_df = pd.read_csv(RESULTS / 'time_split_comparison.csv')
    fa = pd.read_csv(RESULTS / 'factor_analysis.csv')

    best = cmp[cmp['model'] == summary['best_model']].iloc[0]

    # Title page
    story.append(Spacer(1, 2.2*CM))
    story.append(P("МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ", ss['Small']))
    story.append(Spacer(1, 0.3*CM))
    story.append(P("Отчёт по заданию 3", ss['TitleRu']))
    story.append(P("Латентные факторы и редкий брак в данных SECOM", ss['Sub']))
    story.append(Spacer(1, 0.3*CM))
    story.append(P("Дисциплина: «Машинное обучение в механике»", ss['BodyJ']))
    story.append(P("Вариант: SECOM (полупроводниковое производство)", ss['BodyJ']))
    story.append(P("Исполнитель: студент группы (заполнить)", ss['BodyJ']))
    story.append(Spacer(1, 8*CM))
    story.append(P("2026 г.", ss['Sub']))

    story.append(Spacer(1, 0.5*CM))
    story.append(P("Аннотация", ss['H1c']))
    story.append(P(
        f"Рассмотрены данные SECOM: {int(ds['n_total'])} изделий, {int(ds['n_features_raw'])} измерительных сигналов, "
        f"брак {int(ds['n_fail'])} случаев ({ds['fail_share']*100:.2f}%). "
        f"После удаления {int(ds['n_features_raw'] - ds['n_features_after_const'])} константных/неинформативных столбцов по обучающей части "
        f"осталось {int(ds['n_features_after_const'])} признаков. "
        f"Построены PCA (со стандартизацией, без стандартизации) и TruncatedSVD; факторный анализ выполнен на "
        f"{summary['fa_features']} столбцах с наименьшей долей пропусков. "
        f"Лучший классификатор по CV PR-AUC — {summary['best_label']} (PR-AUC CV {best['cv_pr_auc_mean']:.3f}, "
        f"на тесте PR-AUC {best['test_pr_auc']:.3f}, F1 {best['test_f1']:.3f} при пороге {best['threshold']:.3f}). "
        f"IsolationForest дал PR-AUC {iso['pr_auc']:.3f} как вспомогательная проверка аномальности.", ss['BodyJ']))

    story.append(P("1 Постановка задачи и данные", ss['H1c']))
    story.append(P(
        "Нужно проверить, образуют ли сотни измерений небольшое число устойчивых латентных факторов и "
        "связаны ли они с редкими случаями брака. Физический смысл каналов в наборе скрыт, поэтому "
        "компоненты интерпретируются только как статистические направления изменчивости, без приписывания "
        "конкретных механизмов.", ss['BodyJ']))
    story.append(P(
        "Целевая переменная — результат контроля (pass/fail), дата/время теста использованы только для "
        "проверки разбиения по времени и не входят в признаки. Пропуски и константные столбцы обрабатывались "
        "только по обучающей части.", ss['BodyJ']))

    # data table
    drows = [["Часть", "Строк", "Годные", "Брак", "Доля брака"]]
    for _, r in split[split['split']=='random'].iterrows():
        drows.append([{"train":"Обучение","test":"Тест"}[r['part']], str(int(r['rows'])), str(int(r['pass'])), str(int(r['fail'])), f"{r['fail_share']*100:.2f}%"])
    story.append(tbl(drows, col_widths=[3*CM,2*CM,2*CM,2*CM,2.5*CM]))
    story.append(P("Таблица 1 — Случайное стратифицированное разбиение.", ss['Cap']))

    story += fig(RESULTS/'class_balance.png', width=11*CM, caption='Рисунок 1 — Распределение классов (число и доля). Брак составляет малую часть выборки, поэтому accuracy не используется как основная метрика.')
    story += fig(RESULTS/'missingness.png', width=14*CM, caption='Рисунок 2 — Доля пропусков в 25 наиболее неполных каналах (по обучающей части). Пропуски требуют заполнения внутри конвейера, без использования теста.')
    story += fig(RESULTS/'secom_raw_signal.png', width=15*CM, caption='Рисунок 3 — Пример сырого сигнала SECOM в хронологическом порядке (пропуски видны разрывами). Красные точки — бракованные наблюдения; отдельного устойчивого порога не видно.')

    story.append(P("2 Подготовка и латентные представления", ss['H1c']))
    story.append(P(
        f"Удалены {int(ds['n_features_raw'] - ds['n_features_after_const'])} столбца с нулевой информативностью на обучении. "
        "Для PCA и классификации использованы все оставшиеся признаки; пропуски заполнялись медианой по обучению. "
        f"Для факторного анализа выбраны {summary['fa_features']} столбцов с наименьшей долей пропусков (ограничение 40–60). "
        "Стандартизация применялась внутри конвейера там, где она нужна (линейные модели, kNN, SVM). Для деревьев и ансамблей деревьев масштабирование не требуется.", ss['BodyJ']))
    story.append(P(
        "Сравнивались PCA со стандартизацией, PCA без стандартизации и TruncatedSVD. "
        "Без стандартизации вклад компонент определяется масштабом отдельных каналов, поэтому объяснённая дисперсия "
        "и направления отличаются от стандартизованного варианта. Это различие относится к изменчивости сигналов, "
        "а не к причинности брака.", ss['BodyJ']))

    story += fig(RESULTS/'explained_variance.png', width=14*CM, caption='Рисунок 4 — Накопленная доля объяснённой дисперсии. Стандартизованный PCA даёт более равномерное распределение вклада по компонентам.')
    story += fig(RESULTS/'reconstruction_error.png', width=14*CM, caption='Рисунок 5 — Ошибка восстановления (MSE) для годных и бракованных изделий. Более высокая ошибка у брака означает, что часть бракованных наблюдений хуже укладывается в общую модель изменчивости.')
    story += fig(RESULTS/'pca_scatter.png', width=12*CM, caption='Рисунок 6 — Проекция тестовых изделий на первые две главные компоненты. Брак частично попадает в периферию облака, но заметно перекрывается с годными изделиями.')
    story += fig(RESULTS/'reconstruction_distribution.png', width=14*CM, caption='Рисунок 7 — Распределение ошибки восстановления по двум исходам. Распределения пересекаются; ошибка восстановления полезна как признак аномальности, но не разделяет классы идеально.')

    story.append(P("Факторный анализ", ss['H2c']))
    fa_rows = [["Компонент", "Число признаков", "MSE тест", "MSE годные", "MSE брак"]]
    for _, r in fa.iterrows():
        fa_rows.append([str(int(r['n_components'])), str(int(r['n_features'])), fmt(r['recon_test']), fmt(r['recon_pass']), fmt(r['recon_fail'])])
    story.append(tbl(fa_rows, col_widths=[2.2*CM,2.8*CM,2.4*CM,2.4*CM,2.4*CM]))
    story.append(P("Таблица 2 — Факторный анализ на подмножестве каналов с наименьшей долей пропусков. Ошибка восстановления брака выше, но вывод ограничен анонимностью каналов.", ss['Cap']))

    story.append(P("3 Модели и подбор параметров", ss['H1c']))
    story.append(P(
        "В качестве базовой модели использован DummyClassifier. Сравнивались логистическая регрессия, kNN, SVM с RBF-ядром, "
        "решающее дерево, случайный лес и HistGradientBoostingClassifier. "
        "HistGradientBoosting выбран как современный градиентный бустинг из sklearn: он работает с табличными данными, "
        "поддерживает ограничение сложности деревьев и не требует внешних зависимостей. "
        "Для линейной модели, kNN и SVM масштабирование выполнялось внутри Pipeline; для деревьев и леса отдельная проверка "
        "не нужна, так как разбиения основаны на порогах по признакам.", ss['BodyJ']))
    story.append(P(
        f"Все модели обучались на латентном представлении PCA ({summary['n_pca_components']} компонент) после удаления константных "
        "столбцов и медианного заполнения. Подбор гиперпараметров выполнялся только на обучении: GridSearchCV для компактных моделей "
        "и RandomizedSearchCV (12 итераций) для градиентного бустинга. Основная метрика — PR-AUC.", ss['BodyJ']))

    # comparison table
    cmp_rows = [["Модель", "CV PR-AUC", "Test PR-AUC", "ROC-AUC", "F1", "Recall", "Precision", "Bal. acc."]]
    for _, r in cmp.sort_values('cv_pr_auc_mean', ascending=False).iterrows():
        cmp_rows.append([r['label'], f"{r['cv_pr_auc_mean']:.3f}±{r['cv_pr_auc_std']:.3f}", fmt(r['test_pr_auc']), fmt(r['test_roc_auc']), fmt(r['test_f1']), fmt(r['test_recall']), fmt(r['test_precision']), fmt(r['test_balanced_accuracy'])])
    story.append(tbl(cmp_rows, col_widths=[3.1*CM,1.8*CM,1.4*CM,1.2*CM,1.0*CM,1.1*CM,1.2*CM,1.2*CM], fontsize=6.8))
    story.append(P("Таблица 3 — Сводка моделей. Порог выбирался по out-of-fold оценкам на обучении (максимум F1).", ss['Cap']))

    story += fig(RESULTS/'cv_comparison.png', width=14*CM, caption='Рисунок 8 — Сравнение моделей по PR-AUC в кросс-валидации (среднее и разброс).')
    story += fig(RESULTS/'search_tree_heatmap.png', width=11*CM, caption='Рисунок 9 — Поиск по дереву решений: средний PR-AUC в зависимости от max_depth и min_samples_leaf.')
    story += fig(RESULTS/'search_hgb_heatmap.png', width=11*CM, caption='Рисунок 10 — Поиск по градиентному бустингу: влияние learning_rate и числа итераций.')

    story.append(P("4 Проверка поведения деревьев и ансамблей", ss['H1c']))
    story += fig(RESULTS/'tree_complexity.png', width=15*CM, caption='Рисунок 11 — Одно дерево: рост max_depth увеличивает качество на обучении сильнее, чем на CV; ограничение min_samples_leaf уменьшает переобучение.')
    story += fig(RESULTS/'forest_estimators.png', width=13*CM, caption='Рисунок 12 — Случайный лес: при увеличении числа деревьев разброс по random_state уменьшается; качество стабилизируется выше уровня одного дерева.')
    story += fig(RESULTS/'boosting_iterations.png', width=13*CM, caption='Рисунок 13 — Градиентный бустинг: при большем learning_rate рост на обучении быстрее, но риск переобучения выше; меньший шаг требует больше итераций.')

    story.append(P("5 Качество на тесте и разбор ошибок", ss['H1c']))
    story += fig(RESULTS/'roc_curves.png', width=12.5*CM, caption='Рисунок 14 — ROC-кривые на тесте. ROC полезна как общий показатель ранжирования, но при доле брака 6,6% её нужно читать вместе с PR-кривой.')
    story += fig(RESULTS/'pr_curves.png', width=12.5*CM, caption='Рисунок 15 — Precision-Recall кривые. Базовый уровень равен доле брака; модели дают выигрыш, но precision быстро падает при росте recall.')

    story.append(P(
        f"Итоговая модель — {summary['best_label']}. Порог {best['threshold']:.3f} выбран по out-of-fold оценкам на обучении "
        f"по максимуму F1 (значение 0,5 не использовалось как правило по умолчанию). "
        f"На тесте: accuracy {best['test_accuracy']:.3f}, balanced accuracy {best['test_balanced_accuracy']:.3f}, "
        f"precision {best['test_precision']:.3f}, recall {best['test_recall']:.3f}, F1 {best['test_f1']:.3f}, "
        f"ROC-AUC {best['test_roc_auc']:.3f}, PR-AUC {best['test_pr_auc']:.3f}.", ss['BodyJ']))

    cm = pd.read_csv(RESULTS/'confusion_matrix.csv', index_col=0)
    cm_rows = [["", "Предсказан годный", "Предсказан брак"]]
    cm_rows.append(["Факт годный", str(int(cm.loc['pass','pred_pass'])), str(int(cm.loc['pass','pred_fail']))])
    cm_rows.append(["Факт брак", str(int(cm.loc['fail','pred_pass'])), str(int(cm.loc['fail','pred_fail']))])
    story.append(tbl(cm_rows, col_widths=[3.5*CM,3.5*CM,3.5*CM]))
    story.append(P("Таблица 4 — Матрица ошибок итоговой модели на тесте.", ss['Cap']))

    story += fig(RESULTS/'confusion_matrix.png', width=10*CM, caption='Рисунок 16 — Нормированная матрица ошибок итоговой модели.')
    story += fig(RESULTS/'threshold_curve.png', width=14*CM, caption='Рисунок 17 — Precision, recall и F1 в зависимости от порога. Выбранный порог компромиссный: более высокий порог снижает recall по браку.')

    story.append(P("Интерпретация", ss['H2c']))
    story.append(P(
        "Для итоговой модели рассчитана permutation importance на тесте (снижение PR-AUC при перестановке признака). "
        "Так как каналы анонимны, важность указывает на статистически полезные сигналы, но не на физическую причину брака. "
        "Импьюрити-важность дерева не использовалась как единственное доказательство.", ss['BodyJ']))
    story += fig(RESULTS/'permutation_importance.png', width=14*CM, caption='Рисунок 18 — Permutation importance итоговой модели (top-20 исходных признаков).')

    story.append(P("6 Вспомогательная проверка аномалий и разбиение по времени", ss['H1c']))
    story.append(P(
        f"IsolationForest обучен только на обучающих данных (без метки брака) и использован как дополнительная проверка. "
        f"На тесте ROC-AUC {iso['roc_auc']:.3f}, PR-AUC {iso['pr_auc']:.3f}, precision {iso['precision']:.3f}, "
        f"recall {iso['recall']:.3f}, F1 {iso['f1']:.3f}. "
        "Метод выделяет редкие наблюдения, но аномальность не эквивалентна браку.", ss['BodyJ']))

    t_rows = [["Модель", "PR-AUC случайное", "PR-AUC по времени", "F1 случайное", "F1 по времени"]]
    for _, r in time_df.iterrows():
        t_rows.append([r['label'], fmt(r['random_split_pr_auc']), fmt(r['time_split_pr_auc']), fmt(r['random_split_f1']), fmt(r['time_split_f1'])])
    story.append(tbl(t_rows, col_widths=[3.6*CM,2.6*CM,2.6*CM,2.2*CM,2.2*CM]))
    story.append(P("Таблица 5 — Сравнение случайного и временного разбиения.", ss['Cap']))
    story += fig(RESULTS/'time_split_comparison.png', width=14*CM, caption='Рисунок 19 — Случайное и временное разбиение. Временной тест жёстче: распределение признаков и доля брака со временем могут меняться.')

    story.append(P("7 Выводы", ss['H1c']))
    best_row = cmp[cmp['model']==summary['best_model']].iloc[0]
    story.append(P(
        f"1. PCA показывает, что измерения можно сжать до небольшого числа компонент: первые {summary['n_pca_components']} компонент "
        f"объясняют заметную долю дисперсии, но ошибки восстановления для брака и годных изделий заметно пересекаются. "
        f"2. Среди проверенных классификаторов лучший по CV PR-AUC — {summary['best_label']}; на тесте PR-AUC {best_row['test_pr_auc']:.3f}, "
        f"ROC-AUC {best_row['test_roc_auc']:.3f}, F1 {best_row['test_f1']:.3f}, recall {best_row['test_recall']:.3f}. "
        f"3. Деревья переобучаются при большой глубине; лес уменьшает разброс, бустинг чувствителен к learning_rate и числу итераций. "
        f"4. IsolationForest даёт вспомогательный сигнал аномальности (PR-AUC {iso['pr_auc']:.3f}), но не заменяет контролируемую модель. "
        f"5. При разбиении по времени качество ниже, чем при случайном разбиении, поэтому перенос на будущие партии требует отдельной проверки.", ss['BodyJ']))

    story.append(P("8 Ограничения", ss['H1c']))
    story.append(P(
        "Каналы анонимны, поэтому выводы о причинах брака делать нельзя. Доля брака мала (104 из 1567), поэтому оценки метрик "
        "чувствительны к разбиению. Временной тест показывает риск дрейфа процесса. Заполнение пропусков медианой выбрано как простая базовая стратегия; "
        "для производства может понадобиться отдельная обработка пропусков и контроль дрейфа.", ss['BodyJ']))

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.8*CM, rightMargin=1.8*CM, topMargin=1.5*CM, bottomMargin=1.5*CM)
    doc.build(story)
    print('Report:', OUT)


if __name__ == '__main__':
    build()
