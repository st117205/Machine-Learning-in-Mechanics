"""Генерация и сборка отчёта в шаблоне СПбГУ."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
RESULTS_DIR = ROOT / "results"

TEMPLATE = r"""\documentclass[a4paper,article,14pt]{extarticle}

\usepackage{spbudiploma_tempora}
\usepackage{euscript}
\usepackage{longtable}
\usepackage{makecell}
\usepackage[pdftex]{graphicx}
\usepackage{amsthm,amssymb, amsmath}
\usepackage{textcomp}

\begin{document}

\input{titlepage.tex}

\tableofcontents
\pagebreak

\specialsection{Введение}

Ранее постановка работы сводилась к приближению известной аналитической формулы: по упругим константам материала предсказывалось то же значение коэффициента концентрации напряжений, которое сначала вычислялось по формуле Лехницкого. Такая задача тривиальна, потому что метки и признаки связаны детерминированным выражением, а ошибка модели измеряет только точность аппроксимации гладкой функции.

В этой версии рассматривается пластина конечной ширины с круглым отверстием. Аналитическое решение для бесконечной пластины сохраняется как физическая база, а обучаемая модель предсказывает поправку к нему. Поправка получена по серии конечно-элементных расчётов, в которых менялись отношение диаметра отверстия к ширине пластины и упругие константы ортотропного материала. Так модель отвечает на содержательный вопрос: когда аналитическое решение перестаёт быть достаточно точным и какой выигрыш даёт машинное обучение.

\section{Постановка задачи}

Рассматривается прямоугольная пластина длиной $L$ и шириной $W$ с центральным круговым отверстием диаметра $d$. Растяжение приложено вдоль оси $x$ перемещениями на торцах. Оси материала совпадают с осями пластины: $E_x$ -- модуль вдоль нагрузки, $E_y$ -- поперечный модуль, $G_{xy}$ -- модуль сдвига, $\nu_{xy}$ -- коэффициент Пуассона.

Коэффициент концентрации напряжений определяется как
\begin{equation}
    K_t = \frac{\sigma_{\max}}{\sigma_{\infty}},
    \label{eq:kt}
\end{equation}
где $\sigma_{\max}$ -- максимальное окружное напряжение у кромки отверстия, а $\sigma_{\infty}$ -- номинальное напряжение по неослабленному сечению, найденное по реакции на нагруженном торце.

Для бесконечной ортотропной пластины используется решение Лехницкого:
\begin{equation}
    K_t^{\infty} = 1 + \sqrt{2\left(\sqrt{\frac{E_x}{E_y}}-\nu_{xy}\right)+\frac{E_x}{G_{xy}}}.
    \label{eq:lehnitskii}
\end{equation}
При $E_x=E_y$ и $G_{xy}=E/[2(1+\nu_{xy})]$ оно переходит в решение Кирша $K_t=3$. Конечная ширина пластины и граничные условия не входят в формулу~\eqref{eq:lehnitskii}, поэтому имеет смысл обучать остаток
\begin{equation}
    r = K_t^{FEM} - K_t^{\infty},
    \qquad
    \widehat K_t = K_t^{\infty} + \hat r .
    \label{eq:residual}
\end{equation}

Признаки модели: $\log_{10}(E_x/E_y)$, $\log_{10}(E_x/G_{xy})$, $\nu_{xy}$ и $d/W$. Метка -- $K_t^{FEM}$. Простая модель-база -- линейная регрессия того же остатка; дополнительный контрольный вариант -- полное отсутствие поправки, то есть чистая аналитическая формула.

\section{Конечно-элементная модель}

Расчётная область строится в полярных координатах с центром в отверстия. Внутренняя граница -- точная окружность, внешняя -- стороны прямоугольника. Использованы треугольные элементы с постоянной деформацией и плоское напряжённое состояние. Радиальные слои сгущены к кромке отверстия по логарифмическому закону. На торцах $x=\pm L/2$ заданы симметричные перемещения, нижняя средняя точка закреплена от вертикального смещения для устранения жёсткого движения.

За один расчёт сохранялись $K_t^{FEM}$, номинальное и максимальное напряжения, число узлов и элементов. Сходимость проверена на типовом варианте $d/W=0{,}26$, $E_x/E_y\approx 5$, $E_x/G_{xy}\approx 6$, $\nu_{xy}\approx 0{,}25$ при четырёх измельчениях сетки.

\begin{table}[ht]
\centering
\caption{Сходимость расчётного коэффициента при измельчении сетки}
\begin{tabular}{lcccc}
\hline
Сетка & Узлы & Элементы & $K_t$ & Изменение \\
\hline
@@MESH_ROWS@@\hline
\end{tabular}
\end{table}

\begin{figure}[ht]
\centering
\includegraphics[width=0.75\textwidth]{../results/figures/mesh_convergence.pdf}
\caption{Зависимость $K_t$ от числа узлов сетки}
\label{fig:mesh}
\end{figure}

Для рабочей сетки принято @@MESH_NR@@ радиальных слоёв и @@MESH_NA@@ угловых интервалов в квадранте; на ней $K_t=$@@KT_SELECTED@@. При переходе к наиболее густой сетке результат меняется ещё на @@MESH_LAST_CHANGE@@ и составляет @@KT_FINEST@@. Выбранная сетка используется во всей серии как компромисс между точностью и временем расчёта. Решение Кирша для малого отверстия служит дополнительной контрольной точкой: при $d/W \to 0$ расчётное $K_t$ стремится к трём для изотропного материала.

\section{Данные}

Материалы выбраны латинским гиперкубом: @@N_LHS@@ ортотропных сочетаний в диапазонах $E_x/E_y$ от @@R_MIN@@ до @@R_MAX@@, $E_x/G_{xy}$ от @@G_MIN@@ до @@G_MAX@@ и $\nu_{xy}$ от @@NU_MIN@@ до @@NU_MAX@@. Добавлены @@N_ISO@@ изотропных контрольных материала. Для каждого материала рассчитаны @@N_RATIOS@@ значений $d/W$ от @@RATIO_MIN@@ до @@RATIO_MAX@@. Всего получено @@N_TOTAL@@ МКЭ-решений.

\begin{table}[ht]
\centering
\caption{Состав расчётной выборки}
\begin{tabular}{lcc}
\hline
Величина & Число & Диапазон \\
\hline
Материалы & @@N_MATERIALS@@ & $E_x/E_y$: @@R_MIN@@--@@R_MAX@@ \\
Ортотропные / изотропные & @@N_LHS@@ / @@N_ISO@@ & $\nu_{xy}$: @@NU_MIN@@--@@NU_MAX@@ \\
Отношения $d/W$ & @@N_RATIOS@@ & @@RATIO_MIN@@--@@RATIO_MAX@@ \\
МКЭ-решения & @@N_TOTAL@@ & $K_t^{FEM}$: @@KT_FEM_MIN@@--@@KT_FEM_MAX@@ \\
\hline
\end{tabular}
\end{table}

Аналитическая база для той же выборки меняется от @@KT_INF_MIN@@ до @@KT_INF_MAX@@. Поправка $r$ находится в пределах от @@RESID_MIN@@ до @@RESID_MAX@@, то есть может иметь разные знаки. Это важно: модель обучается не на «ещё одной формуле», а на разности между формулой и расчётом.

\begin{figure}[ht]
\centering
\includegraphics[width=0.85\textwidth]{../results/figures/kt_surface.pdf}
\caption{Коэффициент $K_t$ по данным МКЭ в координатах $d/W$ и $\log_{10}(E_x/E_y)$}
\label{fig:surface}
\end{figure}

\begin{figure}[ht]
\centering
\includegraphics[width=0.85\textwidth]{../results/figures/correction_surface.pdf}
\caption{Поправка $r=K_t^{FEM}-K_t^{\infty}$ для той же выборки}
\label{fig:correction}
\end{figure}

\section{Метод обучения}

Отложенная доля составляет @@N_TEST@@ из @@N_TOTAL@@ решений; она не участвует ни в подборе гиперпараметров, ни в обучении. SVR с гауссовым ядром предсказывает остаток~\eqref{eq:residual}; признаки стандартизованы внутри конвейера. Параметры $C$ и $\epsilon$ подобраны пятиблочной перекрёстной проверкой только на обучающей части из @@N_TRAIN@@ точек. Лучшие значения: $C=@@BEST_C@@$, $\epsilon=@@BEST_EPS@@$; ошибка перекрёстной проверки RMSE равна @@CV_RMSE@@.

Для сравнения использованы две более простые стратегии. Линейная регрессия предсказывает тот же остаток по тем же четырём признакам. Второй контроль -- аналитическая формула без поправки. Качество оценивается по RMSE, MAE, MAPE и $R^2$ итогового $K_t$ на отложенной доле.

\section{Результаты}

\begin{table}[ht]
\centering
\caption{Качество итогового прогноза $K_t$ на отложенной доле}
\begin{tabular}{lcccc}
\hline
Модель & RMSE & MAE & MAPE, \% & $R^2$ \\
\hline
@@MODEL_ROWS@@\hline
\end{tabular}
\end{table}

Аналитическая формула без поправки даёт RMSE @@ANALYTIC_RMSE@@ и MAE @@ANALYTIC_MAE@@. Линейная регрессия поправки снижает RMSE до @@LINEAR_RMSE@@. SVR даёт RMSE @@SVR_RMSE@@, то есть выигрыш по RMSE примерно в @@SVR_GAIN@@ раза относительно аналитики. По самой поправке RMSE составил @@CORR_LINEAR_RMSE@@ у линейной модели и @@CORR_SVR_RMSE@@ у SVR.

\begin{figure}[ht]
\centering
\includegraphics[width=0.95\textwidth]{../results/figures/parity.pdf}
\caption{Сравнение аналитики, линейной поправки и SVR с МКЭ на отложенной доле}
\label{fig:parity}
\end{figure}

\begin{table}[ht]
\centering
\caption{Ошибка по отношениям $d/W$ на отложенной доле}
\begin{tabular}{lccccc}
\hline
$d/W$ & Точек & MAE аналитика & MAE лин. & MAE SVR & Доля $>5\%$ аналитика \\
\hline
@@ERROR_ROWS@@\hline
\end{tabular}
\end{table}

\begin{figure}[ht]
\centering
\includegraphics[width=0.8\textwidth]{../results/figures/error_by_ratio.pdf}
\caption{Средняя абсолютная ошибка итогового $K_t$ для каждого отношения $d/W$}
\label{fig:error}
\end{figure}

\section{Когда аналитическое решение недостаточно точно}

На отложенной доле доля вариантов с относительной ошибкой аналитики более 5\% составила @@ANALYTIC_GT5@@. После SVR-поправки такая доля равна @@SVR_GT5@@. Поправка SVR точнее аналитики для @@SVR_BETTER@@ доли наблюдений; линейная поправка -- для @@LINEAR_BETTER@@. Наибольшая польза от ML ожидается при больших отношениях $d/W$ и значительной анизотропии, где конечная ширина и граничные условия сильнее искажают поле напряжений по сравнению с бесконечной пластиной.

При малых $d/W$ аналитическая формула близка к расчёту, и поправка почти нулевая. В этом режиме сложная модель не нужна: её выигрыш не компенсирует затрат на расчёт и обучение. Это граница полезности метода, а не утверждение о его универсальности.

\specialsection{Выводы}

\begin{enumerate}
    \item Построена серия из @@N_TOTAL@@ МКЭ-расчётов пластины конечной ширины с круглым отверстием при изменении $d/W$ и упругих констант ортотропного материала.
    \item Аналитическое решение Лехницкого использовано как база, а SVR обучен предсказывать поправку к нему; простая линейная модель и формула без поправки служат базовыми вариантами.
    \item SVR снизил RMSE итогового $K_t$ на отложенной доле с @@ANALYTIC_RMSE@@ до @@SVR_RMSE@@; линейная регрессия дала RMSE @@LINEAR_RMSE@@.
    \item Доля точек, где аналитика ошибается более чем на 5\%, равна @@ANALYTIC_GT5@@; после поправки SVR -- @@SVR_GT5@@.
\end{enumerate}

\specialsection{Ограничения и дальнейшая работа}

\begin{itemize}
    \item Использован плоский случай, линейная упругость и идеальное круглое отверстие без концентраторов и начальных напряжений.
    \item Сетка и граничные условия фиксированы; сходимость показана на одном типовом варианте, а не для каждой точки выборки.
    \item Модель предсказывает поправку только внутри исследованных диапазонов $d/W$ и упругих отношений; экстраполяция за их пределы не проверена.
    \item Обучающая и отложенная выборки получены одним и тем же решателем, поэтому ошибка не включает погрешность реального эксперимента или другого пакета МКЭ.
    \item Дальнейшая работа -- проверить поправку на независимых расчётах и пластинках с другими схемами нагружения.
\end{itemize}

\begin{thebibliography}{1}

\bibitem{kirsch1898} Kirsch G. Die Theorie der Elastizität und die Bedürfnisse der Festigkeitslehre. Zeitschrift des Vereins Deutscher Ingenieure. 1898. Bd.~42. S.~797--807.

\bibitem{lehnitskii1957} Лехницкий С. Г. Анизотропные пластинки. М.: Гостехиздат, 1957. 464~с.

\bibitem{savin1951} Савин Г. В. Концентрация напряжений около отверстий. М.; Л.: ГИТТЛ, 1951. 496~с.

\bibitem{jones1999} Jones R. M. Mechanics of Composite Materials. 2nd ed. Philadelphia: Taylor \& Francis, 1999. 438~p.

\bibitem{ramirez2024} Ramírez Monares J. A., Florencia Juárez R. Regression Models for Estimating the Stress Concentration Factor of Rectangular Plates // Artificial Intelligence in Prescriptive Analytics. Cham: Springer, 2024. Pp.~429--450. DOI: \url{10.1007/978-3-031-66731-2_17}.

\bibitem{chang2021} Chang Y., Wang H. Machine learning solutions of stress concentration factors in perforated plate with single circular hole // European Journal of Applied Sciences. 2021. Vol.~9, no.~2. Pp.~343--350. DOI: \url{10.14738/aivp.92.10131}.

\bibitem{wang2016} Wang B., Zhao W., Du Y., Zhang G., Yang Y. Prediction of fatigue stress concentration factor using extreme learning machine // Computational Materials Science. 2016. Vol.~125. Pp.~136--145. DOI: \url{10.1016/j.commatsci.2016.08.035}.

\bibitem{tunsch2024} Tunsch P., Becker N., Schlecht B. Development of a workflow to build optimal machine learning models for stress concentration factor regression // Forschung im Ingenieurwesen. 2024. Vol.~88. DOI: \url{10.1007/s10010-024-00730-w}.

\bibitem{lim2022} Lim S., Dhimole V. K., Kim Y., Cho C. Investigations for Design Estimation of an Anisotropic Polymer Matrix Composite Plate with a Central Circular Hole under Uniaxial Tension // Polymers. 2022. Vol.~14, no.~10. Art.~1977. DOI: \url{10.3390/polym14101977}.

\end{thebibliography}

\end{document}
"""


def fmt(value, digits=3):
    """Десятичная запятая для типографского текста."""
    if value is None or pd.isna(value):
        return "--"
    return f"{float(value):.{digits}f}".replace(".", ",")


def _model_rows(context):
    rows = []
    for name in context["model_order"]:
        m = context["metrics"][name]
        rows.append(
            f"{name} & {fmt(m['rmse'], 4)} & {fmt(m['mae'], 4)} & "
            f"{fmt(m['mape'], 2)} & {fmt(m['r2'], 5)} \\\\"
        )
    return "\n".join(rows)


def _mesh_rows(context):
    frame = context["mesh_frame"]
    rows = []
    for i, (_, row) in enumerate(frame.iterrows()):
        change = "--" if i == 0 else fmt(row["delta_prev"], 3)
        label = f"{int(row['nr'])} x {int(row['na_per_quadrant'])}"
        rows.append(
            f"{label} & {int(row['n_nodes'])} & {int(row['n_elements'])} & "
            f"{fmt(row['kt_fem'], 3)} & {change} \\\\"
        )
    return "\n".join(rows)


def _error_rows(context):
    rows = []
    for _, row in context["error_by_ratio"].iterrows():
        rows.append(
            f"{fmt(row['d_over_w'], 2)} & {int(row['n'])} & "
            f"{fmt(row['analytic_mae'], 3)} & {fmt(row['linear_mae'], 3)} & "
            f"{fmt(row['svr_mae'], 3)} & {fmt(row['analytic_error_gt5pct'] * 100, 1)} \\\\"
        )
    return "\n".join(rows)


def write_latex(context):
    """Записать основной файл отчёта."""
    analytic = context["metrics"]["Аналитика без поправки"]
    linear = context["metrics"]["Линейная регрессия поправки"]
    svr = context["metrics"]["SVR (RBF) поправки"]

    replacements = {
        "@@N_TOTAL@@": str(context["n_total"]),
        "@@N_MATERIALS@@": str(context["n_materials"]),
        "@@N_LHS@@": str(context["n_lhs_materials"]),
        "@@N_ISO@@": str(context["n_isotropic_materials"]),
        "@@N_RATIOS@@": str(context["n_ratios"]),
        "@@RATIO_MIN@@": fmt(context["ratio_min"], 2),
        "@@RATIO_MAX@@": fmt(context["ratio_max"], 2),
        "@@R_MIN@@": fmt(context["ex_ey_min"], 2),
        "@@R_MAX@@": fmt(context["ex_ey_max"], 2),
        "@@G_MIN@@": fmt(context["ex_g_min"], 1),
        "@@G_MAX@@": fmt(context["ex_g_max"], 1),
        "@@NU_MIN@@": fmt(context["nu_min"], 2),
        "@@NU_MAX@@": fmt(context["nu_max"], 2),
        "@@KT_INF_MIN@@": fmt(context["kt_infinite_min"], 2),
        "@@KT_INF_MAX@@": fmt(context["kt_infinite_max"], 2),
        "@@KT_FEM_MIN@@": fmt(context["kt_fem_min"], 2),
        "@@KT_FEM_MAX@@": fmt(context["kt_fem_max"], 2),
        "@@RESID_MIN@@": fmt(context["residual_min"], 3),
        "@@RESID_MAX@@": fmt(context["residual_max"], 3),
        "@@N_TRAIN@@": str(context["n_train"]),
        "@@N_TEST@@": str(context["n_test"]),
        "@@BEST_C@@": fmt(context["best_C"], 0),
        "@@BEST_EPS@@": fmt(context["best_epsilon"], 2),
        "@@CV_RMSE@@": fmt(context["cv_rmse"], 4),
        "@@MODEL_ROWS@@": _model_rows(context),
        "@@MESH_ROWS@@": _mesh_rows(context),
        "@@ERROR_ROWS@@": _error_rows(context),
        "@@MESH_NR@@": str(context["mesh"]["selected_nr"]),
        "@@MESH_NA@@": str(context["mesh"]["selected_na_per_quadrant"]),
        "@@MESH_LAST_CHANGE@@": fmt(context["mesh"]["last_change"], 3),
        "@@KT_SELECTED@@": fmt(context["mesh"]["kt_selected"], 3),
        "@@KT_FINEST@@": fmt(context["mesh"]["kt_finest"], 3),
        "@@ANALYTIC_RMSE@@": fmt(analytic["rmse"], 4),
        "@@ANALYTIC_MAE@@": fmt(analytic["mae"], 4),
        "@@LINEAR_RMSE@@": fmt(linear["rmse"], 4),
        "@@SVR_RMSE@@": fmt(svr["rmse"], 4),
        "@@SVR_GAIN@@": fmt(analytic["rmse"] / svr["rmse"], 1),
        "@@CORR_LINEAR_RMSE@@": fmt(context["correction_metrics"]["Линейная регрессия поправки"]["rmse"], 4),
        "@@CORR_SVR_RMSE@@": fmt(context["correction_metrics"]["SVR (RBF) поправки"]["rmse"], 4),
        "@@ANALYTIC_GT5@@": fmt(context["analytic_error_gt5pct"] * 100, 1),
        "@@SVR_GT5@@": fmt(context["svr_error_gt5pct"] * 100, 1),
        "@@SVR_BETTER@@": fmt(context["svr_better_fraction"] * 100, 1),
        "@@LINEAR_BETTER@@": fmt(context["linear_better_fraction"] * 100, 1),
    }

    text = TEMPLATE
    for key, value in replacements.items():
        text = text.replace(key, str(value))

    target = REPORT_DIR / "main.tex"
    target.write_text(text, encoding="utf-8")
    return target


def build_pdf():
    """Собрать PDF из basic TeX и скопировать его в results."""
    tex = REPORT_DIR / "main.tex"
    if not tex.exists():
        raise FileNotFoundError(tex)
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
            cwd=REPORT_DIR,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    source = REPORT_DIR / "main.pdf"
    target = RESULTS_DIR / "report.pdf"
    target.write_bytes(source.read_bytes())
    for suffix in (".aux", ".log", ".out", ".toc"):
        path = REPORT_DIR / f"main{suffix}"
        if path.exists():
            path.unlink()
    if source.exists():
        source.unlink()
    return target
