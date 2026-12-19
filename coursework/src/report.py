"""Генерация и сборка отчёта в шаблоне СПбГУ."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
RESULTS_DIR = ROOT / "results"

TEMPLATE = r"""\documentclass[a4paper,article,14pt]{extarticle}

% Подключаем главный пакет со всем необходимым
\usepackage{spbudiploma_tempora}

% Подключаемые пакеты шаблона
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

Отверстие в растянутой пластине нарушает поток напряжений: у кромки напряжение выше номинального. Для изотропной бесконечной пластины Кирш получил $K_t=3$. У ортотропного материала этот коэффициент зависит от отношения модулей Юнга и сдвиговой жесткости. Пересчитывать каждый вариант в конечно-элементном пакете неудобно, поэтому я собрал аналитический набор и обучил модель, которая возвращает $K_t$ по упругим константам.

За основу я взял формулы из приложенных работ: решение Кирша и формулу Лехницкого для ортотропной пластины. Отдельно проверил тот же подход на опубликованной выборке из 48 конечно-элементных расчётов прямоугольной пластины. Отличие от работы Ramírez Monares и Juárez (2024) в постановке: там признаками были геометрия $L/t$ и $w/r$, а здесь признаки описывают упругие свойства материала.

\section{Постановка задачи}

Нужно предсказать безразмерный коэффициент концентрации напряжений
\begin{equation}
    K_t = \frac{\sigma_{\max}}{\sigma_\infty}.
    \label{eq:kt}
\end{equation}
В качестве признаков я взял три величины: $\log_{10}(E_x/E_y)$, $\log_{10}(E_x/G_{xy})$ и $\nu_{xy}$. Здесь $E_x$ -- модуль Юнга вдоль нагрузки, $E_y$ -- поперечный модуль, $G_{xy}$ -- модуль сдвига, $\nu_{xy}$ -- коэффициент Пуассона.

Задачи работы: собрать набор значений $K_t$ по аналитическим формулам, обучить SVR и сравнить его с простыми моделями, проверить метод на опубликованных данных и на значении для T700S из приложенного отчёта.

\section{Исходные данные и формулы}

Для изотропного случая решение Кирша даёт $K_t=3$ независимо от упругих констант. Для ортотропной пластины с осями материала, совпадающими с направлением растяжения, приложенный отчёт даёт формулу Лехницкого:
\begin{equation}
    K_t = 1 + \sqrt{2\left(\sqrt{\frac{E_x}{E_y}}-\nu_{xy}\right)+\frac{E_x}{G_{xy}}}.
    \label{eq:lehnitskii}
\end{equation}
При $E_x=E_y=E$ и $G_{xy}=E/[2(1+\nu_{xy})]$ выражение переходит в $K_t=3$, поэтому изотропные точки можно использовать как контроль.

Аналитический набор состоит из @@N_TOTAL@@ точек. Из них @@N_ORTHO@@ точек получены методом латинского гиперкуба, а @@N_ISO@@ изотропных точек добавлены отдельно. Диапазоны признаков: $E_x/E_y$ от @@R_MIN@@ до @@R_MAX@@, $E_x/G_{xy}$ от @@G_MIN@@ до @@G_MAX@@, $\nu_{xy}$ от @@NU_MIN@@ до @@NU_MAX@@. Все точки удовлетворяют условию положительной определенности плоского закона Гука $\nu_{xy}^2<E_x/E_y$. Целевая величина меняется от @@KT_MIN@@ до @@KT_MAX@@.

\begin{table}[ht]
\centering
\caption{Состав наборов данных}
\begin{tabular}{lccc}
\hline
Набор & Число точек & Признаки & Интервал $K_t$ \\
\hline
Аналитический & @@N_TOTAL@@ & $\log_{10}(E_x/E_y)$, $\log_{10}(E_x/G_{xy})$, $\nu_{xy}$ & @@KT_MIN@@--@@KT_MAX@@ \\
Литературный FEM & @@N_LIT@@ & $L/t$, $w/r$ & 2,49--2,68 \\
\hline
\end{tabular}
\end{table}

Зависимость целевой величины от первых двух признаков при фиксированном $\nu_{xy}$ показана на рисунке~\ref{fig:surface}. Поверхность гладкая, но нелинейная, поэтому линейная модель здесь заведомо грубее.

\begin{figure}[ht]
\centering
\includegraphics[width=0.85\textwidth]{../results/figures/kt_surface.pdf}
\caption{Значения $K_t$ по формуле~\eqref{eq:lehnitskii} при $\nu_{xy}=0{,}28$}
\label{fig:surface}
\end{figure}

\section{Метод}

Я использовал SVR с гауссовым ядром. Признаки стандартизованы, так как логарифмические отношения и коэффициент Пуассона имеют разный масштаб. Параметр $\gamma$ зафиксирован по числу признаков, а $C$ и $\epsilon$ подобраны перебором по пяти блокам на обучающей части. Отложенная доля @@N_TEST@@ точек в подборе не участвовала. Настройки свелись к $C=@@BEST_C@@$, $\epsilon=@@BEST_EPS@@$.

Для сравнения взяты линейная регрессия, полином второй степени с гребневой регуляризацией и случайный лес. Качество оценено по RMSE, MAE, MAPE и $R^2$ на отложенной доле. Привлекать более сложные модели не было нужды: формула задаёт гладкую зависимость от трёх признаков.

На опубликованной выборке из 48 точек признаки другие, поэтому отдельно обучен SVR с признаками $L/t$ и $w/r$. Оценка сделана по схеме <<один против всех>>: каждая точка по очереди служила контролем, а параметры были теми же, что и в основном расчёте.

\section{Результаты}

SVR дал RMSE @@SVR_RMSE@@, MAE @@SVR_MAE@@, MAPE @@SVR_MAPE@@~\% и $R^2=@@SVR_R2@@$ на отложенной доле. Полином второй степени уступает по RMSE примерно в @@POLY_RATIO@@ раза, случайный лес -- в @@RF_RATIO@@ раза, линейная регрессия -- в @@LIN_RATIO@@ раза. Точность SVR объясняется тем, что метки рассчитаны по гладкой аналитической формуле от тех же признаков.

\begin{table}[ht]
\centering
\caption{Качество моделей на отложенной доле аналитического набора}
\begin{tabular}{lcccc}
\hline
Модель & RMSE & MAE & MAPE, \% & $R^2$ \\
\hline
@@MODEL_ROWS@@\hline
\end{tabular}
\end{table}

\begin{figure}[ht]
\centering
\includegraphics[width=0.95\textwidth]{../results/figures/svr_fit.pdf}
\caption{Предсказание SVR и остатки на отложенной доле}
\label{fig:svr}
\end{figure}

Для T700S из приложенного отчёта ($E_1=230$~ГПа, $E_2=15$~ГПа, $G_{12}=24$~ГПа, $\nu_{12}=0{,}28$) формула~\eqref{eq:lehnitskii} при нагрузке вдоль волокон даёт $K_t=@@T700_ANALYTIC@@$. В таблице FEM того же отчёта для $\alpha=0^\circ$ указано $K_t=@@T700_FEM@@$. Разница составляет @@T700_DIFF@@~\%. Это близкое совпадение для другой модели пластины, где есть конечная ширина и граничные условия.

\section{Проверка на опубликованной выборке}

На 48 точках FEM из работы Ramírez Monares и Juárez (2024) тот же SVR показал RMSE @@LIT_RMSE@@, MAE @@LIT_MAE@@, MAPE @@LIT_MAPE@@~\% и $R^2=@@LIT_R2@@$. В статье для SVR приведены RMSE около 0,01 и $R^2=0{,}92$ при пятиблочной перекрёстной проверке. Порядок ошибок совпадает; различие объясняется другой нормализацией признаков и схемой контроля.

\begin{figure}[ht]
\centering
\includegraphics[width=0.75\textwidth]{../results/figures/literature_loo.pdf}
\caption{Проверка SVR на опубликованных 48 точках FEM}
\label{fig:lit}
\end{figure}

\specialsection{Выводы}

\begin{enumerate}
    \item SVR предсказывает аналитический $K_t$ на отложенной доле с RMSE @@SVR_RMSE@@ и $R^2=@@SVR_R2@@$.
    \item Среди четырёх моделей SVR лучший: следующий результат у полинома второй степени, RMSE @@POLY_RMSE@@.
    \item На опубликованной выборке из 48 точек FEM получено $R^2=@@LIT_R2@@$ при RMSE @@LIT_RMSE@@.
    \item Для T700S аналитическое значение $K_t=@@T700_ANALYTIC@@$ отличается от FEM-значения @@T700_FEM@@ на @@T700_DIFF@@~\%.
\end{enumerate}

\specialsection{Ограничения и дальнейшая работа}

\begin{itemize}
    \item Метки основного набора рассчитаны по аналитической формуле. Модель наследует её границы: бесконечная пластина, линейная упругость, свободный круговой вырез.
    \item Угол волокон не вошёл в признаки. Четыре значения из приложенного отчёта использованы только как наблюдение, не как обучающая выборка.
    \item Настройки выбирались на данных, сгенерированных по тем же формулам. Проверка на новых конечно-элементных расчётах -- следующий шаг.
    \item Опубликованная выборка описывает геометрию конечной пластины и не переносит модель на другие материалы.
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
    return f"{float(value):.{digits}f}".replace(".", ",")


def write_latex(context):
    """Записать основной файл отчёта."""
    rows = []
    for name in context["model_order"]:
        m = context["metrics"][name]
        rows.append(
            f"{name} & {fmt(m['rmse'], 4)} & {fmt(m['mae'], 4)} & "
            f"{fmt(m['mape'], 2)} & {fmt(m['r2'], 5)} \\\\"
        )

    replacements = {
        "@@N_TOTAL@@": str(context["n_total"]),
        "@@N_ORTHO@@": str(context["n_ortho"]),
        "@@N_ISO@@": str(context["n_iso"]),
        "@@N_LIT@@": str(context["n_lit"]),
        "@@N_TEST@@": str(context["n_test"]),
        "@@R_MIN@@": fmt(context["r_min"], 2),
        "@@R_MAX@@": fmt(context["r_max"], 2),
        "@@G_MIN@@": fmt(context["g_min"], 0),
        "@@G_MAX@@": fmt(context["g_max"], 0),
        "@@NU_MIN@@": fmt(context["nu_min"], 2),
        "@@NU_MAX@@": fmt(context["nu_max"], 2),
        "@@KT_MIN@@": fmt(context["kt_min"], 2),
        "@@KT_MAX@@": fmt(context["kt_max"], 2),
        "@@BEST_C@@": fmt(context["best_params"]["C"], 0),
        "@@BEST_EPS@@": fmt(context["best_params"]["epsilon"], 3),
        "@@MODEL_ROWS@@": "\n".join(rows),
        "@@POLY_RATIO@@": fmt(context["poly_ratio"], 1),
        "@@RF_RATIO@@": fmt(context["rf_ratio"], 1),
        "@@LIN_RATIO@@": fmt(context["lin_ratio"], 1),
        "@@T700_ANALYTIC@@": fmt(context["t700_analytic"], 2),
        "@@T700_FEM@@": fmt(context["t700_fem"], 2),
        "@@T700_DIFF@@": fmt(context["t700_diff"], 1),
        "@@LIT_RMSE@@": fmt(context["lit_metrics"]["rmse"], 4),
        "@@LIT_MAE@@": fmt(context["lit_metrics"]["mae"], 4),
        "@@LIT_MAPE@@": fmt(context["lit_metrics"]["mape"], 2),
        "@@LIT_R2@@": fmt(context["lit_metrics"]["r2"], 5),
    }
    for name, prefix in [
        ("SVR (RBF)", "SVR"),
        ("Полином 2-й степени", "POLY"),
        ("Случайный лес", "RF"),
        ("Линейная регрессия", "LIN"),
    ]:
        m = context["metrics"][name]
        replacements[f"@@{prefix}_RMSE@@"] = fmt(m["rmse"], 4)
        replacements[f"@@{prefix}_MAE@@"] = fmt(m["mae"], 4)
        replacements[f"@@{prefix}_MAPE@@"] = fmt(m["mape"], 2)
        replacements[f"@@{prefix}_R2@@"] = fmt(m["r2"], 5)

    text = TEMPLATE
    for key, value in replacements.items():
        text = text.replace(key, value)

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
