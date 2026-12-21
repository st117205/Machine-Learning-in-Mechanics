"""Конечно-элементный расчёт ортотропной пластины с центральным отверстием.

Геометрия: прямоугольник длиной L вдоль оси x и шириной W вдоль оси y.
В центре расположено круговое отверстие радиуса R = d/2. Растяжение
задано перемещениями ux = +/-delta на торцах x = +/-L/2. Оси материала
совпадают с осями x и y; направление x совпадает с направлением нагрузки.

Сетка строится в полярных координатах: внутренняя граница — точная окружность,
внешняя граница — стороны прямоугольника. Радиальные слои уплотнены к отверстию
логарифмическим законом. Используются треугольные элементы с постоянной
деформацией (CST) и плоское напряжённое состояние.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

LENGTH = 4.0
WIDTH = 2.0
EX_MPA = 200000.0
STRAIN = 1e-3
MESH_NR = 48
MESH_NA_PER_QUADRANT = 56


def make_mesh(ratio: float, nr: int = MESH_NR,
              na_per_quadrant: int = MESH_NA_PER_QUADRANT):
    """Построить узлы и треугольники для заданного d/W."""
    radius = ratio * WIDTH / 2.0
    corner_angle = np.arctan(WIDTH / LENGTH)
    n1 = na_per_quadrant // 2
    n2 = na_per_quadrant - n1
    quadrant = np.concatenate([
        np.linspace(0.0, corner_angle, n1, endpoint=False),
        np.linspace(corner_angle, np.pi / 2.0, n2 + 1),
    ])
    angles = np.concatenate([
        quadrant,
        np.pi - quadrant[-2::-1],
        np.pi + quadrant[1:],
        2 * np.pi - quadrant[-2:0:-1],
    ])
    angles = np.unique(np.round(angles, 12))
    angles = angles[angles < 2 * np.pi - 1e-10]
    n_angles = len(angles)

    cos_a, sin_a = np.cos(angles), np.sin(angles)
    rho = np.minimum(
        (LENGTH / 2) / np.maximum(np.abs(cos_a), 1e-14),
        (WIDTH / 2) / np.maximum(np.abs(sin_a), 1e-14),
    )
    t = np.linspace(0.0, 1.0, nr + 1) ** 1.25
    r = radius * (rho / radius) ** t[:, None]
    nodes = np.column_stack([
        (r * cos_a[None, :]).ravel(),
        (r * sin_a[None, :]).ravel(),
    ])

    triangles = []
    for i in range(nr):
        for j in range(n_angles):
            jn = (j + 1) % n_angles
            inner_j = i * n_angles + j
            outer_j = (i + 1) * n_angles + j
            outer_jn = (i + 1) * n_angles + jn
            inner_jn = i * n_angles + jn
            triangles.append([inner_j, outer_j, outer_jn])
            triangles.append([inner_j, outer_jn, inner_jn])

    return nodes, np.asarray(triangles, dtype=int), angles


def material_matrix(ex_ey: float, ex_gxy: float, nu_xy: float) -> np.ndarray:
    """Матрица плоского напряжённого состояния для ортотропного материала."""
    ey = EX_MPA / ex_ey
    gxy = EX_MPA / ex_gxy
    nu_yx = nu_xy * ey / EX_MPA
    den = 1.0 - nu_xy * nu_yx
    if den <= 0.0:
        raise ValueError("Не выполнено условие νxy·νyx < 1")
    return np.array([
        [EX_MPA / den, nu_xy * ey / den, 0.0],
        [nu_xy * ey / den, ey / den, 0.0],
        [0.0, 0.0, gxy],
    ])


def _element_matrices(nodes: np.ndarray, triangles: np.ndarray,
                      D: np.ndarray):
    rows, cols, values = [], [], []
    strain_matrices = []
    element_dofs = []
    for element, tri in enumerate(triangles):
        p = nodes[tri]
        x1, y1 = p[0]
        x2, y2 = p[1]
        x3, y3 = p[2]
        area = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if area <= 0.0:
            raise ValueError("Вырожденный конечный элемент")

        b = np.array([y2 - y3, y3 - y1, y1 - y2])
        c = np.array([x3 - x2, x1 - x3, x2 - x1])
        B = np.zeros((3, 6))
        B[0, 0::2] = b / (2 * area)
        B[1, 1::2] = c / (2 * area)
        B[2, 0::2] = c / (2 * area)
        B[2, 1::2] = b / (2 * area)

        ke = B.T @ D @ B * area
        dofs = np.array([[2 * node, 2 * node + 1] for node in tri]).ravel()
        rows.append(np.repeat(dofs, 6))
        cols.append(np.tile(dofs, 6))
        values.append(ke.ravel())
        strain_matrices.append(B)
        element_dofs.append(dofs)

    stiffness = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
        shape=(2 * len(nodes), 2 * len(nodes)),
    ).tocsr()
    return stiffness, strain_matrices, element_dofs


def solve_plate(ratio: float, ex_ey: float, ex_gxy: float, nu_xy: float,
                nr: int = MESH_NR,
                na_per_quadrant: int = MESH_NA_PER_QUADRANT,
                strain: float = STRAIN):
    """Вернуть расчётное K_t и значения напряжений для одной комбинации параметров."""
    nodes, triangles, angles = make_mesh(ratio, nr, na_per_quadrant)
    n_nodes = len(nodes)
    D = material_matrix(ex_ey, ex_gxy, nu_xy)
    K, B_matrices, element_dofs = _element_matrices(nodes, triangles, D)

    tol = 1e-8
    right = np.where(np.abs(nodes[:, 0] - LENGTH / 2) < tol)[0]
    left = np.where(np.abs(nodes[:, 0] + LENGTH / 2) < tol)[0]
    delta = strain * LENGTH / 2

    prescribed = {}
    for node in right:
        prescribed[2 * node] = delta
    for node in left:
        prescribed[2 * node] = -delta
    bottom_middle = int(np.argmin(
        np.abs(nodes[:, 1] + WIDTH / 2) + np.abs(nodes[:, 0])
    ))
    prescribed[2 * bottom_middle + 1] = 0.0

    fixed = np.array(sorted(prescribed), dtype=int)
    free = np.setdiff1d(np.arange(2 * n_nodes), fixed)
    u = np.zeros(2 * n_nodes)
    u[fixed] = [prescribed[dof] for dof in fixed]
    u[free] = spsolve(
        K[free][:, free].tocsc(),
        -K[free][:, fixed] @ u[fixed],
    )

    reactions = K @ u
    force = float(reactions[2 * right].sum())
    sigma_gross = force / WIDTH

    # Напряжения в элементах первого радиального слоя, осреднённые у узла отверстия.
    inner_stresses = []
    for j in range(len(angles)):
        for element in (2 * j, 2 * j + 1):
            inner_stresses.append(D @ B_matrices[element] @ u[element_dofs[element]])

    hoop = []
    for j, theta in enumerate(angles):
        s = (inner_stresses[2 * j] + inner_stresses[2 * j + 1]) / 2.0
        tangent = np.array([-np.sin(theta), np.cos(theta)])
        tensor = np.array([[s[0], s[2]], [s[2], s[1]]])
        hoop.append(float(tangent @ tensor @ tangent))

    sigma_max = max(hoop)
    return {
        "kt_fem": float(sigma_max / sigma_gross),
        "sigma_gross_mpa": float(sigma_gross),
        "sigma_max_mpa": float(sigma_max),
        "n_nodes": int(n_nodes),
        "n_elements": int(len(triangles)),
        "hoop_max_angle_deg": float(np.degrees(angles[int(np.argmax(hoop))])),
    }


def mesh_convergence(ratio: float = 0.30, ex_ey: float = 5.0,
                     ex_gxy: float = 6.0, nu_xy: float = 0.25):
    """Сходимость K_t при измельчении сетки на representative-варианте."""
    levels = [(20, 24), (32, 40), (48, 56), (64, 72)]
    rows = []
    previous = None
    for nr, na in levels:
        result = solve_plate(ratio, ex_ey, ex_gxy, nu_xy, nr=nr, na_per_quadrant=na)
        rows.append({
            "nr": nr,
            "na_per_quadrant": na,
            "n_nodes": result["n_nodes"],
            "n_elements": result["n_elements"],
            "kt_fem": result["kt_fem"],
            "delta_prev": float("nan") if previous is None else result["kt_fem"] - previous,
        })
        previous = result["kt_fem"]
    import pandas as pd
    return pd.DataFrame(rows)
