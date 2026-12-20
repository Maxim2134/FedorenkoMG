import csv
import os
import numpy as np

A_DOM, B_DOM = 0.0, 1.0
T0, T_END = 0.0, 2.0
EPS = 10.0 ** (-1.5)
ALPHA = 0.5


def u_init(x):
    return np.sin(3.0 * np.pi * (x - 1.0 / 6.0))


def u_left(t):
    return -1.0


def u_right(t):
    return 1.0


def get_interior_decomposition(n_interior, numprocs):
    """
    Разбиение n_interior = N - 1 внутренних неизвестных по numprocs процессам.
    В массиве u_global длины N + 1 каждый процесс k получает окно u_aux длины rcounts[k] + 2
    со смещением displs_aux[k] = displs[k] (1 левый сосед/граница + rcounts[k] своих + 1 правый сосед/граница).
    """
    ave, res = divmod(n_interior, numprocs)
    rcounts = np.array([ave + 1 if k < res else ave for k in range(numprocs)], dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
    rcounts_aux = rcounts + 2
    displs_aux = displs.copy()
    return rcounts, displs, rcounts_aux, displs_aux


def prepare_ros1_system_vec(u_aux, t_m, tau, h, eps, alpha, is_left_boundary, is_right_boundary):
    """
    Векторизованное вычисление правой части f(y, t_m + tau/2) и трёх диагоналей матрицы
    E - alpha * tau * f_y(y, t_m) на локальном окне u_aux длины m + 2.
    """
    inv_h2 = eps / (h * h)
    inv_2h = 1.0 / (2.0 * h)
    at = alpha * tau

    y_m = u_aux[1:-1]
    y_l = u_aux[:-2]
    y_r = u_aux[2:]

    # Правая часть f(y_m, t_m + tau/2)
    f_loc = inv_h2 * (y_r - 2.0 * y_m + y_l) + y_m * (y_r - y_l) * inv_2h + (y_m * y_m * y_m)
    if is_left_boundary:
        ul_half = u_left(t_m + 0.5 * tau)
        y0, y1 = y_m[0], y_r[0]
        f_loc[0] = inv_h2 * (y1 - 2.0 * y0 + ul_half) + y0 * (y1 - ul_half) * inv_2h + y0 * y0 * y0
    if is_right_boundary:
        ur_half = u_right(t_m + 0.5 * tau)
        ye, ym1 = y_m[-1], y_l[-1]
        f_loc[-1] = inv_h2 * (ur_half - 2.0 * ye + ym1) + ye * (ur_half - ym1) * inv_2h + ye * ye * ye

    # Диагонали матрицы E - alpha * tau * f_y(y_m, t_m)
    a_loc = -at * (inv_h2 - y_m * inv_2h)
    b_loc = 1.0 - at * (-2.0 * inv_h2 + (y_r - y_l) * inv_2h + 3.0 * (y_m * y_m))
    c_loc = -at * (inv_h2 + y_m * inv_2h)

    if is_left_boundary:
        a_loc[0] = 0.0
    if is_right_boundary:
        c_loc[-1] = 0.0

    return a_loc, b_loc, c_loc, f_loc


def append_csv(csv_path, row):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "N", "M", "version", "procs",
                "t_total", "t_prep", "t_tdma_comp", "t_comm", "max_err"
            ])
        w.writerow(row)