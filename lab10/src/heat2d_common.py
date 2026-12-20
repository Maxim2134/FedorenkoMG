import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import csv
import numpy as np

A_DOM, B_DOM = -2.0, 2.0
C_DOM, D_DOM = -2.0, 2.0
T0, T_END = 0.0, 4.0
EPS = 10.0 ** (-1.5)


def u_init(x, y):
    return 0.5 * np.tanh((1.0 / EPS) * ((x - 0.5) ** 2 + (y - 0.5) ** 2 - 0.35 ** 2)) - 0.17


def u_left(y, t):
    return 0.33


def u_right(y, t):
    return 0.33


def u_bottom(x, t):
    return 0.33


def u_top(x, t):
    return 0.33


def auxiliary_arrays_determination(length, num):
    """Равномерное разбиение length узлов на num блоков: возвращает rcounts и displs."""
    ave, res = divmod(length, num)
    rcounts = np.array([ave + 1 if k < res else ave for k in range(num)], dtype=np.int32)
    displs = np.zeros(num, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
    return rcounts, displs


def step_2d_vec(u_curr, u_next, c_dx, c_dy, c_ax, c_ay, tau):
    """Один шаг явной 5-точечной 2D-схемы на внутренних узлах [1:-1, 1:-1]."""
    uc = u_curr[1:-1, 1:-1]
    ux_p = u_curr[2:, 1:-1]
    ux_m = u_curr[:-2, 1:-1]
    uy_p = u_curr[1:-1, 2:]
    uy_m = u_curr[1:-1, :-2]
    u_next[1:-1, 1:-1] = (
        uc
        + c_dx * (ux_p - 2.0 * uc + ux_m)
        + c_dy * (uy_p - 2.0 * uc + uy_m)
        + uc * (c_ax * (ux_p - ux_m) + c_ay * (uy_p - uy_m))
        + tau * (uc * uc * uc)
    )


def append_csv(csv_path, row):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "Nx", "Ny", "M", "version", "procs", "grid", "repeats",
                "t_total", "t_std", "t_comp", "t_comm", "t_comm_x", "t_comm_y", "max_err"
            ])
        w.writerow(row)