import csv
import os
import numpy as np

A_DOM, B_DOM = 0.0, 1.0
T0, T_END = 0.0, 6.0
EPS = 10.0 ** (-1.5)


def u_init(x):
    return np.sin(3.0 * np.pi * (x - 1.0 / 6.0))


def u_left(t):
    return -1.0


def u_right(t):
    return 1.0


def get_decomposition(n_nodes, numprocs, halo=1):
    """
    Возвращает (rcounts, displs, rcounts_aux, displs_aux) для разбиения n_nodes = N + 1 узлов
    между numprocs процессами с учётом halo граничных (призрачных) узлов с каждой внутренней стороны.
    """
    ave, res = divmod(n_nodes, numprocs)
    rcounts = np.array([ave + 1 if k < res else ave for k in range(numprocs)], dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])

    if numprocs == 1 or halo == 0:
        return rcounts, displs, rcounts.copy(), displs.copy()

    rcounts_aux = np.empty(numprocs, dtype=np.int32)
    displs_aux = np.empty(numprocs, dtype=np.int32)
    for k in range(numprocs):
        left_h = halo if k > 0 else 0
        right_h = halo if k < numprocs - 1 else 0
        rcounts_aux[k] = rcounts[k] + left_h + right_h
        displs_aux[k] = displs[k] - left_h

    return rcounts, displs, rcounts_aux, displs_aux


def step_explicit_vec(u_curr, u_next, c_diff, c_adv, tau, lo=1, hi=None):
    """Один шаг явной разностной схемы на срезе [lo:hi] (векторизованный NumPy)."""
    if hi is None:
        hi = len(u_curr) - 1
    u_m = u_curr[lo:hi]
    u_l = u_curr[lo - 1:hi - 1]
    u_r = u_curr[lo + 1:hi + 1]
    u_next[lo:hi] = (
        u_m
        + c_diff * (u_r - 2.0 * u_m + u_l)
        + c_adv * u_m * (u_r - u_l)
        + tau * (u_m * u_m * u_m)
    )


def append_csv(csv_path, row):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "N", "M", "version", "procs", "halo",
                "t_total", "t_comp", "t_comm", "max_err"
            ])
        w.writerow(row)