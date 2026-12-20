import argparse
import time
from pathlib import Path
import numpy as np
from ros1_common import (
    A_DOM, B_DOM, T0, T_END, EPS, ALPHA,
    u_init, u_left, u_right, prepare_ros1_system_vec, append_csv,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def f(y, t, h, N, u_left_fn, u_right_fn, eps):
    """Правая часть системы (реализация из лекции)."""
    res = np.empty(N - 1, dtype=np.float64)
    res[0] = eps * (y[1] - 2.0 * y[0] + u_left_fn(t)) / h**2 + y[0] * (y[1] - u_left_fn(t)) / (2.0 * h) + y[0]**3
    for n in range(1, N - 2):
        res[n] = eps * (y[n + 1] - 2.0 * y[n] + y[n - 1]) / h**2 + y[n] * (y[n + 1] - y[n - 1]) / (2.0 * h) + y[n]**3
    res[N - 2] = eps * (u_right_fn(t) - 2.0 * y[N - 2] + y[N - 3]) / h**2 + y[N - 2] * (u_right_fn(t) - y[N - 3]) / (2.0 * h) + y[N - 2]**3
    return res


def diagonal_preparation(y, t, h, N, u_left_fn, u_right_fn, eps, tau, alpha):
    """Формирование трёхдиагональной матрицы E - alpha*tau*f_y (реализация из лекции)."""
    a = np.zeros(N - 1, dtype=np.float64)
    b = np.empty(N - 1, dtype=np.float64)
    c = np.zeros(N - 1, dtype=np.float64)
    b[0] = 1.0 - alpha * tau * (-2.0 * eps / h**2 + (y[1] - u_left_fn(t)) / (2.0 * h) + 3.0 * y[0]**2)
    c[0] = -alpha * tau * (eps / h**2 + y[0] / (2.0 * h))
    for n in range(1, N - 2):
        a[n] = -alpha * tau * (eps / h**2 - y[n] / (2.0 * h))
        b[n] = 1.0 - alpha * tau * (-2.0 * eps / h**2 + (y[n + 1] - y[n - 1]) / (2.0 * h) + 3.0 * y[n]**2)
        c[n] = -alpha * tau * (eps / h**2 + y[n] / (2.0 * h))
    a[N - 2] = -alpha * tau * (eps / h**2 - y[N - 2] / (2.0 * h))
    b[N - 2] = 1.0 - alpha * tau * (-2.0 * eps / h**2 + (u_right_fn(t) - y[N - 3]) / (2.0 * h) + 3.0 * y[N - 2]**2)
    return a, b, c


def consecutive_tridiagonal_matrix_algorithm(a, b, c, d):
    """Последовательный метод прогонки (реализация из лекции)."""
    n = len(d)
    x = np.empty(n, dtype=np.float64)
    for i in range(1, n):
        coef = a[i] / b[i - 1]
        b[i] = b[i] - coef * c[i - 1]
        d[i] = d[i] - coef * d[i - 1]
    x[n - 1] = d[n - 1] / b[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


def tdma_seq_fast(a, b, c, d):
    """Оптимизированная последовательная прогонка на нативных списках Python (1 деление на шаг)."""
    n = len(b)
    if n == 1:
        return np.array([float(d[0] / b[0])], dtype=np.float64)

    a_l = a.tolist()
    b_l = b.tolist()
    c_l = c.tolist()
    d_l = d.tolist()

    cp = [0.0] * n
    x = [0.0] * n

    inv = 1.0 / b_l[0]
    cp[0] = c_l[0] * inv
    x[0] = d_l[0] * inv

    for i in range(1, n - 1):
        ai = a_l[i]
        inv = 1.0 / (b_l[i] - ai * cp[i - 1])
        cp[i] = c_l[i] * inv
        x[i] = (d_l[i] - ai * x[i - 1]) * inv

    ai = a_l[n - 1]
    x[n - 1] = (d_l[n - 1] - ai * x[n - 2]) / (b_l[n - 1] - ai * cp[n - 2])

    for i in range(n - 2, -1, -1):
        x[i] -= cp[i] * x[i + 1]

    return np.array(x, dtype=np.float64)


def solve_ros1_seq_lecture(N, M):
    """Классическая последовательная версия ROS1 с функциями из лекции."""
    x, h = np.linspace(A_DOM, B_DOM, N + 1, retstep=True)
    t, tau = np.linspace(T0, T_END, M + 1, retstep=True)

    y = u_init(x[1:-1]).astype(np.float64)

    t0 = time.perf_counter()
    for m in range(M):
        a, b, c = diagonal_preparation(y, t[m], h, N, u_left, u_right, EPS, tau, ALPHA)
        rhs = f(y, t[m] + 0.5 * tau, h, N, u_left, u_right, EPS)
        w1 = consecutive_tridiagonal_matrix_algorithm(a, b, c, rhs)
        y = y + tau * w1.real
    elapsed = time.perf_counter() - t0

    u_final = np.empty(N + 1, dtype=np.float64)
    u_final[0] = u_left(T_END)
    u_final[1:-1] = y
    u_final[-1] = u_right(T_END)
    return x, u_final, elapsed


def solve_ros1_seq_opt(N, M, save_snapshots=False):
    """Оптимизированная последовательная версия ROS1 (векторизация f/J + быстрая прогонка)."""
    x, h = np.linspace(A_DOM, B_DOM, N + 1, retstep=True)
    tau = (T_END - T0) / M

    u = u_init(x).astype(np.float64)
    u[0] = u_left(T0)
    u[-1] = u_right(T0)

    snaps = {}
    heat_t, heat_u = [], []
    if save_snapshots:
        snap_steps = {int(round(k * M / 5.0)) for k in range(6)}
        heat_stride = max(1, M // 150)
        snaps[0] = u.copy()
        heat_t.append(T0)
        heat_u.append(u.copy())
    else:
        snap_steps = set()
        heat_stride = 0

    t_prep = 0.0
    t_tdma = 0.0

    t0 = time.perf_counter()
    for m in range(M):
        t_m = T0 + m * tau
        tp0 = time.perf_counter()
        a, b, c, rhs = prepare_ros1_system_vec(u, t_m, tau, h, EPS, ALPHA, True, True)
        t_prep += time.perf_counter() - tp0

        ts0 = time.perf_counter()
        w1 = tdma_seq_fast(a, b, c, rhs)
        t_tdma += time.perf_counter() - ts0

        u[1:-1] += tau * w1.real
        t_next = T0 + (m + 1) * tau
        u[0] = u_left(t_next)
        u[-1] = u_right(t_next)

        if save_snapshots:
            step_idx = m + 1
            if step_idx in snap_steps:
                snaps[step_idx] = u.copy()
            if step_idx % heat_stride == 0 or step_idx == M:
                heat_t.append(t_next)
                heat_u.append(u.copy())

    t_total = time.perf_counter() - t0
    if save_snapshots:
        t_keys = sorted(snaps.keys())
        return x, u, t_total, t_prep, t_tdma, (
            np.array([T0 + k * tau for k in t_keys]),
            np.array([snaps[k] for k in t_keys]),
            np.array(heat_t),
            np.array(heat_u),
        )
    return x, u, t_total, t_prep, t_tdma


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--M", type=int, default=None)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    if args.N is not None and args.M is not None:
        _, u_opt, t_tot, t_prep, t_tdma = solve_ros1_seq_opt(args.N, args.M, save_snapshots=False)
        np.save(DATA_DIR / f"u_ref_{args.N}_{args.M}.npy", u_opt)
        print(
            f"[ROS1 Seq Opt | N={args.N:5d} M={args.M:4d} | p= 1] "
            f"total={t_tot:.4f}s (prep={t_prep:.4f}s, tdma={t_tdma:.4f}s) | "
            f"u_min={u_opt.min():.4f} u_max={u_opt.max():.4f}",
            flush=True,
        )
        if args.csv:
            append_csv(args.csv, [
                args.N, args.M, "seq_opt", 1,
                f"{t_tot:.6f}", f"{t_prep:.6f}", f"{t_tdma:.6f}", "0.000000", "0.000e+00"
            ])
        return

    print("=== Часть 1: Верификация последовательных версий ROS1 (N=200, M=300, T=2.0) ===", flush=True)
    x200, u_lec, t_lec = solve_ros1_seq_lecture(200, 300)
    _, u_opt, t_opt, t_prep, t_tdma, snap_data = solve_ros1_seq_opt(200, 300, save_snapshots=True)
    max_diff = float(np.max(np.abs(u_lec - u_opt)))
    print(f"  Lecture loop ROS1 : {t_lec:.4f}s")
    print(f"  Optimized ROS1    : {t_opt:.4f}s (prep={t_prep:.4f}s, tdma={t_tdma:.4f}s) | speedup={t_lec / t_opt:.1f}x | max_diff={max_diff:.2e}")

    np.save(DATA_DIR / "u_ref_200_300.npy", u_opt)
    t_snaps, u_snaps, heat_t, heat_u = snap_data
    np.savez(DATA_DIR / "ros1_snapshots.npz", x=x200, t_snaps=t_snaps, u_snaps=u_snaps, heat_t=heat_t, heat_u=heat_u)
    print(f"  Срезы решения сохранены в {DATA_DIR / 'ros1_snapshots.npz'}")


if __name__ == "__main__":
    main()