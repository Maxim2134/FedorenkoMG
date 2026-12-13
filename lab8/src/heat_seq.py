import argparse
import time
from pathlib import Path
import numpy as np
from heat_common import (
    A_DOM, B_DOM, T0, T_END, EPS,
    u_init, u_left, u_right, step_explicit_vec, append_csv,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def solve_seq_loops(N, M):
    """Классическая последовательная версия с вложенными циклами (пример 8.1 из лекции)."""
    x, h = np.linspace(A_DOM, B_DOM, N + 1, retstep=True)
    t, tau = np.linspace(T0, T_END, M + 1, retstep=True)

    u_curr = u_init(x).astype(np.float64)
    u_curr[0] = u_left(t[0])
    u_curr[-1] = u_right(t[0])
    u_next = np.empty_like(u_curr)

    inv_h2 = EPS * tau / (h * h)
    inv_2h = tau / (2.0 * h)

    t0 = time.perf_counter()
    for m in range(M):
        u_next[0] = u_left(t[m + 1])
        u_next[-1] = u_right(t[m + 1])
        for n in range(1, N):
            um = u_curr[n]
            u_next[n] = (
                um
                + inv_h2 * (u_curr[n + 1] - 2.0 * um + u_curr[n - 1])
                + inv_2h * um * (u_curr[n + 1] - u_curr[n - 1])
                + tau * um * um * um
            )
        u_curr, u_next = u_next, u_curr
    elapsed = time.perf_counter() - t0
    return x, u_curr, elapsed


def solve_seq_vec(N, M, save_snapshots=False):
    """Векторизованная 2-слойная последовательная версия (без хранения всей матрицы M x N)."""
    x, h = np.linspace(A_DOM, B_DOM, N + 1, retstep=True)
    tau = (T_END - T0) / M

    u_curr = u_init(x).astype(np.float64)
    u_curr[0] = u_left(T0)
    u_curr[-1] = u_right(T0)
    u_next = np.empty_like(u_curr)

    c_diff = EPS * tau / (h * h)
    c_adv = tau / (2.0 * h)

    snaps = {}
    heat_t = []
    heat_u = []
    if save_snapshots:
        snap_steps = {int(round(k * M / 6.0)) for k in range(7)}
        heat_stride = max(1, M // 200)
        snaps[0] = u_curr.copy()
        heat_t.append(T0)
        heat_u.append(u_curr.copy())
    else:
        snap_steps = set()
        heat_stride = 0

    t0 = time.perf_counter()
    for m in range(M):
        step_explicit_vec(u_curr, u_next, c_diff, c_adv, tau)
        t_next = T0 + (m + 1) * tau
        u_next[0] = u_left(t_next)
        u_next[-1] = u_right(t_next)
        u_curr, u_next = u_next, u_curr

        if save_snapshots:
            step_idx = m + 1
            if step_idx in snap_steps:
                snaps[step_idx] = u_curr.copy()
            if step_idx % heat_stride == 0 or step_idx == M:
                heat_t.append(t_next)
                heat_u.append(u_curr.copy())

    elapsed = time.perf_counter() - t0
    if save_snapshots:
        t_keys = sorted(snaps.keys())
        return x, u_curr, elapsed, (
            np.array([T0 + k * tau for k in t_keys]),
            np.array([snaps[k] for k in t_keys]),
            np.array(heat_t),
            np.array(heat_u),
        )
    return x, u_curr, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--M", type=int, default=None)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    if args.N is not None and args.M is not None:
        x, u_vec, t_vec = solve_seq_vec(args.N, args.M, save_snapshots=False)
        np.save(DATA_DIR / f"u_ref_{args.N}_{args.M}.npy", u_vec)
        print(f"[Seq Vec | N={args.N} M={args.M} | p= 1] total={t_vec:.4f}s | u_min={u_vec.min():.4f} u_max={u_vec.max():.4f}", flush=True)
        if args.csv:
            append_csv(args.csv, [args.N, args.M, "seq_vec", 1, 0, f"{t_vec:.6f}", f"{t_vec:.6f}", "0.000000", "0.000e+00"])
        return

    # 1. Верификация на параметрах примера 8.1 (N=200, M=20_000): цикл vs векторизация
    print("=== Часть 1: Верификация последовательных версий (N=200, M=20 000) ===", flush=True)
    x200, u_loop, t_loop = solve_seq_loops(200, 20_000)
    _, u_vec200, t_vec200, snap_data = solve_seq_vec(200, 20_000, save_snapshots=True)
    max_diff = float(np.max(np.abs(u_loop - u_vec200)))
    print(f"  Pure Python loop : {t_loop:.4f}s")
    print(f"  NumPy vectorized : {t_vec200:.4f}s | speedup = {t_loop / t_vec200:.1f}x | max_diff = {max_diff:.2e}")

    np.save(DATA_DIR / "u_ref_200_20000.npy", u_vec200)
    t_snaps, u_snaps, heat_t, heat_u = snap_data
    np.savez(DATA_DIR / "seq_snapshots.npz", x=x200, t_snaps=t_snaps, u_snaps=u_snaps, heat_t=heat_t, heat_u=heat_u)
    print(f"  Срезы решения для графиков сохранены в {DATA_DIR / 'seq_snapshots.npz'}")

    # 2. Эталонное решение на параметрах лекции (N=800, M=300_000)
    print("\n=== Расчёт эталона на параметрах лекции (N=800, M=300 000) ===", flush=True)
    _, u_vec800, t_vec800 = solve_seq_vec(800, 300_000, save_snapshots=False)
    np.save(DATA_DIR / "u_ref_800_300000.npy", u_vec800)
    print(f"  NumPy vectorized (N=800, M=300 000): {t_vec800:.4f}s | u_min={u_vec800.min():.4f} u_max={u_vec800.max():.4f}")


if __name__ == "__main__":
    main()