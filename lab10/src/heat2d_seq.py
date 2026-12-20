import argparse
import time
from pathlib import Path
import numpy as np
from heat2d_common import (
    A_DOM, B_DOM, C_DOM, D_DOM, T0, T_END, EPS,
    u_init, u_left, u_right, u_bottom, u_top, step_2d_vec, append_csv,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def solve_seq_loops(Nx, Ny, M):
    """Классическая последовательная версия с тройным циклом (пример из лекции)."""
    x, hx = np.linspace(A_DOM, B_DOM, Nx + 1, retstep=True)
    y, hy = np.linspace(C_DOM, D_DOM, Ny + 1, retstep=True)
    t, tau = np.linspace(T0, T_END, M + 1, retstep=True)

    u = np.empty((M + 1, Nx + 1, Ny + 1), dtype=np.float64)
    for i in range(Nx + 1):
        for j in range(Ny + 1):
            u[0, i, j] = u_init(x[i], y[j])

    t0 = time.perf_counter()
    for m in range(M):
        t_next = t[m + 1]
        u[m + 1, 0, :] = u_left(y, t_next)
        u[m + 1, -1, :] = u_right(y, t_next)
        u[m + 1, :, 0] = u_bottom(x, t_next)
        u[m + 1, :, -1] = u_top(x, t_next)
        for i in range(1, Nx):
            for j in range(1, Ny):
                um = u[m, i, j]
                d2x = (u[m, i + 1, j] - 2.0 * um + u[m, i - 1, j]) / (hx * hx)
                d2y = (u[m, i, j + 1] - 2.0 * um + u[m, i, j - 1]) / (hy * hy)
                d1x = (u[m, i + 1, j] - u[m, i - 1, j]) / (2.0 * hx)
                d1y = (u[m, i, j + 1] - u[m, i, j - 1]) / (2.0 * hy)
                u[m + 1, i, j] = um + tau * (EPS * (d2x + d2y) + um * (d1x + d1y) + um * um * um)
    elapsed = time.perf_counter() - t0
    return x, y, t, u, elapsed


def solve_seq_vec(Nx, Ny, M, save_history=False):
    """Векторизованная 2-слойная последовательная версия (без хранения всех M слоёв)."""
    x, hx = np.linspace(A_DOM, B_DOM, Nx + 1, retstep=True)
    y, hy = np.linspace(C_DOM, D_DOM, Ny + 1, retstep=True)
    tau = (T_END - T0) / M

    c_dx = tau * EPS / (hx * hx)
    c_dy = tau * EPS / (hy * hy)
    c_ax = tau / (2.0 * hx)
    c_ay = tau / (2.0 * hy)

    X, Y = np.meshgrid(x, y, indexing="ij")
    u_curr = u_init(X, Y).astype(np.float64)
    u_curr[0, :] = u_left(y, T0)
    u_curr[-1, :] = u_right(y, T0)
    u_curr[:, 0] = u_bottom(x, T0)
    u_curr[:, -1] = u_top(x, T0)
    u_next = u_curr.copy()

    hist_t = [T0] if save_history else None
    hist_u = [u_curr.copy()] if save_history else None
    stride = max(1, M // 100) if save_history else 0

    t0 = time.perf_counter()
    for m in range(M):
        step_2d_vec(u_curr, u_next, c_dx, c_dy, c_ax, c_ay, tau)
        t_next = T0 + (m + 1) * tau
        u_next[0, :] = u_left(y, t_next)
        u_next[-1, :] = u_right(y, t_next)
        u_next[:, 0] = u_bottom(x, t_next)
        u_next[:, -1] = u_top(x, t_next)
        u_curr, u_next = u_next, u_curr

        if save_history and ((m + 1) % stride == 0 or m + 1 == M):
            hist_t.append(t_next)
            hist_u.append(u_curr.copy())

    elapsed = time.perf_counter() - t0
    if save_history:
        return x, y, u_curr, elapsed, np.array(hist_t), np.array(hist_u)
    return x, y, u_curr, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--Nx", type=int, default=None)
    parser.add_argument("--Ny", type=int, default=None)
    parser.add_argument("--M", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    if args.Nx is not None and args.Ny is not None and args.M is not None:
        times = []
        u_final = None
        for _ in range(args.repeats):
            _, _, u_final, dt = solve_seq_vec(args.Nx, args.Ny, args.M, save_history=False)
            times.append(dt)
        t_mean = float(np.mean(times))
        t_std = float(np.std(times))
        np.save(DATA_DIR / f"u_ref_{args.Nx}_{args.Ny}_{args.M}.npy", u_final)
        print(
            f"[Seq Vec | {args.Nx}x{args.Ny} M={args.M} | p= 1] "
            f"mean={t_mean:.4f}s ± {t_std:.4f}s | u_min={u_final.min():.4f} u_max={u_final.max():.4f}",
            flush=True,
        )
        if args.csv:
            append_csv(args.csv, [
                args.Nx, args.Ny, args.M, "seq_vec", 1, "1x1", args.repeats,
                f"{t_mean:.6f}", f"{t_std:.6f}", f"{t_mean:.6f}", "0.000000", "0.000000", "0.000000", "0.000e+00"
            ])
        return

    print("=== Часть 1: Верификация последовательных версий (Nx=Ny=50, M=500) ===", flush=True)
    x, y, t, u_loop, t_loop = solve_seq_loops(50, 50, 500)
    _, _, u_vec, t_vec, hist_t, hist_u = solve_seq_vec(50, 50, 500, save_history=True)
    max_diff = float(np.max(np.abs(u_loop[-1] - u_vec)))
    print(f"  Pure Python loops : {t_loop:.4f}s")
    print(f"  NumPy vectorized  : {t_vec:.4f}s | speedup={t_loop / t_vec:.1f}x | max_diff={max_diff:.2e}")

    np.save(DATA_DIR / "u_ref_50_50_500.npy", u_vec)
    np.savez(DATA_DIR / "results_50_500.npz", x=x, y=y, t=hist_t, u=hist_u)
    print(f"  Кадры для визуализации и анимации сохранены в {DATA_DIR / 'results_50_500.npz'}")


if __name__ == "__main__":
    main()