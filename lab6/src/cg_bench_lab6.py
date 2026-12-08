import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import sys
import numpy as np
from mpi4py import MPI
from cg_cart import auxiliary_arrays_determination, ring_sum_inplace, conjugate_gradient_method_cart

DATASETS = {
    "A": (2_000_000, 200),
    "B": (800_000, 500),
    "C": (200_000, 1000),
    "D": (10_000, 5000),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", dest="dataset", choices=list(DATASETS.keys()), required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-iters", type=int, default=50)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    world_rank = comm.Get_rank()
    size = comm.Get_size()

    grid_dim = int(np.sqrt(size))
    if grid_dim * grid_dim != size:
        if world_rank == 0:
            print(f"Ошибка: для 2D-тора нужно квадратное число процессов, получено {size}")
        comm.Abort(1)
        sys.exit(1)

    num_row = num_col = grid_dim
    comm_cart = comm.Create_cart(dims=(num_row, num_col), periods=(True, True), reorder=True)
    cart_rank = comm_cart.Get_rank()
    row_id, col_id = comm_cart.Get_coords(cart_rank)
    root = comm_cart.Get_cart_rank((0, 0))
    _, _ = comm_cart.Shift(0, 1)
    neighbour_left, neighbour_right = comm_cart.Shift(1, 1)

    M, N = DATASETS[args.dataset]
    eps = 1e-10
    x_true = np.sin(np.linspace(0, 3 * np.pi, N, dtype=np.float64))

    rcounts_M, _ = auxiliary_arrays_determination(M, num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, num_col)
    M_part = int(rcounts_M[row_id])
    N_part = int(rcounts_N[col_id])

    # Точно такая же распределённая генерация A_part и b_part = A @ x_true, как в ЛР5
    rng = np.random.default_rng(1000 + row_id * 100 + col_id)
    A_part = rng.standard_normal((M_part, N_part), dtype=np.float64)
    c0 = int(displs_N[col_id])
    b_local = np.dot(A_part, x_true[c0:c0 + N_part])
    b_full_row = np.empty(M_part, dtype=np.float64)
    buf_m = np.empty(M_part, dtype=np.float64)
    ring_sum_inplace(comm_cart, b_local, b_full_row, buf_m, neighbour_right, neighbour_left, num_col, tag=50)
    b_part = b_full_row if col_id == 0 else None

    times = []
    th_list, tv_list, ts_list = [], [], []
    iters_last = 0

    for _ in range(args.repeats):
        x_part = np.zeros(N_part, dtype=np.float64)
        comm_cart.Barrier()
        t0 = MPI.Wtime()
        x_part, iters_last, th, tv, ts = conjugate_gradient_method_cart(
            comm_cart, A_part, b_part, x_part, M_part, N_part, N,
            num_row, num_col, eps=eps, max_iters=args.max_iters,
        )
        comm_cart.Barrier()
        times.append(MPI.Wtime() - t0)
        th_list.append(th)
        tv_list.append(tv)
        ts_list.append(ts)

    # Сбор решения с первой строки для верификации
    if cart_rank == root:
        x_sol = np.empty(N, dtype=np.float64)
        x_sol[0:rcounts_N[0]] = x_part
        for c in range(1, num_col):
            src = comm_cart.Get_cart_rank((0, c))
            s0, s1 = int(displs_N[c]), int(displs_N[c] + rcounts_N[c])
            comm_cart.Recv([x_sol[s0:s1], int(rcounts_N[c]), MPI.DOUBLE], source=src, tag=200)
    elif row_id == 0:
        comm_cart.Send([x_part, N_part, MPI.DOUBLE], dest=root, tag=200)

    # Берём максимум времени коммуникаций по процессам (среднее по 5 прогонам)
    th_mean = comm_cart.reduce(float(np.mean(th_list)), op=MPI.MAX, root=root)
    tv_mean = comm_cart.reduce(float(np.mean(tv_list)), op=MPI.MAX, root=root)
    ts_mean = comm_cart.reduce(float(np.mean(ts_list)), op=MPI.MAX, root=root)

    if cart_rank == root:
        t_mean = float(np.mean(times))
        t_std = float(np.std(times))
        t_min = float(np.min(times))
        t_comm = th_mean + tv_mean + ts_mean
        t_comp = max(0.0, t_mean - t_comm)
        rel_err = float(np.linalg.norm(x_sol - x_true) / np.linalg.norm(x_true))
        print(
            f"[Done] set={args.dataset} | ver=2d_cart_ring | p={size:2d} | iters={iters_last:2d} | "
            f"mean={t_mean:.4f}s ± {t_std:.4f}s | comp={t_comp:.4f}s | "
            f"comm={t_comm:.4f}s (H={th_mean:.4f}, V={tv_mean:.4f}, S={ts_mean:.4f}) | err={rel_err:.2e}",
            flush=True,
        )
        if args.csv:
            os.makedirs(os.path.dirname(args.csv), exist_ok=True)
            write_header = not os.path.exists(args.csv)
            with open(args.csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow([
                        "dataset", "M", "N", "version", "procs", "repeats", "iters",
                        "t_mean", "t_std", "t_min", "t_comp", "t_comm", "t_horiz", "t_vert", "t_scalar", "rel_err"
                    ])
                w.writerow([
                    args.dataset, M, N, "2d_cart_ring", size, args.repeats, iters_last,
                    f"{t_mean:.6f}", f"{t_std:.6f}", f"{t_min:.6f}",
                    f"{t_comp:.6f}", f"{t_comm:.6f}", f"{th_mean:.6f}", f"{tv_mean:.6f}", f"{ts_mean:.6f}",
                    f"{rel_err:.3e}"
                ])

    comm_cart.Free()


if __name__ == "__main__":
    main()