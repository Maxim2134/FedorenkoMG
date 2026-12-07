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
from matvec_2d import auxiliary_arrays_determination
from cg_2d import conjugate_gradient_method_2d

DATASETS = {
    "A": (2_000_000, 200),   # Набор A из ЛР4 (scale 0.1), M >> N
    "B": (800_000, 500),     # Набор B из ЛР4 (scale 0.1), M >> N
    "C": (200_000, 1000),    # Набор C из ЛР4 (scale 0.1), M >> N
    "D": (10_000, 5000),     # Близкий к квадратному (M / N = 2) для анализа п. 3.3
}


def run_1d_full(comm, A_part, b_part, N, N_part, rcounts_N, displs_N, eps, max_iters):
    x_part = np.zeros(N_part, dtype=np.float64)
    x_full = np.empty(N, dtype=np.float64)
    p_full = np.empty(N, dtype=np.float64)
    r_part = np.zeros(N_part, dtype=np.float64)
    p_part = np.zeros(N_part, dtype=np.float64)
    q_part = np.zeros(N_part, dtype=np.float64)
    scalp = np.zeros(1, dtype=np.float64)
    scalp_temp = np.zeros(1, dtype=np.float64)

    s = 1
    while s <= max_iters:
        if s == 1:
            comm.Allgatherv([x_part, N_part, MPI.DOUBLE], [x_full, rcounts_N, displs_N, MPI.DOUBLE])
            diff = np.dot(A_part, x_full) - b_part
            r_temp = np.dot(A_part.T, diff)
            comm.Reduce_scatter(r_temp, r_part, recvcounts=rcounts_N, op=MPI.SUM)
        else:
            scalp_temp[0] = np.dot(p_part, q_part)
            comm.Allreduce([scalp_temp, 1, MPI.DOUBLE], [scalp, 1, MPI.DOUBLE], op=MPI.SUM)
            if abs(scalp[0]) < 1e-30:
                break
            r_part -= q_part / scalp[0]

        scalp_temp[0] = np.dot(r_part, r_part)
        comm.Allreduce([scalp_temp, 1, MPI.DOUBLE], [scalp, 1, MPI.DOUBLE], op=MPI.SUM)
        if np.sqrt(scalp[0]) < eps or abs(scalp[0]) < 1e-30:
            break
        p_part += r_part / scalp[0]

        comm.Allgatherv([p_part, N_part, MPI.DOUBLE], [p_full, rcounts_N, displs_N, MPI.DOUBLE])
        ap_local = np.dot(A_part, p_full)
        q_temp = np.dot(A_part.T, ap_local)
        comm.Reduce_scatter(q_temp, q_part, recvcounts=rcounts_N, op=MPI.SUM)

        scalp_temp[0] = np.dot(p_part, q_part)
        comm.Allreduce([scalp_temp, 1, MPI.DOUBLE], [scalp, 1, MPI.DOUBLE], op=MPI.SUM)
        if abs(scalp[0]) < 1e-30:
            break
        x_part -= p_part / scalp[0]
        s += 1

    x_sol = np.empty(N, dtype=np.float64) if comm.Get_rank() == 0 else None
    comm.Gatherv([x_part, N_part, MPI.DOUBLE], [x_sol, rcounts_N, displs_N, MPI.DOUBLE] if comm.Get_rank() == 0 else None, root=0)
    return x_sol, s - 1


def run_1d_simplified(comm, A_part, b_part, N, eps, max_iters):
    x = np.zeros(N, dtype=np.float64)
    r = np.zeros(N, dtype=np.float64)
    p = np.zeros(N, dtype=np.float64)
    q = np.zeros(N, dtype=np.float64)

    s = 1
    while s <= max_iters:
        if s == 1:
            diff = np.dot(A_part, x) - b_part
            r_temp = np.dot(A_part.T, diff)
            comm.Allreduce([r_temp, N, MPI.DOUBLE], [r, N, MPI.DOUBLE], op=MPI.SUM)
        else:
            pq = np.dot(p, q)
            if abs(pq) < 1e-30:
                break
            r -= q / pq

        rr = np.dot(r, r)
        if np.sqrt(rr) < eps or abs(rr) < 1e-30:
            break
        p += r / rr

        ap_local = np.dot(A_part, p)
        q_temp = np.dot(A_part.T, ap_local)
        comm.Allreduce([q_temp, N, MPI.DOUBLE], [q, N, MPI.DOUBLE], op=MPI.SUM)

        pq = np.dot(p, q)
        if abs(pq) < 1e-30:
            break
        x -= p / pq
        s += 1

    return x, s - 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["2d", "1d_full", "1d_simplified"], required=True)
    parser.add_argument("--set", dest="dataset", choices=list(DATASETS.keys()), required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-iters", type=int, default=50)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    M, N = DATASETS[args.dataset]
    eps = 1e-10
    x_true = np.sin(np.linspace(0, 3 * np.pi, N, dtype=np.float64))

    times = []
    iters_last = 0
    x_sol = None

    if args.version == "2d":
        grid_dim = int(np.sqrt(size))
        if grid_dim * grid_dim != size:
            if rank == 0:
                print(f"Ошибка: для 2d нужно квадратное число процессов, получено {size}")
            comm.Abort(1)
            sys.exit(1)

        comm_col = comm.Split(color=rank % grid_dim, key=rank)
        comm_row = comm.Split(color=rank // grid_dim, key=rank)
        row_id = comm_col.Get_rank()
        col_id = comm_row.Get_rank()

        rcounts_M, _ = auxiliary_arrays_determination(M, grid_dim)
        rcounts_N, displs_N = auxiliary_arrays_determination(N, grid_dim)
        M_part = int(rcounts_M[row_id])
        N_part = int(rcounts_N[col_id])

        # Распределённая генерация блока A_part и точной правой части b_part = A @ x_true
        rng = np.random.default_rng(1000 + row_id * 100 + col_id)
        A_part = rng.standard_normal((M_part, N_part), dtype=np.float64)
        c0 = int(displs_N[col_id])
        b_local = np.dot(A_part, x_true[c0:c0 + N_part])
        b_part = np.empty(M_part, dtype=np.float64) if col_id == 0 else None
        comm_row.Reduce(
            [b_local, M_part, MPI.DOUBLE],
            [b_part, M_part, MPI.DOUBLE] if col_id == 0 else None,
            op=MPI.SUM,
            root=0,
        )

        for _ in range(args.repeats):
            x_part = np.zeros(N_part, dtype=np.float64)
            comm.Barrier()
            t0 = MPI.Wtime()
            x_part, iters_last = conjugate_gradient_method_2d(
                comm_row, comm_col, A_part, b_part, x_part, M_part, N_part, N, eps=eps, max_iters=args.max_iters
            )
            comm.Barrier()
            times.append(MPI.Wtime() - t0)

        x_sol = np.empty(N, dtype=np.float64) if rank == 0 else None
        if row_id == 0:
            comm_row.Gatherv(
                [x_part, N_part, MPI.DOUBLE],
                [x_sol, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None,
                root=0,
            )

        comm_row.Free()
        comm_col.Free()
    else:
        rcounts_M, _ = auxiliary_arrays_determination(M, size)
        rcounts_N, displs_N = auxiliary_arrays_determination(N, size)
        M_part = int(rcounts_M[rank])
        N_part = int(rcounts_N[rank])

        rng = np.random.default_rng(2000 + rank)
        A_part = rng.standard_normal((M_part, N), dtype=np.float64)
        b_part = np.dot(A_part, x_true)

        for _ in range(args.repeats):
            comm.Barrier()
            t0 = MPI.Wtime()
            if args.version == "1d_full":
                x_sol, iters_last = run_1d_full(
                    comm, A_part, b_part, N, N_part, rcounts_N, displs_N, eps=eps, max_iters=args.max_iters
                )
            else:
                x_sol, iters_last = run_1d_simplified(
                    comm, A_part, b_part, N, eps=eps, max_iters=args.max_iters
                )
            comm.Barrier()
            times.append(MPI.Wtime() - t0)

    if rank == 0:
        t_mean = float(np.mean(times))
        t_std = float(np.std(times))
        t_min = float(np.min(times))
        rel_err = float(np.linalg.norm(x_sol - x_true) / np.linalg.norm(x_true))
        print(
            f"[Done] set={args.dataset} | ver={args.version:13s} | p={size:2d} | "
            f"iters={iters_last:2d} | mean={t_mean:.4f}s ± {t_std:.4f}s (min={t_min:.4f}s) | err={rel_err:.2e}",
            flush=True,
        )
        if args.csv:
            os.makedirs(os.path.dirname(args.csv), exist_ok=True)
            write_header = not os.path.exists(args.csv)
            with open(args.csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(["dataset", "M", "N", "version", "procs", "repeats", "iters", "t_mean", "t_std", "t_min", "rel_err"])
                w.writerow([
                    args.dataset, M, N, args.version, size, args.repeats, iters_last,
                    f"{t_mean:.6f}", f"{t_std:.6f}", f"{t_min:.6f}", f"{rel_err:.3e}"
                ])


if __name__ == "__main__":
    main()