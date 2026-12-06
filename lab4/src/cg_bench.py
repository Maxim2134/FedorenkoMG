import os
# Отключаем внутреннюю многопоточность BLAS, чтобы потоки не конкурировали с MPI-процессами
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import sys
import numpy as np
from mpi4py import MPI

DATASETS = {
    "A": (20_000_000, 200),
    "B": (8_000_000, 500),
    "C": (2_000_000, 1000),
}


def get_counts_displs(length, numprocs):
    ave, res = divmod(length, numprocs)
    rcounts = np.array([ave + 1 if k < res else ave for k in range(numprocs)], dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
    return rcounts, displs


def run_cg_full(comm, A_part, b_part, N, N_part, rcounts_N, displs_N, eps, max_iters):
    x_part = np.zeros(N_part, dtype=np.float64)
    x_full = np.empty(N, dtype=np.float64)
    p_full = np.empty(N, dtype=np.float64)
    r_part = np.zeros(N_part, dtype=np.float64)
    p_part = np.zeros(N_part, dtype=np.float64)
    q_part = np.zeros(N_part, dtype=np.float64)

    scalp = np.zeros(1, dtype=np.float64)
    scalp_temp = np.zeros(1, dtype=np.float64)

    t_allgatherv = 0.0
    t_reduce_scatter = 0.0
    t_allreduce = 0.0

    comm.Barrier()
    t0 = MPI.Wtime()

    s = 1
    while s <= max_iters:
        if s == 1:
            tc = MPI.Wtime()
            comm.Allgatherv([x_part, N_part, MPI.DOUBLE],
                            [x_full, rcounts_N, displs_N, MPI.DOUBLE])
            t_allgatherv += MPI.Wtime() - tc

            diff = np.dot(A_part, x_full) - b_part
            r_temp = np.dot(A_part.T, diff)

            tc = MPI.Wtime()
            comm.Reduce_scatter(r_temp, r_part, recvcounts=rcounts_N, op=MPI.SUM)
            t_reduce_scatter += MPI.Wtime() - tc
        else:
            scalp_temp[0] = np.dot(p_part, q_part)
            tc = MPI.Wtime()
            comm.Allreduce([scalp_temp, 1, MPI.DOUBLE],
                           [scalp, 1, MPI.DOUBLE], op=MPI.SUM)
            t_allreduce += MPI.Wtime() - tc
            if abs(scalp[0]) < 1e-30:
                break
            r_part -= q_part / scalp[0]

        scalp_temp[0] = np.dot(r_part, r_part)
        tc = MPI.Wtime()
        comm.Allreduce([scalp_temp, 1, MPI.DOUBLE],
                       [scalp, 1, MPI.DOUBLE], op=MPI.SUM)
        t_allreduce += MPI.Wtime() - tc
        if np.sqrt(scalp[0]) < eps or abs(scalp[0]) < 1e-30:
            break
        p_part += r_part / scalp[0]

        tc = MPI.Wtime()
        comm.Allgatherv([p_part, N_part, MPI.DOUBLE],
                        [p_full, rcounts_N, displs_N, MPI.DOUBLE])
        t_allgatherv += MPI.Wtime() - tc

        ap_local = np.dot(A_part, p_full)
        q_temp = np.dot(A_part.T, ap_local)

        tc = MPI.Wtime()
        comm.Reduce_scatter(q_temp, q_part, recvcounts=rcounts_N, op=MPI.SUM)
        t_reduce_scatter += MPI.Wtime() - tc

        scalp_temp[0] = np.dot(p_part, q_part)
        tc = MPI.Wtime()
        comm.Allreduce([scalp_temp, 1, MPI.DOUBLE],
                       [scalp, 1, MPI.DOUBLE], op=MPI.SUM)
        t_allreduce += MPI.Wtime() - tc
        if abs(scalp[0]) < 1e-30:
            break
        x_part -= p_part / scalp[0]
        s += 1

    comm.Barrier()
    t_total = MPI.Wtime() - t0

    x_sol = np.empty(N, dtype=np.float64) if comm.Get_rank() == 0 else None
    comm.Gatherv([x_part, N_part, MPI.DOUBLE],
                 [x_sol, rcounts_N, displs_N, MPI.DOUBLE], root=0)

    return x_sol, s - 1, t_total, t_allgatherv, t_reduce_scatter, t_allreduce


def run_cg_simplified(comm, A_part, b_part, N, eps, max_iters):
    x = np.zeros(N, dtype=np.float64)
    r = np.zeros(N, dtype=np.float64)
    p = np.zeros(N, dtype=np.float64)
    q = np.zeros(N, dtype=np.float64)

    t_allreduce = 0.0

    comm.Barrier()
    t0 = MPI.Wtime()

    s = 1
    while s <= max_iters:
        if s == 1:
            diff = np.dot(A_part, x) - b_part
            r_temp = np.dot(A_part.T, diff)
            tc = MPI.Wtime()
            comm.Allreduce([r_temp, N, MPI.DOUBLE], [r, N, MPI.DOUBLE], op=MPI.SUM)
            t_allreduce += MPI.Wtime() - tc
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
        tc = MPI.Wtime()
        comm.Allreduce([q_temp, N, MPI.DOUBLE], [q, N, MPI.DOUBLE], op=MPI.SUM)
        t_allreduce += MPI.Wtime() - tc

        pq = np.dot(p, q)
        if abs(pq) < 1e-30:
            break
        x -= p / pq
        s += 1

    comm.Barrier()
    t_total = MPI.Wtime() - t0
    return x, s - 1, t_total, 0.0, 0.0, t_allreduce


def run_cg_optimized(comm, A_part, b_part, N, eps, max_iters):
    """Оптимизированная версия: float32 (в 2 раза меньше ОЗУ и трафика), MPI.IN_PLACE, preallocated out=."""
    M_part = A_part.shape[0]
    x = np.zeros(N, dtype=np.float32)
    r = np.zeros(N, dtype=np.float32)
    p = np.zeros(N, dtype=np.float32)
    q = np.zeros(N, dtype=np.float32)
    buf_m = np.empty(M_part, dtype=np.float32)

    t_allreduce = 0.0

    comm.Barrier()
    t0 = MPI.Wtime()

    s = 1
    while s <= max_iters:
        if s == 1:
            np.matmul(A_part, x, out=buf_m)
            buf_m -= b_part
            np.matmul(A_part.T, buf_m, out=r)
            tc = MPI.Wtime()
            comm.Allreduce(MPI.IN_PLACE, r, op=MPI.SUM)
            t_allreduce += MPI.Wtime() - tc
        else:
            pq = float(np.dot(p, q))
            if abs(pq) < 1e-30:
                break
            r -= q / np.float32(pq)

        rr = float(np.dot(r, r))
        if np.sqrt(rr) < eps or abs(rr) < 1e-30:
            break
        p += r / np.float32(rr)

        np.matmul(A_part, p, out=buf_m)
        np.matmul(A_part.T, buf_m, out=q)
        tc = MPI.Wtime()
        comm.Allreduce(MPI.IN_PLACE, q, op=MPI.SUM)
        t_allreduce += MPI.Wtime() - tc

        pq = float(np.dot(p, q))
        if abs(pq) < 1e-30:
            break
        x -= p / np.float32(pq)
        s += 1

    comm.Barrier()
    t_total = MPI.Wtime() - t0
    return x, s - 1, t_total, 0.0, 0.0, t_allreduce


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["full", "simplified", "optimized"], required=True)
    parser.add_argument("--set", dest="dataset", choices=["A", "B", "C"], default="C")
    parser.add_argument("--scale", type=float, default=1.0, help="Масштаб M (1.0 = оригинальный размер)")
    parser.add_argument("--weak", action="store_true", help="Режим слабой масштабируемости")
    parser.add_argument("--M_per_proc", type=int, default=500_000, help="Строк на процесс для weak scaling")
    parser.add_argument("--N", type=int, default=None, help="Переопределить N")
    parser.add_argument("--max-iters", type=int, default=20, help="Максимум итераций")
    parser.add_argument("--csv", type=str, default=None, help="Путь к CSV для сохранения результата")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if args.weak:
        N = args.N if args.N is not None else 500
        M = args.M_per_proc * size
        label = f"WEAK_{args.M_per_proc}x{N}"
    else:
        M_base, N_base = DATASETS[args.dataset]
        M = max(size, int(M_base * args.scale))
        N = args.N if args.N is not None else N_base
        label = args.dataset

    dtype = np.float32 if args.version == "optimized" else np.float64
    eps = 1e-5 if dtype == np.float32 else 1e-10

    rcounts_M, _ = get_counts_displs(M, size)
    rcounts_N, displs_N = get_counts_displs(N, size)
    M_part = int(rcounts_M[rank])
    N_part = int(rcounts_N[rank])

    est_gb = (M * N * np.dtype(dtype).itemsize) / (1024 ** 3)
    if rank == 0:
        print(f"[Start] ver={args.version} | set={label} | M={M} N={N} | procs={size} | RAM~{est_gb:.2f} GB", flush=True)

    # Распределённая генерация матрицы A_part и правой части b_part (без хранения полной A на rank 0)
    try:
        rng = np.random.default_rng(1000 + rank)
        A_part = rng.standard_normal((M_part, N), dtype=dtype)
        x_true = np.sin(np.linspace(0, 3 * np.pi, N, dtype=dtype))
        b_part = A_part @ x_true
    except MemoryError:
        print(f"[Rank {rank}] MemoryError при выделении A_part ({M_part}x{N}, {dtype.__name__})!", flush=True)
        comm.Abort(1)

    if args.version == "full":
        x_sol, iters, t_tot, t_ag, t_rs, t_ar = run_cg_full(
            comm, A_part, b_part, N, N_part, rcounts_N, displs_N, eps, args.max_iters
        )
    elif args.version == "simplified":
        x_sol, iters, t_tot, t_ag, t_rs, t_ar = run_cg_simplified(
            comm, A_part, b_part, N, eps, args.max_iters
        )
    else:
        x_sol, iters, t_tot, t_ag, t_rs, t_ar = run_cg_optimized(
            comm, A_part, b_part, N, eps, args.max_iters
        )

    # Усредняем (максимум по рангам) времена коммуникаций для честной оценки
    t_ag_max = comm.reduce(t_ag, op=MPI.MAX, root=0)
    t_rs_max = comm.reduce(t_rs, op=MPI.MAX, root=0)
    t_ar_max = comm.reduce(t_ar, op=MPI.MAX, root=0)

    if rank == 0:
        t_comm = t_ag_max + t_rs_max + t_ar_max
        t_comp = max(0.0, t_tot - t_comm)
        rel_err = float(np.linalg.norm(x_sol - x_true) / np.linalg.norm(x_true))
        print(
            f"[Done]  ver={args.version:10s} | set={label} | p={size:2d} | iters={iters:2d} | "
            f"total={t_tot:.4f}s | comp={t_comp:.4f}s | comm={t_comm:.4f}s "
            f"(AG={t_ag_max:.4f}, RS={t_rs_max:.4f}, AR={t_ar_max:.4f}) | err={rel_err:.2e}",
            flush=True,
        )
        if args.csv:
            os.makedirs(os.path.dirname(args.csv), exist_ok=True)
            write_header = not os.path.exists(args.csv)
            with open(args.csv, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow([
                        "version", "dataset", "M", "N", "procs", "iters",
                        "t_total", "t_comp", "t_comm", "t_allgatherv", "t_reduce_scatter", "t_allreduce", "rel_err"
                    ])
                w.writerow([
                    args.version, label, M, N, size, iters,
                    f"{t_tot:.6f}", f"{t_comp:.6f}", f"{t_comm:.6f}",
                    f"{t_ag_max:.6f}", f"{t_rs_max:.6f}", f"{t_ar_max:.6f}", f"{rel_err:.3e}"
                ])


if __name__ == "__main__":
    main()