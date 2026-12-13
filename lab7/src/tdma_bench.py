import argparse
import csv
import os
import numpy as np
from mpi4py import MPI
from tridiag_utils import generate_tridiagonal, relative_residual
from tdma_seq import tdma_solve_basic, tdma_solve_optimized
from tdma_parallel import distribute_tridiag, tdma_parallel_kernel


def save_row(csv_path, row):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "N", "version", "procs", "repeats",
                "t_kernel_mean", "t_kernel_std", "t_total_mean", "t_comm_mean",
                "t_comp_mean", "rel_err", "residual"
            ])
        w.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    n = args.N

    if rank == 0:
        a, b, c, d, x_true = generate_tridiagonal(n, seed=42)
    else:
        a = b = c = d = x_true = None

    if size == 1:
        for ver_name, fn in (("seq_basic", tdma_solve_basic), ("seq_opt", tdma_solve_optimized)):
            times = []
            x_sol = None
            for _ in range(args.repeats):
                t0 = MPI.Wtime()
                x_sol = fn(a, b, c, d)
                times.append(MPI.Wtime() - t0)
            tm = float(np.mean(times))
            ts = float(np.std(times))
            rel_err = float(np.linalg.norm(x_sol - x_true) / np.linalg.norm(x_true))
            res = relative_residual(a, b, c, d, x_sol)
            print(
                f"[Done] N={n:7d} | ver={ver_name:9s} | p= 1 | "
                f"time={tm:.6f}s ± {ts:.6f}s | err={rel_err:.2e} | res={res:.2e}",
                flush=True,
            )
            if args.csv:
                save_row(args.csv, [
                    n, ver_name, 1, args.repeats,
                    f"{tm:.6f}", f"{ts:.6f}", f"{tm:.6f}", "0.000000", f"{tm:.6f}",
                    f"{rel_err:.3e}", f"{res:.3e}"
                ])
        return

    # Предварительное распределение для чистого замера ядра (t_kernel)
    a_loc, b_loc, c_loc, d_loc, rcounts, displs = distribute_tridiag(comm, a, b, c, d, n)
    m = int(rcounts[rank])

    kernel_times = []
    comm_times = []
    total_times = []
    x_par = np.empty(n, dtype=np.float64) if rank == 0 else None

    for _ in range(args.repeats):
        # 1) Полный цикл: Scatterv + ядро + Gatherv
        comm.Barrier()
        t_tot0 = MPI.Wtime()
        a_l, b_l, c_l, d_l, _, _ = distribute_tridiag(comm, a, b, c, d, n)
        x_l, _, _ = tdma_parallel_kernel(comm, a_l, b_l, c_l, d_l)
        comm.Gatherv(
            [x_l, m, MPI.DOUBLE],
            [x_par, rcounts, displs, MPI.DOUBLE] if rank == 0 else None,
            root=0,
        )
        comm.Barrier()
        total_times.append(MPI.Wtime() - t_tot0)

        # 2) Только вычислительное ядро (данные уже на процессах)
        comm.Barrier()
        t_k0 = MPI.Wtime()
        x_l, t_c, _ = tdma_parallel_kernel(comm, a_loc, b_loc, c_loc, d_loc)
        comm.Barrier()
        kernel_times.append(MPI.Wtime() - t_k0)
        comm_times.append(t_c)

    t_comm_max = comm.reduce(float(np.mean(comm_times)), op=MPI.MAX, root=0)

    if rank == 0:
        tk_mean = float(np.mean(kernel_times))
        tk_std = float(np.std(kernel_times))
        tt_mean = float(np.mean(total_times))
        t_comp = max(0.0, tk_mean - t_comm_max)
        rel_err = float(np.linalg.norm(x_par - x_true) / np.linalg.norm(x_true))
        res = relative_residual(a, b, c, d, x_par)
        print(
            f"[Done] N={n:7d} | ver=parallel  | p={size:2d} | "
            f"kernel={tk_mean:.6f}s ± {tk_std:.6f}s (comp={t_comp:.6f}, comm={t_comm_max:.6f}) | "
            f"total={tt_mean:.6f}s | err={rel_err:.2e}",
            flush=True,
        )
        if args.csv:
            save_row(args.csv, [
                n, "parallel", size, args.repeats,
                f"{tk_mean:.6f}", f"{tk_std:.6f}", f"{tt_mean:.6f}", f"{t_comm_max:.6f}",
                f"{t_comp:.6f}", f"{rel_err:.3e}", f"{res:.3e}"
            ])


if __name__ == "__main__":
    main()