import argparse
from pathlib import Path
import numpy as np
from mpi4py import MPI
from heat_common import (
    A_DOM, B_DOM, T0, T_END, EPS,
    u_init, u_left, u_right, get_decomposition, step_explicit_vec, append_csv,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=200)
    parser.add_argument("--M", type=int, default=20_000)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    N, M = args.N, args.M
    x, h = np.linspace(A_DOM, B_DOM, N + 1, retstep=True)
    tau = (T_END - T0) / M
    c_diff = EPS * tau / (h * h)
    c_adv = tau / (2.0 * h)

    rcounts, displs, rcounts_aux, displs_aux = get_decomposition(N + 1, numprocs, halo=1)
    n_own = int(rcounts[rank])
    n_aux = int(rcounts_aux[rank])
    own_start = 0 if rank == 0 else 1

    if rank == 0:
        u_global = u_init(x).astype(np.float64)
        u_global[0] = u_left(T0)
        u_global[-1] = u_right(T0)
    else:
        u_global = None

    u_curr_aux = np.empty(n_aux, dtype=np.float64)
    u_next_aux = np.empty(n_aux, dtype=np.float64)

    t_comm = 0.0
    comm.Barrier()
    t0 = MPI.Wtime()

    for m in range(M):
        tc = MPI.Wtime()
        comm.Scatterv(
            [u_global, rcounts_aux, displs_aux, MPI.DOUBLE] if rank == 0 else None,
            [u_curr_aux, n_aux, MPI.DOUBLE],
            root=0,
        )
        t_comm += MPI.Wtime() - tc

        step_explicit_vec(u_curr_aux, u_next_aux, c_diff, c_adv, tau)
        t_next = T0 + (m + 1) * tau
        if rank == 0:
            u_next_aux[0] = u_left(t_next)
        if rank == numprocs - 1:
            u_next_aux[-1] = u_right(t_next)

        tc = MPI.Wtime()
        comm.Gatherv(
            [u_next_aux[own_start:own_start + n_own], n_own, MPI.DOUBLE],
            [u_global, rcounts, displs, MPI.DOUBLE] if rank == 0 else None,
            root=0,
        )
        t_comm += MPI.Wtime() - tc

    comm.Barrier()
    t_total = MPI.Wtime() - t0
    t_comm_max = comm.reduce(t_comm, op=MPI.MAX, root=0)

    if rank == 0:
        t_comp = max(0.0, t_total - t_comm_max)
        ref_path = DATA_DIR / f"u_ref_{N}_{M}.npy"
        if ref_path.exists():
            u_ref = np.load(ref_path)
            max_err = float(np.max(np.abs(u_global - u_ref)))
        else:
            max_err = -1.0
        print(
            f"[Scatterv/Gatherv | N={N} M={M} | p={numprocs:2d}] "
            f"total={t_total:.4f}s | comp={t_comp:.4f}s | comm={t_comm_max:.4f}s | max_err={max_err:.2e}",
            flush=True,
        )
        if args.csv:
            append_csv(args.csv, [
                N, M, "scatter_gather", numprocs, 1,
                f"{t_total:.6f}", f"{t_comp:.6f}", f"{t_comm_max:.6f}", f"{max_err:.3e}"
            ])


if __name__ == "__main__":
    main()