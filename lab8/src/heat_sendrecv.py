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
    numprocs = comm.Get_size()

    # Одномерная декартова топология (непериодическая цепочка)
    comm_cart = comm.Create_cart(dims=[numprocs], periods=[False], reorder=True)
    rank_cart = comm_cart.Get_rank()
    left, right = comm_cart.Shift(direction=0, disp=1)

    N, M = args.N, args.M
    x, h = np.linspace(A_DOM, B_DOM, N + 1, retstep=True)
    tau = (T_END - T0) / M
    c_diff = EPS * tau / (h * h)
    c_adv = tau / (2.0 * h)

    rcounts, displs, rcounts_aux, displs_aux = get_decomposition(N + 1, numprocs, halo=1)
    n_own = int(rcounts[rank_cart])
    n_aux = int(rcounts_aux[rank_cart])
    own_start = 0 if rank_cart == 0 else 1

    if rank_cart == 0:
        u_global = u_init(x).astype(np.float64)
        u_global[0] = u_left(T0)
        u_global[-1] = u_right(T0)
    else:
        u_global = None

    u_curr = np.empty(n_aux, dtype=np.float64)
    u_next = np.empty(n_aux, dtype=np.float64)

    comm_cart.Barrier()
    t0 = MPI.Wtime()

    # Начальное распределение данных (1 раз)
    tc = MPI.Wtime()
    comm_cart.Scatterv(
        [u_global, rcounts_aux, displs_aux, MPI.DOUBLE] if rank_cart == 0 else None,
        [u_curr, n_aux, MPI.DOUBLE],
        root=0,
    )
    t_comm = MPI.Wtime() - tc

    for m in range(M):
        step_explicit_vec(u_curr, u_next, c_diff, c_adv, tau)
        t_next = T0 + (m + 1) * tau
        if rank_cart == 0:
            u_next[0] = u_left(t_next)
        if rank_cart == numprocs - 1:
            u_next[-1] = u_right(t_next)

        if numprocs > 1:
            tc = MPI.Wtime()
            # 1) Правый крайний свой узел -> правому соседу; приём левого граничного от левого соседа
            comm_cart.Sendrecv(
                [u_next[-2:-1], 1, MPI.DOUBLE], dest=right, sendtag=0,
                recvbuf=[u_next[0:1], 1, MPI.DOUBLE], source=left, recvtag=0,
            )
            # 2) Левый крайний свой узел -> левому соседу; приём правого граничного от правого соседа
            comm_cart.Sendrecv(
                [u_next[1:2], 1, MPI.DOUBLE], dest=left, sendtag=1,
                recvbuf=[u_next[-1:], 1, MPI.DOUBLE], source=right, recvtag=1,
            )
            t_comm += MPI.Wtime() - tc

        u_curr, u_next = u_next, u_curr

    # Финальный сбор решения (1 раз)
    tc = MPI.Wtime()
    comm_cart.Gatherv(
        [u_curr[own_start:own_start + n_own], n_own, MPI.DOUBLE],
        [u_global, rcounts, displs, MPI.DOUBLE] if rank_cart == 0 else None,
        root=0,
    )
    t_comm += MPI.Wtime() - tc

    comm_cart.Barrier()
    t_total = MPI.Wtime() - t0
    t_comm_max = comm_cart.reduce(t_comm, op=MPI.MAX, root=0)

    if rank_cart == 0:
        t_comp = max(0.0, t_total - t_comm_max)
        ref_path = DATA_DIR / f"u_ref_{N}_{M}.npy"
        if ref_path.exists():
            u_ref = np.load(ref_path)
            max_err = float(np.max(np.abs(u_global - u_ref)))
        else:
            max_err = -1.0
        print(
            f"[Sendrecv (K=1)   | N={N} M={M} | p={numprocs:2d}] "
            f"total={t_total:.4f}s | comp={t_comp:.4f}s | comm={t_comm_max:.4f}s | max_err={max_err:.2e}",
            flush=True,
        )
        if args.csv:
            append_csv(args.csv, [
                N, M, "sendrecv", numprocs, 1,
                f"{t_total:.6f}", f"{t_comp:.6f}", f"{t_comm_max:.6f}", f"{max_err:.3e}"
            ])

    comm_cart.Free()


if __name__ == "__main__":
    main()