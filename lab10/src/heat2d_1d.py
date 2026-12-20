import argparse
from pathlib import Path
import numpy as np
from mpi4py import MPI
from heat2d_common import (
    A_DOM, B_DOM, C_DOM, D_DOM, T0, T_END, EPS,
    u_init, u_left, u_right, u_bottom, u_top,
    auxiliary_arrays_determination, step_2d_vec, append_csv,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--Nx", type=int, default=50)
    parser.add_argument("--Ny", type=int, default=50)
    parser.add_argument("--M", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    numprocs = comm.Get_size()

    # Декартова топология 1D ("линейка")
    comm_cart = comm.Create_cart(dims=[numprocs], periods=[False], reorder=True)
    rank_cart = comm_cart.Get_rank()
    up_x, down_x = comm_cart.Shift(direction=0, disp=1)

    Nx, Ny, M = args.Nx, args.Ny, args.M
    x, hx = np.linspace(A_DOM, B_DOM, Nx + 1, retstep=True)
    y, hy = np.linspace(C_DOM, D_DOM, Ny + 1, retstep=True)
    tau = (T_END - T0) / M

    c_dx = tau * EPS / (hx * hx)
    c_dy = tau * EPS / (hy * hy)
    c_ax = tau / (2.0 * hx)
    c_ay = tau / (2.0 * hy)

    rcounts_x, displs_x = auxiliary_arrays_determination(Nx + 1, numprocs)
    n_x_own = int(rcounts_x[rank_cart])
    x_own_start = int(displs_x[rank_cart])

    has_left_x = rank_cart > 0
    has_right_x = rank_cart < numprocs - 1
    left_h = 1 if has_left_x else 0
    right_h = 1 if has_right_x else 0

    n_x_aux = n_x_own + left_h + right_h
    x_aux_start = x_own_start - left_h
    x_loc = x[x_aux_start:x_aux_start + n_x_aux]

    X_loc, Y_loc = np.meshgrid(x_loc, y, indexing="ij")
    u_init_loc = u_init(X_loc, Y_loc).astype(np.float64)
    if not has_left_x:
        u_init_loc[0, :] = u_left(y, T0)
    if not has_right_x:
        u_init_loc[-1, :] = u_right(y, T0)
    u_init_loc[:, 0] = u_bottom(x_loc, T0)
    u_init_loc[:, -1] = u_top(x_loc, T0)

    times = []
    comm_times = []
    u_curr = None

    for _ in range(args.repeats):
        u_curr = u_init_loc.copy()
        u_next = u_init_loc.copy()
        t_comm = 0.0

        comm_cart.Barrier()
        t0 = MPI.Wtime()

        for m in range(M):
            step_2d_vec(u_curr, u_next, c_dx, c_dy, c_ax, c_ay, tau)
            t_next = T0 + (m + 1) * tau
            if not has_left_x:
                u_next[0, :] = u_left(y, t_next)
            if not has_right_x:
                u_next[-1, :] = u_right(y, t_next)
            u_next[:, 0] = u_bottom(x_loc, t_next)
            u_next[:, -1] = u_top(x_loc, t_next)

            if numprocs > 1:
                tc = MPI.Wtime()
                comm_cart.Sendrecv(
                    [u_next[-2, :], Ny + 1, MPI.DOUBLE], dest=down_x, sendtag=10,
                    recvbuf=[u_next[0, :], Ny + 1, MPI.DOUBLE], source=up_x, recvtag=10,
                )
                comm_cart.Sendrecv(
                    [u_next[1, :], Ny + 1, MPI.DOUBLE], dest=up_x, sendtag=11,
                    recvbuf=[u_next[-1, :], Ny + 1, MPI.DOUBLE], source=down_x, recvtag=11,
                )
                t_comm += MPI.Wtime() - tc

            u_curr, u_next = u_next, u_curr

        comm_cart.Barrier()
        times.append(MPI.Wtime() - t0)
        comm_times.append(t_comm)

    # Сбор итогового поля на процессе 0 для верификации точности
    u_own = np.ascontiguousarray(u_curr[left_h:left_h + n_x_own, :])
    u_global = np.empty((Nx + 1, Ny + 1), dtype=np.float64) if rank_cart == 0 else None
    sendcounts = rcounts_x * (Ny + 1)
    senddispls = displs_x * (Ny + 1)
    comm_cart.Gatherv(
        [u_own, n_x_own * (Ny + 1), MPI.DOUBLE],
        [u_global, sendcounts, senddispls, MPI.DOUBLE] if rank_cart == 0 else None,
        root=0,
    )

    t_comm_max = comm_cart.reduce(float(np.mean(comm_times)), op=MPI.MAX, root=0)

    if rank_cart == 0:
        t_mean = float(np.mean(times))
        t_std = float(np.std(times))
        t_comp = max(0.0, t_mean - t_comm_max)
        ref_path = DATA_DIR / f"u_ref_{Nx}_{Ny}_{M}.npy"
        max_err = float(np.max(np.abs(u_global - np.load(ref_path)))) if ref_path.exists() else -1.0
        print(
            f"[1D Decomp | {Nx}x{Ny} M={M} | p={numprocs:2d} ({numprocs}x1)] "
            f"mean={t_mean:.4f}s ± {t_std:.4f}s | comp={t_comp:.4f}s | comm={t_comm_max:.4f}s | max_err={max_err:.2e}",
            flush=True,
        )
        if args.csv:
            append_csv(args.csv, [
                Nx, Ny, M, "1d", numprocs, f"{numprocs}x1", args.repeats,
                f"{t_mean:.6f}", f"{t_std:.6f}", f"{t_comp:.6f}",
                f"{t_comm_max:.6f}", f"{t_comm_max:.6f}", "0.000000", f"{max_err:.3e}"
            ])

    comm_cart.Free()


if __name__ == "__main__":
    main()