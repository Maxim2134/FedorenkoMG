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

    # Декартова топология 2D ("сетка"): для 1, 4, 9, 16 даёт строго квадрат sqrt(p) x sqrt(p)
    dims = MPI.Compute_dims(numprocs, 2)
    num_row, num_col = int(dims[0]), int(dims[1])
    comm_cart = comm.Create_cart(dims=(num_row, num_col), periods=(False, False), reorder=True)
    rank_cart = comm_cart.Get_rank()
    my_row, my_col = comm_cart.Get_coords(rank_cart)
    root = comm_cart.Get_cart_rank((0, 0))

    up_x, down_x = comm_cart.Shift(direction=0, disp=1)
    left_y, right_y = comm_cart.Shift(direction=1, disp=1)

    Nx, Ny, M = args.Nx, args.Ny, args.M
    x, hx = np.linspace(A_DOM, B_DOM, Nx + 1, retstep=True)
    y, hy = np.linspace(C_DOM, D_DOM, Ny + 1, retstep=True)
    tau = (T_END - T0) / M

    c_dx = tau * EPS / (hx * hx)
    c_dy = tau * EPS / (hy * hy)
    c_ax = tau / (2.0 * hx)
    c_ay = tau / (2.0 * hy)

    rcounts_x, displs_x = auxiliary_arrays_determination(Nx + 1, num_row)
    rcounts_y, displs_y = auxiliary_arrays_determination(Ny + 1, num_col)

    n_x_own = int(rcounts_x[my_row])
    n_y_own = int(rcounts_y[my_col])
    x_own_start = int(displs_x[my_row])
    y_own_start = int(displs_y[my_col])

    has_up_x = my_row > 0
    has_down_x = my_row < num_row - 1
    has_left_y = my_col > 0
    has_right_y = my_col < num_col - 1

    hx_l = 1 if has_up_x else 0
    hx_r = 1 if has_down_x else 0
    hy_l = 1 if has_left_y else 0
    hy_r = 1 if has_right_y else 0

    n_x_aux = n_x_own + hx_l + hx_r
    n_y_aux = n_y_own + hy_l + hy_r

    x_loc = x[x_own_start - hx_l:x_own_start - hx_l + n_x_aux]
    y_loc = y[y_own_start - hy_l:y_own_start - hy_l + n_y_aux]

    X_loc, Y_loc = np.meshgrid(x_loc, y_loc, indexing="ij")
    u_init_loc = u_init(X_loc, Y_loc).astype(np.float64)
    if not has_up_x:
        u_init_loc[0, :] = u_left(y_loc, T0)
    if not has_down_x:
        u_init_loc[-1, :] = u_right(y_loc, T0)
    if not has_left_y:
        u_init_loc[:, 0] = u_bottom(x_loc, T0)
    if not has_right_y:
        u_init_loc[:, -1] = u_top(x_loc, T0)

    # Предвыделенные буферы для несмежных столбцов (обмен вдоль оси y)
    send_y = np.empty(n_x_aux, dtype=np.float64)
    recv_y = np.empty(n_x_aux, dtype=np.float64)

    times = []
    comm_x_times = []
    comm_y_times = []
    u_curr = None

    for _ in range(args.repeats):
        u_curr = u_init_loc.copy()
        u_next = u_init_loc.copy()
        t_cx = 0.0
        t_cy = 0.0

        comm_cart.Barrier()
        t0 = MPI.Wtime()

        for m in range(M):
            step_2d_vec(u_curr, u_next, c_dx, c_dy, c_ax, c_ay, tau)
            t_next = T0 + (m + 1) * tau
            if not has_up_x:
                u_next[0, :] = u_left(y_loc, t_next)
            if not has_down_x:
                u_next[-1, :] = u_right(y_loc, t_next)
            if not has_left_y:
                u_next[:, 0] = u_bottom(x_loc, t_next)
            if not has_right_y:
                u_next[:, -1] = u_top(x_loc, t_next)

            # Обмен вдоль оси x (непрерывные строки памяти)
            if num_row > 1:
                tc = MPI.Wtime()
                comm_cart.Sendrecv(
                    [u_next[-2, :], n_y_aux, MPI.DOUBLE], dest=down_x, sendtag=10,
                    recvbuf=[u_next[0, :], n_y_aux, MPI.DOUBLE], source=up_x, recvtag=10,
                )
                comm_cart.Sendrecv(
                    [u_next[1, :], n_y_aux, MPI.DOUBLE], dest=up_x, sendtag=11,
                    recvbuf=[u_next[-1, :], n_y_aux, MPI.DOUBLE], source=down_x, recvtag=11,
                )
                t_cx += MPI.Wtime() - tc

            # Обмен вдоль оси y (упаковка столбцов во временный буфер)
            if num_col > 1:
                tc = MPI.Wtime()
                if right_y != MPI.PROC_NULL:
                    np.copyto(send_y, u_next[:, -2])
                comm_cart.Sendrecv(
                    [send_y, n_x_aux, MPI.DOUBLE], dest=right_y, sendtag=20,
                    recvbuf=[recv_y, n_x_aux, MPI.DOUBLE], source=left_y, recvtag=20,
                )
                if left_y != MPI.PROC_NULL:
                    u_next[:, 0] = recv_y

                if left_y != MPI.PROC_NULL:
                    np.copyto(send_y, u_next[:, 1])
                comm_cart.Sendrecv(
                    [send_y, n_x_aux, MPI.DOUBLE], dest=left_y, sendtag=21,
                    recvbuf=[recv_y, n_x_aux, MPI.DOUBLE], source=right_y, recvtag=21,
                )
                if right_y != MPI.PROC_NULL:
                    u_next[:, -1] = recv_y
                t_cy += MPI.Wtime() - tc

            u_curr, u_next = u_next, u_curr

        comm_cart.Barrier()
        times.append(MPI.Wtime() - t0)
        comm_x_times.append(t_cx)
        comm_y_times.append(t_cy)

    # Сбор 2D-блоков на корневой процесс (0, 0) для верификации точности
    u_own = np.ascontiguousarray(u_curr[hx_l:hx_l + n_x_own, hy_l:hy_l + n_y_own])
    blocks = comm_cart.gather((x_own_start, y_own_start, u_own), root=root)

    t_cx_max = comm_cart.reduce(float(np.mean(comm_x_times)), op=MPI.MAX, root=root)
    t_cy_max = comm_cart.reduce(float(np.mean(comm_y_times)), op=MPI.MAX, root=root)
    t_comm_max = comm_cart.reduce(
        float(np.mean([a + b for a, b in zip(comm_x_times, comm_y_times)])), op=MPI.MAX, root=root
    )

    if rank_cart == root:
        u_global = np.empty((Nx + 1, Ny + 1), dtype=np.float64)
        for xs, ys, blk in blocks:
            u_global[xs:xs + blk.shape[0], ys:ys + blk.shape[1]] = blk

        t_mean = float(np.mean(times))
        t_std = float(np.std(times))
        t_comp = max(0.0, t_mean - t_comm_max)
        ref_path = DATA_DIR / f"u_ref_{Nx}_{Ny}_{M}.npy"
        max_err = float(np.max(np.abs(u_global - np.load(ref_path)))) if ref_path.exists() else -1.0
        print(
            f"[2D Decomp | {Nx}x{Ny} M={M} | p={numprocs:2d} ({num_row}x{num_col})] "
            f"mean={t_mean:.4f}s ± {t_std:.4f}s | comp={t_comp:.4f}s | "
            f"comm={t_comm_max:.4f}s (x={t_cx_max:.4f}, y={t_cy_max:.4f}) | max_err={max_err:.2e}",
            flush=True,
        )
        if args.csv:
            append_csv(args.csv, [
                Nx, Ny, M, "2d", numprocs, f"{num_row}x{num_col}", args.repeats,
                f"{t_mean:.6f}", f"{t_std:.6f}", f"{t_comp:.6f}",
                f"{t_comm_max:.6f}", f"{t_cx_max:.6f}", f"{t_cy_max:.6f}", f"{max_err:.3e}"
            ])

    comm_cart.Free()


if __name__ == "__main__":
    main()