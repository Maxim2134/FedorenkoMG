import argparse
import sys
from pathlib import Path
import numpy as np
from mpi4py import MPI
from ros1_common import (
    A_DOM, B_DOM, T0, T_END, EPS, ALPHA,
    u_init, u_left, u_right, get_interior_decomposition, prepare_ros1_system_vec, append_csv,
)
from ros1_seq import tdma_seq_fast

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def parallel_tridiagonal_matrix_algorithm(comm_cart, a_loc, b_loc, c_loc, d_loc):
    """Параллельный метод прогонки (Sendrecv границ + Gather + решение редуцированной СЛАУ + Scatter)."""
    rank = comm_cart.Get_rank()
    size = comm_cart.Get_size()
    m = len(b_loc)

    if size == 1:
        return tdma_seq_fast(a_loc, b_loc, c_loc, d_loc), 0.0

    if m < 2:
        if rank == 0:
            print(f"Ошибка: на процесс приходится m={m} < 2 внутренних узлов.")
        comm_cart.Abort(1)
        sys.exit(1)

    a = a_loc.tolist()
    b = b_loc.tolist()
    c = c_loc.tolist()
    d = d_loc.tolist()

    u = [0.0] * (m - 1)
    w = [0.0] * (m - 1)
    u[0] = a[0]
    w[m - 2] = c[m - 2]

    # Локальный прямой ход (обнуление нижней диагонали)
    for i in range(1, m - 1):
        factor = a[i] / b[i - 1]
        b[i] -= factor * c[i - 1]
        d[i] -= factor * d[i - 1]
        u[i] -= factor * u[i - 1]

    # Локальный обратный ход (обнуление верхней диагонали)
    for i in range(m - 3, -1, -1):
        factor = c[i] / b[i + 1]
        d[i] -= factor * d[i + 1]
        u[i] -= factor * u[i + 1]
        w[i] -= factor * w[i + 1]

    # Формирование граничного уравнения блока
    f_last = a[m - 1] / b[m - 2]
    A_r = -f_last * u[m - 2]
    B_r = b[m - 1] - f_last * w[m - 2]
    C_r = 0.0
    D_r = d[m - 1] - f_last * d[m - 2]

    # Обмен граничным уравнением через Sendrecv
    tc0 = MPI.Wtime()
    left, right = comm_cart.Shift(0, 1)
    send_row0 = np.array([u[0], b[0], w[0], d[0]], dtype=np.float64)
    recv_row0 = np.empty(4, dtype=np.float64)
    comm_cart.Sendrecv(
        [send_row0, 4, MPI.DOUBLE], dest=left, sendtag=10,
        recvbuf=[recv_row0, 4, MPI.DOUBLE], source=right, recvtag=10,
    )

    if rank < size - 1:
        u_n, b_n, w_n, d_n = float(recv_row0[0]), float(recv_row0[1]), float(recv_row0[2]), float(recv_row0[3])
        alpha_c = c[m - 1] / b_n
        B_r -= alpha_c * u_n
        C_r = -alpha_c * w_n
        D_r -= alpha_c * d_n

    # Сбор редуцированной системы p x p на процессе 0, решение и Scatter обратно
    local_red = np.array([A_r, B_r, C_r, D_r], dtype=np.float64)
    all_red = np.empty((size, 4), dtype=np.float64) if rank == 0 else None
    comm_cart.Gather([local_red, 4, MPI.DOUBLE], [all_red, 4, MPI.DOUBLE] if rank == 0 else None, root=0)

    if rank == 0:
        y = tdma_seq_fast(all_red[:, 0], all_red[:, 1], all_red[:, 2], all_red[:, 3])
        iface_pairs = np.empty((size, 2), dtype=np.float64)
        iface_pairs[0, 0] = 0.0
        iface_pairs[0, 1] = y[0]
        for r in range(1, size):
            iface_pairs[r, 0] = y[r - 1]
            iface_pairs[r, 1] = y[r]
    else:
        iface_pairs = None

    my_iface = np.empty(2, dtype=np.float64)
    comm_cart.Scatter([iface_pairs, 2, MPI.DOUBLE] if rank == 0 else None, [my_iface, 2, MPI.DOUBLE], root=0)
    t_comm = MPI.Wtime() - tc0

    y_prev, y_curr = float(my_iface[0]), float(my_iface[1])
    x_list = [(d[i] - u[i] * y_prev - w[i] * y_curr) / b[i] for i in range(m - 1)]
    x_list.append(y_curr)
    return np.array(x_list, dtype=np.float64), t_comm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=200)
    parser.add_argument("--M", type=int, default=300)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    numprocs = comm.Get_size()

    # Декартова топология 1D
    comm_cart = comm.Create_cart(dims=[numprocs], periods=[False], reorder=True)
    rank_cart = comm_cart.Get_rank()
    left, right = comm_cart.Shift(direction=0, disp=1)

    N, M = args.N, args.M
    x, h = np.linspace(A_DOM, B_DOM, N + 1, retstep=True)
    tau = (T_END - T0) / M

    rcounts, displs, rcounts_aux, displs_aux = get_interior_decomposition(N - 1, numprocs)
    n_own = int(rcounts[rank_cart])
    n_aux = int(rcounts_aux[rank_cart])
    is_left = (rank_cart == 0)
    is_right = (rank_cart == numprocs - 1)

    if rank_cart == 0:
        u_global = u_init(x).astype(np.float64)
        u_global[0] = u_left(T0)
        u_global[-1] = u_right(T0)
    else:
        u_global = None

    u_aux = np.empty(n_aux, dtype=np.float64)

    t_prep = 0.0
    t_tdma_total = 0.0
    t_comm = 0.0

    comm_cart.Barrier()
    t0 = MPI.Wtime()

    # Начальное распределение данных через Scatterv
    tc = MPI.Wtime()
    comm_cart.Scatterv(
        [u_global, rcounts_aux, displs_aux, MPI.DOUBLE] if rank_cart == 0 else None,
        [u_aux, n_aux, MPI.DOUBLE],
        root=0,
    )
    t_comm += MPI.Wtime() - tc

    for m in range(M):
        t_m = T0 + m * tau

        tp0 = MPI.Wtime()
        a_loc, b_loc, c_loc, f_loc = prepare_ros1_system_vec(
            u_aux, t_m, tau, h, EPS, ALPHA, is_left, is_right
        )
        t_prep += MPI.Wtime() - tp0

        ts0 = MPI.Wtime()
        w1_loc, tc_tdma = parallel_tridiagonal_matrix_algorithm(comm_cart, a_loc, b_loc, c_loc, f_loc)
        t_tdma_total += MPI.Wtime() - ts0
        t_comm += tc_tdma

        # Обновление внутренних узлов и краевых условий
        u_aux[1:-1] += tau * w1_loc.real
        t_next = T0 + (m + 1) * tau
        if is_left:
            u_aux[0] = u_left(t_next)
        if is_right:
            u_aux[-1] = u_right(t_next)

        # Обмен граничными значениями с соседями через Sendrecv
        if numprocs > 1:
            tc = MPI.Wtime()
            comm_cart.Sendrecv(
                [u_aux[-2:-1], 1, MPI.DOUBLE], dest=right, sendtag=20,
                recvbuf=[u_aux[0:1], 1, MPI.DOUBLE], source=left, recvtag=20,
            )
            comm_cart.Sendrecv(
                [u_aux[1:2], 1, MPI.DOUBLE], dest=left, sendtag=21,
                recvbuf=[u_aux[-1:], 1, MPI.DOUBLE], source=right, recvtag=21,
            )
            t_comm += MPI.Wtime() - tc

    # Финальный сбор решения на процессе 0
    u_int = np.empty(N - 1, dtype=np.float64) if rank_cart == 0 else None
    tc = MPI.Wtime()
    comm_cart.Gatherv(
        [u_aux[1:-1], n_own, MPI.DOUBLE],
        [u_int, rcounts, displs, MPI.DOUBLE] if rank_cart == 0 else None,
        root=0,
    )
    t_comm += MPI.Wtime() - tc

    comm_cart.Barrier()
    t_total = MPI.Wtime() - t0

    t_prep_max = comm_cart.reduce(t_prep, op=MPI.MAX, root=0)
    t_comm_max = comm_cart.reduce(t_comm, op=MPI.MAX, root=0)

    if rank_cart == 0:
        u_global[0] = u_left(T_END)
        u_global[1:-1] = u_int
        u_global[-1] = u_right(T_END)

        t_tdma_comp = max(0.0, t_total - t_prep_max - t_comm_max)
        ref_path = DATA_DIR / f"u_ref_{N}_{M}.npy"
        max_err = float(np.max(np.abs(u_global - np.load(ref_path)))) if ref_path.exists() else -1.0

        print(
            f"[ROS1 Parallel     | N={N:5d} M={M:4d} | p={numprocs:2d}] "
            f"total={t_total:.4f}s (prep={t_prep_max:.4f}s, tdma={t_tdma_comp:.4f}s, comm={t_comm_max:.4f}s) | "
            f"max_err={max_err:.2e}",
            flush=True,
        )
        if args.csv:
            append_csv(args.csv, [
                N, M, "parallel", numprocs,
                f"{t_total:.6f}", f"{t_prep_max:.6f}", f"{t_tdma_comp:.6f}", f"{t_comm_max:.6f}", f"{max_err:.3e}"
            ])

    comm_cart.Free()


if __name__ == "__main__":
    main()