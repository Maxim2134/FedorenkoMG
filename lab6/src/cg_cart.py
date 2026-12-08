import sys
from pathlib import Path
import numpy as np
from mpi4py import MPI

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def auxiliary_arrays_determination(length, num):
    ave, res = divmod(length, num)
    rcounts = np.array([ave + 1 if k < res else ave for k in range(num)], dtype=np.int32)
    displs = np.zeros(num, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
    return rcounts, displs


def ring_sum_inplace(comm_cart, local_arr, total_out, sendrecv_buf, dest, source, ring_size, tag=0):
    """Кольцевое суммирование через Sendrecv_replace с переиспользованием буферов."""
    np.copyto(total_out, local_arr)
    if ring_size <= 1:
        return
    np.copyto(sendrecv_buf, local_arr)
    for _ in range(ring_size - 1):
        comm_cart.Sendrecv_replace(
            [sendrecv_buf, sendrecv_buf.size, MPI.DOUBLE],
            dest=dest, sendtag=tag,
            source=source, recvtag=tag,
        )
        total_out += sendrecv_buf


def ring_any_stop(comm_cart, local_flag, n_right, n_left, n_down, n_up, num_col, num_row):
    """Согласованная проверка остановки по всему тору (только через Sendrecv_replace)."""
    flag = int(local_flag)
    buf = np.array([flag], dtype=np.int32)
    for _ in range(num_col - 1):
        comm_cart.Sendrecv_replace([buf, 1, MPI.INT], dest=n_right, sendtag=91, source=n_left, recvtag=91)
        if buf[0] > flag:
            flag = int(buf[0])
    buf[0] = flag
    for _ in range(num_row - 1):
        comm_cart.Sendrecv_replace([buf, 1, MPI.INT], dest=n_down, sendtag=92, source=n_up, recvtag=92)
        if buf[0] > flag:
            flag = int(buf[0])
    return flag > 0


def conjugate_gradient_method_cart(
    comm_cart, A_part, b_part, x_part, M_part, N_part, N, num_row, num_col, eps=1e-10, max_iters=None
):
    """МСГ на декартовом торе: все редукции выполнены циклами с Sendrecv_replace."""
    cart_rank = comm_cart.Get_rank()
    _, col_id = comm_cart.Get_coords(cart_rank)

    # Этап 2.3: определение соседей в декартовой топологии
    neighbour_up, neighbour_down = comm_cart.Shift(0, 1)
    neighbour_left, neighbour_right = comm_cart.Shift(1, 1)

    if max_iters is None:
        max_iters = N

    p_part = np.zeros(N_part, dtype=np.float64)
    r_part = np.zeros(N_part, dtype=np.float64)
    q_part = np.zeros(N_part, dtype=np.float64)
    ap_part = np.empty(M_part, dtype=np.float64)

    buf_m = np.empty(M_part, dtype=np.float64)
    buf_n = np.empty(N_part, dtype=np.float64)
    scal_local = np.zeros(1, dtype=np.float64)
    scal_total = np.zeros(1, dtype=np.float64)
    scal_buf = np.zeros(1, dtype=np.float64)

    t_horiz = 0.0
    t_vert = 0.0
    t_scalar = 0.0
    pq_prev = 0.0

    s = 1
    while s <= max_iters:
        if s == 1:
            # r = A.T @ (A @ x - b)
            ax_temp = np.dot(A_part, x_part)
            if col_id == 0:
                ax_temp -= b_part

            tc = MPI.Wtime()
            ring_sum_inplace(comm_cart, ax_temp, ap_part, buf_m, neighbour_right, neighbour_left, num_col, tag=1)
            t_horiz += MPI.Wtime() - tc

            r_temp = np.dot(A_part.T, ap_part)
            tc = MPI.Wtime()
            ring_sum_inplace(comm_cart, r_temp, r_part, buf_n, neighbour_down, neighbour_up, num_row, tag=2)
            t_vert += MPI.Wtime() - tc
        else:
            r_part -= q_part / pq_prev

        # Скалярное произведение (r, r) через горизонтальное кольцо Sendrecv_replace
        scal_local[0] = np.dot(r_part, r_part)
        tc = MPI.Wtime()
        ring_sum_inplace(comm_cart, scal_local, scal_total, scal_buf, neighbour_right, neighbour_left, num_col, tag=3)
        rr = float(scal_total[0])
        should_stop = ring_any_stop(
            comm_cart, 1 if (np.sqrt(rr) < eps or abs(rr) < 1e-30) else 0,
            neighbour_right, neighbour_left, neighbour_down, neighbour_up, num_col, num_row,
        )
        t_scalar += MPI.Wtime() - tc
        if should_stop:
            break

        p_part += r_part / rr

        # q = A.T @ (A @ p): горизонтальное кольцо -> ap_part, вертикальное -> q_part
        ap_temp = np.dot(A_part, p_part)
        tc = MPI.Wtime()
        ring_sum_inplace(comm_cart, ap_temp, ap_part, buf_m, neighbour_right, neighbour_left, num_col, tag=4)
        t_horiz += MPI.Wtime() - tc

        q_temp = np.dot(A_part.T, ap_part)
        tc = MPI.Wtime()
        ring_sum_inplace(comm_cart, q_temp, q_part, buf_n, neighbour_down, neighbour_up, num_row, tag=5)
        t_vert += MPI.Wtime() - tc

        # Скалярное произведение (p, q) через горизонтальное кольцо Sendrecv_replace
        scal_local[0] = np.dot(p_part, q_part)
        tc = MPI.Wtime()
        ring_sum_inplace(comm_cart, scal_local, scal_total, scal_buf, neighbour_right, neighbour_left, num_col, tag=6)
        pq_prev = float(scal_total[0])
        should_stop = ring_any_stop(
            comm_cart, 1 if abs(pq_prev) < 1e-30 else 0,
            neighbour_right, neighbour_left, neighbour_down, neighbour_up, num_col, num_row,
        )
        t_scalar += MPI.Wtime() - tc
        if should_stop:
            break

        x_part -= p_part / pq_prev
        s += 1

    return x_part, s - 1, t_horiz, t_vert, t_scalar


def main():
    comm = MPI.COMM_WORLD
    world_rank = comm.Get_rank()
    numprocs = comm.Get_size()

    grid_dim = int(np.sqrt(numprocs))
    if grid_dim * grid_dim != numprocs:
        if world_rank == 0:
            print(f"Ошибка: numprocs={numprocs} не является квадратом натурального числа (нужно 1, 4, 9, 16, ...).")
        comm.Abort(1)
        sys.exit(1)

    num_row = num_col = grid_dim
    comm_cart = comm.Create_cart(dims=(num_row, num_col), periods=(True, True), reorder=True)
    cart_rank = comm_cart.Get_rank()
    row_id, col_id = comm_cart.Get_coords(cart_rank)
    root = comm_cart.Get_cart_rank((0, 0))

    # Чтение M, N на корневом процессе тора (0, 0) и рассылка по comm_cart
    if cart_rank == root:
        with open(DATA_DIR / "in.dat", "r", encoding="utf-8") as f:
            M_arr = np.array([int(f.readline())], dtype=np.int32)
            N_arr = np.array([int(f.readline())], dtype=np.int32)
    else:
        M_arr = np.zeros(1, dtype=np.int32)
        N_arr = np.zeros(1, dtype=np.int32)

    comm_cart.Bcast([M_arr, 1, MPI.INT], root=root)
    comm_cart.Bcast([N_arr, 1, MPI.INT], root=root)
    M, N = int(M_arr[0]), int(N_arr[0])

    rcounts_M, displs_M = auxiliary_arrays_determination(M, num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, num_col)
    M_part = int(rcounts_M[row_id])
    N_part = int(rcounts_N[col_id])

    # Распределение блоков A и вектора b (только в столбец col_id == 0) через comm_cart
    if cart_rank == root:
        A = np.loadtxt(DATA_DIR / "AData.dat", dtype=np.float64).reshape((M, N))
        b = np.loadtxt(DATA_DIR / "bData.dat", dtype=np.float64)

        A_part = np.ascontiguousarray(A[0:rcounts_M[0], 0:rcounts_N[0]])
        b_part = np.ascontiguousarray(b[0:rcounts_M[0]])

        for r in range(num_row):
            r0, r1 = int(displs_M[r]), int(displs_M[r] + rcounts_M[r])
            for c in range(num_col):
                if r == 0 and c == 0:
                    continue
                c0, c1 = int(displs_N[c]), int(displs_N[c] + rcounts_N[c])
                dest = comm_cart.Get_cart_rank((r, c))
                block = np.ascontiguousarray(A[r0:r1, c0:c1])
                comm_cart.Send([block, block.size, MPI.DOUBLE], dest=dest, tag=100)
                if c == 0:
                    b_blk = np.ascontiguousarray(b[r0:r1])
                    comm_cart.Send([b_blk, b_blk.size, MPI.DOUBLE], dest=dest, tag=101)
    else:
        A = None
        b = None
        A_part = np.empty((M_part, N_part), dtype=np.float64)
        comm_cart.Recv([A_part, M_part * N_part, MPI.DOUBLE], source=root, tag=100)
        if col_id == 0:
            b_part = np.empty(M_part, dtype=np.float64)
            comm_cart.Recv([b_part, M_part, MPI.DOUBLE], source=root, tag=101)
        else:
            b_part = None

    x_part = np.zeros(N_part, dtype=np.float64)

    comm_cart.Barrier()
    t0 = MPI.Wtime()
    x_part, iters, t_h, t_v, t_s = conjugate_gradient_method_cart(
        comm_cart, A_part, b_part, x_part, M_part, N_part, N, num_row, num_col, eps=1e-10
    )
    comm_cart.Barrier()
    t_kernel = MPI.Wtime() - t0

    # Сбор решения x с первой строки (row_id == 0) на процесс (0, 0)
    if cart_rank == root:
        x_sol = np.empty(N, dtype=np.float64)
        x_sol[0:rcounts_N[0]] = x_part
        for c in range(1, num_col):
            src = comm_cart.Get_cart_rank((0, c))
            c0, c1 = int(displs_N[c]), int(displs_N[c] + rcounts_N[c])
            comm_cart.Recv([x_sol[c0:c1], int(rcounts_N[c]), MPI.DOUBLE], source=src, tag=200)

        x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
        rel_err = float(np.linalg.norm(x_sol - x_ref) / np.linalg.norm(x_ref))
        np.savetxt(DATA_DIR / "Results_cg_cart.dat", x_sol, fmt="%.8f")
        print(
            f"[CG Cart Torus | Grid {num_row}x{num_col} (p={numprocs})] A=({M}x{N}) | "
            f"iters={iters} | time={t_kernel:.6f}s (H={t_h:.4f}, V={t_v:.4f}, S={t_s:.4f}) | rel_err={rel_err:.2e}"
        )
    elif row_id == 0:
        comm_cart.Send([x_part, N_part, MPI.DOUBLE], dest=root, tag=200)

    comm_cart.Free()


if __name__ == "__main__":
    main()