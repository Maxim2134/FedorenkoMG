import sys
from pathlib import Path
import numpy as np
from mpi4py import MPI
from matvec_2d import auxiliary_arrays_determination, distribute_matrix_2d

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def conjugate_gradient_method_2d(
    comm_row, comm_col, A_part, b_part, x_part, M_part, N_part, N, eps=1e-10, max_iters=None
):
    """2D-реализация МСГ без Allgatherv полных векторов длины N или M."""
    row_id = comm_col.Get_rank()
    col_id = comm_row.Get_rank()
    if max_iters is None:
        max_iters = N

    p_part = np.zeros(N_part, dtype=np.float64)
    ap_part = np.empty(M_part, dtype=np.float64)
    r_part = np.zeros(N_part, dtype=np.float64) if row_id == 0 else None
    q_part = np.zeros(N_part, dtype=np.float64) if row_id == 0 else None

    local_dot = np.zeros(1, dtype=np.float64)
    global_dot = np.zeros(1, dtype=np.float64)
    stop_flag = np.zeros(1, dtype=np.int32)
    pq_prev = 0.0

    s = 1
    while s <= max_iters:
        if s == 1:
            # 1) r = A.T @ (A @ x - b) без сбора полных векторов
            comm_col.Bcast([x_part, N_part, MPI.DOUBLE], root=0)
            ax_temp = np.dot(A_part, x_part)
            comm_row.Reduce(
                [ax_temp, M_part, MPI.DOUBLE],
                [ap_part, M_part, MPI.DOUBLE] if col_id == 0 else None,
                op=MPI.SUM,
                root=0,
            )
            if col_id == 0:
                ap_part -= b_part
            comm_row.Bcast([ap_part, M_part, MPI.DOUBLE], root=0)
            r_temp = np.dot(A_part.T, ap_part)
            comm_col.Reduce(
                [r_temp, N_part, MPI.DOUBLE],
                [r_part, N_part, MPI.DOUBLE] if row_id == 0 else None,
                op=MPI.SUM,
                root=0,
            )
        else:
            if row_id == 0:
                r_part -= q_part / pq_prev

        # 2) Вычисляем (r, r) только в первой строке сетки и проверяем остановку
        if row_id == 0:
            local_dot[0] = np.dot(r_part, r_part)
            comm_row.Allreduce([local_dot, 1, MPI.DOUBLE], [global_dot, 1, MPI.DOUBLE], op=MPI.SUM)
            rr = float(global_dot[0])
            stop_flag[0] = 1 if (np.sqrt(rr) < eps or abs(rr) < 1e-30) else 0
        comm_col.Bcast([stop_flag, 1, MPI.INT], root=0)
        if stop_flag[0] == 1:
            break

        if row_id == 0:
            p_part += r_part / rr

        # 3) q = A.T @ (A @ p) через скоординированные Bcast/Reduce по строкам и столбцам
        comm_col.Bcast([p_part, N_part, MPI.DOUBLE], root=0)
        ap_temp = np.dot(A_part, p_part)
        comm_row.Reduce(
            [ap_temp, M_part, MPI.DOUBLE],
            [ap_part, M_part, MPI.DOUBLE] if col_id == 0 else None,
            op=MPI.SUM,
            root=0,
        )
        comm_row.Bcast([ap_part, M_part, MPI.DOUBLE], root=0)
        q_temp = np.dot(A_part.T, ap_part)
        comm_col.Reduce(
            [q_temp, N_part, MPI.DOUBLE],
            [q_part, N_part, MPI.DOUBLE] if row_id == 0 else None,
            op=MPI.SUM,
            root=0,
        )

        # 4) Вычисляем (p, q) только в первой строке сетки и обновляем x_part
        if row_id == 0:
            local_dot[0] = np.dot(p_part, q_part)
            comm_row.Allreduce([local_dot, 1, MPI.DOUBLE], [global_dot, 1, MPI.DOUBLE], op=MPI.SUM)
            pq_prev = float(global_dot[0])
            stop_flag[0] = 1 if abs(pq_prev) < 1e-30 else 0
        comm_col.Bcast([stop_flag, 1, MPI.INT], root=0)
        if stop_flag[0] == 1:
            break

        if row_id == 0:
            x_part -= p_part / pq_prev

        s += 1

    return x_part, s - 1


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    grid_dim = int(np.sqrt(numprocs))
    if grid_dim * grid_dim != numprocs:
        if rank == 0:
            print(f"Ошибка: numprocs={numprocs} не является квадратом натурального числа (нужно 1, 4, 9, 16, ...).")
        comm.Abort(1)
        sys.exit(1)

    num_row = num_col = grid_dim
    comm_col = comm.Split(color=rank % num_col, key=rank)
    comm_row = comm.Split(color=rank // num_col, key=rank)
    row_id = comm_col.Get_rank()
    col_id = comm_row.Get_rank()

    if rank == 0:
        with open(DATA_DIR / "in.dat", "r", encoding="utf-8") as f:
            M_arr = np.array([int(f.readline())], dtype=np.int32)
            N_arr = np.array([int(f.readline())], dtype=np.int32)
    else:
        M_arr = np.zeros(1, dtype=np.int32)
        N_arr = np.zeros(1, dtype=np.int32)

    comm.Bcast([M_arr, 1, MPI.INT], root=0)
    comm.Bcast([N_arr, 1, MPI.INT], root=0)
    M, N = int(M_arr[0]), int(N_arr[0])

    if rank == 0:
        rcounts_M, displs_M = auxiliary_arrays_determination(M, num_row)
        rcounts_N, displs_N = auxiliary_arrays_determination(N, num_col)
    else:
        rcounts_M = displs_M = rcounts_N = displs_N = None

    N_part_arr = np.zeros(1, dtype=np.int32)
    if row_id == 0:
        comm_row.Scatter([rcounts_N, 1, MPI.INT] if rank == 0 else None, [N_part_arr, 1, MPI.INT], root=0)
    comm_col.Bcast([N_part_arr, 1, MPI.INT], root=0)
    N_part = int(N_part_arr[0])

    M_part_arr = np.zeros(1, dtype=np.int32)
    if col_id == 0:
        comm_col.Scatter([rcounts_M, 1, MPI.INT] if rank == 0 else None, [M_part_arr, 1, MPI.INT], root=0)
    comm_row.Bcast([M_part_arr, 1, MPI.INT], root=0)
    M_part = int(M_part_arr[0])

    if rank == 0:
        A = np.loadtxt(DATA_DIR / "AData.dat", dtype=np.float64).reshape((M, N))
        b = np.loadtxt(DATA_DIR / "bData.dat", dtype=np.float64)
    else:
        A = None
        b = None

    A_part = distribute_matrix_2d(
        comm, A, M_part, N_part, num_row, num_col, rcounts_M, displs_M, rcounts_N, displs_N
    )

    # Вектор b нужен только в первом столбце сетки (col_id == 0)
    b_part = np.empty(M_part, dtype=np.float64) if col_id == 0 else None
    if col_id == 0:
        comm_col.Scatterv(
            [b, rcounts_M, displs_M, MPI.DOUBLE] if rank == 0 else None,
            [b_part, M_part, MPI.DOUBLE],
            root=0,
        )

    x_part = np.zeros(N_part, dtype=np.float64)

    comm.Barrier()
    t0 = MPI.Wtime()
    x_part, iters = conjugate_gradient_method_2d(
        comm_row, comm_col, A_part, b_part, x_part, M_part, N_part, N, eps=1e-10
    )
    comm.Barrier()
    t_kernel = MPI.Wtime() - t0

    # Сбор решения x с первой строки сетки на процесс 0
    x_sol = np.empty(N, dtype=np.float64) if rank == 0 else None
    if row_id == 0:
        comm_row.Gatherv(
            [x_part, N_part, MPI.DOUBLE],
            [x_sol, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None,
            root=0,
        )

    if rank == 0:
        x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
        rel_err = float(np.linalg.norm(x_sol - x_ref) / np.linalg.norm(x_ref))
        np.savetxt(DATA_DIR / "Results_cg_2d.dat", x_sol, fmt="%.8f")
        print(f"[CG 2D | Grid {num_row}x{num_col} (p={numprocs})] A=({M}x{N}) | iters={iters} | time={t_kernel:.6f}s | rel_err={rel_err:.2e}")

    comm_row.Free()
    comm_col.Free()


if __name__ == "__main__":
    main()