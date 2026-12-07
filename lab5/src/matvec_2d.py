import sys
from pathlib import Path
import numpy as np
from mpi4py import MPI

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def auxiliary_arrays_determination(length, num):
    """Возвращает rcounts и displs для деления массива длины length на num частей."""
    ave, res = divmod(length, num)
    rcounts = np.array([ave + 1 if k < res else ave for k in range(num)], dtype=np.int32)
    displs = np.zeros(num, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
    return rcounts, displs


def distribute_matrix_2d(comm, A, M_part, N_part, num_row, num_col, rcounts_M, displs_M, rcounts_N, displs_N):
    """Распределение блоков матрицы A из процесса 0 с помощью временных групп и коммуникаторов."""
    rank = comm.Get_rank()
    row_id = rank // num_col

    group = comm.Get_group()
    A_part = np.empty((M_part, N_part), dtype=np.float64)

    for m in range(num_row):
        if m == 0:
            ranges = [(0, num_col - 1, 1)]
        else:
            ranges = [(0, 0, 1), (m * num_col, (m + 1) * num_col - 1, 1)]

        group_temp = group.Range_incl(ranges)
        comm_temp = comm.Create(group_temp)

        if comm_temp != MPI.COMM_NULL:
            if rank == 0:
                r0, r1 = int(displs_M[m]), int(displs_M[m] + rcounts_M[m])
                blocks = [
                    np.ascontiguousarray(A[r0:r1, int(displs_N[c]):int(displs_N[c] + rcounts_N[c])]).ravel()
                    for c in range(num_col)
                ]
                sendbuf = np.concatenate(blocks)
                block_counts = [int(rcounts_M[m] * rcounts_N[c]) for c in range(num_col)]
                if m == 0:
                    sendcounts = np.array(block_counts, dtype=np.int32)
                else:
                    sendcounts = np.array([0] + block_counts, dtype=np.int32)
                senddispls = np.zeros(len(sendcounts), dtype=np.int32)
                senddispls[1:] = np.cumsum(sendcounts[:-1])
                send_spec = [sendbuf, sendcounts, senddispls, MPI.DOUBLE]
            else:
                send_spec = None

            if row_id == m:
                recv_spec = [A_part, M_part * N_part, MPI.DOUBLE]
            else:
                recv_spec = [np.empty(0, dtype=np.float64), 0, MPI.DOUBLE]

            comm_temp.Scatterv(send_spec, recv_spec, root=0)
            comm_temp.Free()

        group_temp.Free()

    group.Free()
    return A_part


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    # Этап 1.1: проверка, что numprocs — квадрат натурального числа
    grid_dim = int(np.sqrt(numprocs))
    if grid_dim * grid_dim != numprocs:
        if rank == 0:
            print(f"Ошибка: numprocs={numprocs} не является квадратом натурального числа (нужно 1, 4, 9, 16, ...).")
        comm.Abort(1)
        sys.exit(1)

    num_row = num_col = grid_dim

    # Этап 1.2: создание коммуникаторов строк и столбцов
    comm_col = comm.Split(color=rank % num_col, key=rank)
    comm_row = comm.Split(color=rank // num_col, key=rank)

    row_id = comm_col.Get_rank()  # индекс строки сетки: 0 .. num_row - 1
    col_id = comm_row.Get_rank()  # индекс столбца сетки: 0 .. num_col - 1

    # Этап 1.3: чтение M, N и распределение размеров блоков M_part, N_part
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

    # Этап 1.4: чтение и распределение A и x
    if rank == 0:
        A = np.loadtxt(DATA_DIR / "AData.dat", dtype=np.float64).reshape((M, N))
        x = np.loadtxt(DATA_DIR / "xData.dat", dtype=np.float64)
    else:
        A = None
        x = None

    A_part = distribute_matrix_2d(
        comm, A, M_part, N_part, num_row, num_col, rcounts_M, displs_M, rcounts_N, displs_N
    )

    x_part = np.empty(N_part, dtype=np.float64)
    if row_id == 0:
        comm_row.Scatterv(
            [x, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None,
            [x_part, N_part, MPI.DOUBLE],
            root=0,
        )
    comm_col.Bcast([x_part, N_part, MPI.DOUBLE], root=0)

    # Этап 1.5: локальное умножение, Reduce вдоль строк и Gatherv вдоль 0-го столбца
    comm.Barrier()
    t0 = MPI.Wtime()

    b_part_temp = np.dot(A_part, x_part)
    b_part = np.empty(M_part, dtype=np.float64) if col_id == 0 else None
    comm_row.Reduce(
        [b_part_temp, M_part, MPI.DOUBLE],
        [b_part, M_part, MPI.DOUBLE] if col_id == 0 else None,
        op=MPI.SUM,
        root=0,
    )

    b_sol = np.empty(M, dtype=np.float64) if rank == 0 else None
    if col_id == 0:
        comm_col.Gatherv(
            [b_part, M_part, MPI.DOUBLE],
            [b_sol, rcounts_M, displs_M, MPI.DOUBLE] if rank == 0 else None,
            root=0,
        )

    comm.Barrier()
    t_elapsed = MPI.Wtime() - t0

    if rank == 0:
        b_ref = np.dot(A, x)
        max_err = float(np.max(np.abs(b_sol - b_ref)))
        np.savetxt(DATA_DIR / "Results_matvec_2d.dat", b_sol, fmt="%.8f")
        print(f"[MatVec 2D | Grid {num_row}x{num_col} (p={numprocs})] A=({M}x{N}) | time={t_elapsed:.6f}s | max_err={max_err:.2e}")

    comm_row.Free()
    comm_col.Free()


if __name__ == "__main__":
    main()