from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# 1. Чтение и рассылка размеров
if rank == 0:
    with open('in.dat', 'r') as f:
        M = np.array(int(f.readline()), dtype=np.int32)
        N = np.array(int(f.readline()), dtype=np.int32)
else:
    M = np.array(0, dtype=np.int32)
    N = np.array(0, dtype=np.int32)

comm.Bcast([M, 1, MPI.INT], root=0)
comm.Bcast([N, 1, MPI.INT], root=0)

M_val, N_val = int(M), int(N)

# 2. Расчёт rcounts (строк на процесс) и displs (смещений)
if rank == 0:
    ave, res = divmod(M_val, size)
    rcounts = np.array([ave + 1 if i < res else ave for i in range(size)], dtype=np.int32)
    displs = np.zeros(size, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
else:
    rcounts = None
    displs = None

# Узнаём, сколько строк достанется текущему процессу
local_M = np.array(0, dtype=np.int32)
comm.Scatter([rcounts, 1, MPI.INT], [local_M, 1, MPI.INT], root=0)
local_M_val = int(local_M)

# 3. Чтение данных на процессе 0
if rank == 0:
    A = np.loadtxt('AData.dat', dtype=np.float64).reshape((M_val, N_val))
    x = np.loadtxt('xData.dat', dtype=np.float64)
    sendcounts_A = rcounts * N_val
    displs_A = displs * N_val
else:
    A = None
    x = np.empty(N_val, dtype=np.float64)
    sendcounts_A = None
    displs_A = None

A_part = np.empty((local_M_val, N_val), dtype=np.float64)

comm.Barrier()
start_time = MPI.Wtime()

# 4. Коллективная рассылка блоков матрицы A и вектора x
comm.Scatterv([A, sendcounts_A, displs_A, MPI.DOUBLE],
              [A_part, local_M_val * N_val, MPI.DOUBLE], root=0)
comm.Bcast([x, N_val, MPI.DOUBLE], root=0)

# 5. Локальное умножение
b_part = np.dot(A_part, x)

# 6. Коллективный сбор результата
b = np.empty(M_val, dtype=np.float64) if rank == 0 else None
comm.Gatherv([b_part, local_M_val, MPI.DOUBLE],
             [b, rcounts, displs, MPI.DOUBLE], root=0)

elapsed = MPI.Wtime() - start_time

if rank == 0:
    np.savetxt('Results_parallel.dat', b, fmt='%.6f')
    b_check = np.dot(A, x)
    max_err = np.max(np.abs(b - b_check))
    print(f'[Scatterv/Gatherv] Процессов: {size} | Время: {elapsed:.6f} сек | Макс. ошибка: {max_err:.2e}')