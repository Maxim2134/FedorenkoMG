from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# 1. Чтение и рассылка размеров M и N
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

if M_val % size != 0:
    if rank == 0:
        print(f'Ошибка: M={M_val} не делится нацело на size={size}')
    MPI.Finalize()
    exit(1)

local_M = M_val // size

# 2. Чтение матрицы A и вектора x на процессе 0
if rank == 0:
    A = np.loadtxt('AData.dat', dtype=np.float64).reshape((M_val, N_val))
    x = np.loadtxt('xData.dat', dtype=np.float64)
else:
    A = None
    x = np.empty(N_val, dtype=np.float64)

comm.Barrier()
start_time = MPI.Wtime()

# 3. Распределение блоков матрицы A через Send/Recv
if rank == 0:
    A_part = A[0:local_M, :].copy()
    for k in range(1, size):
        block = np.ascontiguousarray(A[k * local_M : (k + 1) * local_M, :])
        comm.Send([block, local_M * N_val, MPI.DOUBLE], dest=k, tag=0)
else:
    A_part = np.empty((local_M, N_val), dtype=np.float64)
    comm.Recv([A_part, local_M * N_val, MPI.DOUBLE], source=0, tag=0)

# 4. Рассылка вектора x всем процессам
comm.Bcast([x, N_val, MPI.DOUBLE], root=0)

# 5. Локальное умножение
b_part = np.dot(A_part, x)

# 6. Сбор результата на процессе 0 через Send/Recv
if rank == 0:
    b = np.empty(M_val, dtype=np.float64)
    b[0:local_M] = b_part
    for k in range(1, size):
        comm.Recv([b[k * local_M : (k + 1) * local_M], local_M, MPI.DOUBLE], source=k, tag=1)
else:
    comm.Send([b_part, local_M, MPI.DOUBLE], dest=0, tag=1)

elapsed = MPI.Wtime() - start_time

if rank == 0:
    np.savetxt('Results_parallel.dat', b, fmt='%.6f')
    # Проверка совпадения с эталоном
    b_check = np.dot(A, x)
    max_err = np.max(np.abs(b - b_check))
    print(f'[Send/Recv] Процессов: {size} | Время: {elapsed:.6f} сек | Макс. ошибка: {max_err:.2e}')