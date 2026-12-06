import time
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# 1. Чтение и рассылка размеров M и N
if rank == 0:
    with open('data/in.dat', 'r') as f:
        M = np.array(int(f.readline()), dtype=np.int32)
        N = np.array(int(f.readline()), dtype=np.int32)
else:
    M = np.array(0, dtype=np.int32)
    N = np.array(0, dtype=np.int32)

comm.Bcast([M, 1, MPI.INT], root=0)
comm.Bcast([N, 1, MPI.INT], root=0)

M_val, N_val = int(M), int(N)

# 2. Расчёт rcounts и displs для строк M
if rank == 0:
    ave, res = divmod(M_val, size)
    rcounts = np.array([ave + 1 if i < res else ave for i in range(size)], dtype=np.int32)
    displs = np.zeros(size, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
else:
    rcounts = None
    displs = None

local_M = np.array(0, dtype=np.int32)
comm.Scatter([rcounts, 1, MPI.INT], [local_M, 1, MPI.INT], root=0)
local_M_val = int(local_M)

# 3. Чтение A и x на процессе 0
if rank == 0:
    A = np.loadtxt('data/AData.dat', dtype=np.float64).reshape((M_val, N_val))
    x = np.loadtxt('data/xData.dat', dtype=np.float64)
    sendcounts_A = rcounts * N_val
    displs_A = displs * N_val
else:
    A = None
    x = None
    sendcounts_A = None
    displs_A = None

A_part = np.empty((local_M_val, N_val), dtype=np.float64)
x_part = np.empty(local_M_val, dtype=np.float64)

# 4. Параллельное выполнение
comm.Barrier()
t_start = MPI.Wtime()

comm.Scatterv([A, sendcounts_A, displs_A, MPI.DOUBLE],
              [A_part, local_M_val * N_val, MPI.DOUBLE], root=0)
comm.Scatterv([x, rcounts, displs, MPI.DOUBLE],
              [x_part, local_M_val, MPI.DOUBLE], root=0)

b_temp = np.dot(A_part.T, x_part)

b = np.empty(N_val, dtype=np.float64) if rank == 0 else None
comm.Reduce([b_temp, N_val, MPI.DOUBLE],
            [b, N_val, MPI.DOUBLE], op=MPI.SUM, root=0)

t_parallel = MPI.Wtime() - t_start

# 5. Верификация и сохранение результата
if rank == 0:
    t_seq_start = time.perf_counter()
    b_seq = np.dot(A.T, x)
    t_seq = time.perf_counter() - t_seq_start

    max_err = np.max(np.abs(b - b_seq))
    np.savetxt('data/Results_transpose.dat', b, fmt='%.6f')

    print(f'[Part 2 | Procs: {size}] A=({M_val}x{N_val})')
    print(f'  Sequential : {t_seq:.6f} sec')
    print(f'  Parallel   : {t_parallel:.6f} sec | max_err = {max_err:.2e}')