import time
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

M = 1_000_000

# 1. Генерация данных и расчёт rcounts/displs на процессе 0
if rank == 0:
    a = np.arange(1, M + 1, dtype=np.float64)
    ave, res = divmod(M, size)
    rcounts = np.array([ave + 1 if i < res else ave for i in range(size)], dtype=np.int32)
    displs = np.zeros(size, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
else:
    a = None
    rcounts = None
    displs = None

# Узнаём размер локального блока
local_M = np.array(0, dtype=np.int32)
comm.Scatter([rcounts, 1, MPI.INT], [local_M, 1, MPI.INT], root=0)
local_M_val = int(local_M)

a_part = np.empty(local_M_val, dtype=np.float64)

# --- Вариант А: MPI.Reduce ---
comm.Barrier()
t_start_reduce = MPI.Wtime()

comm.Scatterv([a, rcounts, displs, MPI.DOUBLE],
              [a_part, local_M_val, MPI.DOUBLE], root=0)

local_dot = np.array(np.dot(a_part, a_part), dtype=np.float64)
global_dot_reduce = np.array(0.0, dtype=np.float64)

comm.Reduce([local_dot, 1, MPI.DOUBLE],
            [global_dot_reduce, 1, MPI.DOUBLE], op=MPI.SUM, root=0)

t_reduce = MPI.Wtime() - t_start_reduce

# --- Вариант Б: MPI.Allreduce ---
comm.Barrier()
t_start_allreduce = MPI.Wtime()

comm.Scatterv([a, rcounts, displs, MPI.DOUBLE],
              [a_part, local_M_val, MPI.DOUBLE], root=0)

local_dot_all = np.array(np.dot(a_part, a_part), dtype=np.float64)
global_dot_allreduce = np.array(0.0, dtype=np.float64)

comm.Allreduce([local_dot_all, 1, MPI.DOUBLE],
               [global_dot_allreduce, 1, MPI.DOUBLE], op=MPI.SUM)

t_allreduce = MPI.Wtime() - t_start_allreduce

# --- Верификация и вывод на процессе 0 ---
if rank == 0:
    t_seq_start = time.perf_counter()
    seq_dot = np.dot(a, a)
    t_seq = time.perf_counter() - t_seq_start

    err_reduce = abs(global_dot_reduce - seq_dot) / seq_dot
    err_allreduce = abs(global_dot_allreduce - seq_dot) / seq_dot

    print(f'[Part 1 | Procs: {size}] M={M}')
    print(f'  Sequential : {t_seq:.6f} sec | result = {seq_dot:.6e}')
    print(f'  Reduce     : {t_reduce:.6f} sec | rel_err = {err_reduce:.2e}')
    print(f'  Allreduce  : {t_allreduce:.6f} sec | rel_err = {err_allreduce:.2e}')