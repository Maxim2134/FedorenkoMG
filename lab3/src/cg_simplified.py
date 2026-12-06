from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def auxiliary_arrays_determination(length, numprocs):
    ave, res = divmod(length, numprocs)
    rcounts = np.array([ave + 1 if k < res else ave for k in range(numprocs)], dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
    return rcounts, displs

    ave, res = divmod(length, numprocs - 1)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.empty(numprocs, dtype=np.int32)
    rcounts[0] = 0
    displs[0] = 0
    for k in range(1, numprocs):
        rcounts[k] = ave + 1 if k <= res else ave
        displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs


def cg_simplified(A_part, b_part, x, N, eps=1e-10):
    """Упрощённая параллельная версия МСГ (по мотивам программы 3-2)."""
    r = np.zeros(N, dtype=np.float64)
    p = np.zeros(N, dtype=np.float64)
    q = np.zeros(N, dtype=np.float64)

    s = 1
    while s <= N:
        if s == 1:
            diff = np.dot(A_part, x) - b_part
            r_temp = np.dot(A_part.T, diff)
            comm.Allreduce([r_temp, N, MPI.DOUBLE],
                           [r, N, MPI.DOUBLE], op=MPI.SUM)
        else:
            pq = np.dot(p, q)
            if abs(pq) < 1e-30:
                break
            r = r - q / pq

        if np.linalg.norm(r) < eps:
            break

        rr = np.dot(r, r)
        if abs(rr) < 1e-30:
            break
        p = p + r / rr

        ap_local = np.dot(A_part, p)
        q_temp = np.dot(A_part.T, ap_local)
        comm.Allreduce([q_temp, N, MPI.DOUBLE],
                       [q, N, MPI.DOUBLE], op=MPI.SUM)

        pq = np.dot(p, q)
        if abs(pq) < 1e-30:
            break
        x = x - p / pq

        s += 1

    return x


# 1. Чтение N и M на процессе 0 и рассылка N
if rank == 0:
    with open('data/in.dat', 'r') as f:
        N_arr = np.array(int(f.readline()), dtype=np.int32)
        M_arr = np.array(int(f.readline()), dtype=np.int32)
else:
    N_arr = np.array(0, dtype=np.int32)
    M_arr = None

comm.Bcast([N_arr, 1, MPI.INT], root=0)
N = int(N_arr)
M = int(M_arr) if rank == 0 else None

# 2. Разбиение строк M
if rank == 0:
    rcounts_M, displs_M = auxiliary_arrays_determination(M, size)
else:
    rcounts_M, displs_M = None, None

M_part_arr = np.array(0, dtype=np.int32)
comm.Scatter([rcounts_M, 1, MPI.INT], [M_part_arr, 1, MPI.INT], root=0)
M_part = int(M_part_arr)

# 3. Распределение A и b
if rank == 0:
    A = np.loadtxt('data/AData.dat', dtype=np.float64).reshape((M, N))
    b = np.loadtxt('data/bData.dat', dtype=np.float64)
    sendcounts_A = rcounts_M * N
    displs_A = displs_M * N
else:
    A = None
    b = None
    sendcounts_A = None
    displs_A = None

A_part = np.empty((M_part, N), dtype=np.float64)
b_part = np.empty(M_part, dtype=np.float64)

comm.Scatterv([A, sendcounts_A, displs_A, MPI.DOUBLE],
              [A_part, M_part * N, MPI.DOUBLE], root=0)
comm.Scatterv([b, rcounts_M, displs_M, MPI.DOUBLE],
              [b_part, M_part, MPI.DOUBLE], root=0)

# 4. Начальное приближение x = 0 на всех процессах
x = np.zeros(N, dtype=np.float64)

# 5. Замер времени только вычислительного ядра
comm.Barrier()
t_start = MPI.Wtime()

x = cg_simplified(A_part, b_part, x, N)

comm.Barrier()
t_kernel = MPI.Wtime() - t_start

# 6. Верификация на процессе 0
if rank == 0:
    x_numpy = np.linalg.lstsq(A, b, rcond=None)[0]
    diff_norm = np.linalg.norm(x - x_numpy) / np.linalg.norm(x_numpy)
    np.savetxt('data/x_cg_simplified.dat', x, fmt='%.8f')
    print(f'[CG Simplified | Procs: {size}] Kernel time: {t_kernel:.6f} sec | Rel diff vs lstsq: {diff_norm:.2e}')