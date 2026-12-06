from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def auxiliary_arrays_determination(length, numprocs):
    """Возвращает rcounts и displs для разбиения массива длины length между всеми процессами."""
    ave, res = divmod(length, numprocs)
    rcounts = np.array([ave + 1 if k < res else ave for k in range(numprocs)], dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
    return rcounts, displs


def cg_full(A_part, b_part, x_part, N, N_part, rcounts_N, displs_N, eps=1e-10):
    """Полная параллельная версия МСГ (по мотивам программы 3-1)."""
    x_full = np.empty(N, dtype=np.float64)
    p_full = np.empty(N, dtype=np.float64)
    r_part = np.zeros(N_part, dtype=np.float64)
    p_part = np.zeros(N_part, dtype=np.float64)
    q_part = np.zeros(N_part, dtype=np.float64)

    scalp = np.zeros(1, dtype=np.float64)
    scalp_temp = np.zeros(1, dtype=np.float64)

    s = 1
    while s <= N:
        if s == 1:
            comm.Allgatherv([x_part, N_part, MPI.DOUBLE],
                            [x_full, rcounts_N, displs_N, MPI.DOUBLE])
            diff = np.dot(A_part, x_full) - b_part
            r_temp = np.dot(A_part.T, diff)
            comm.Reduce_scatter(r_temp, r_part, recvcounts=rcounts_N, op=MPI.SUM)
        else:
            scalp_temp[0] = np.dot(p_part, q_part)
            comm.Allreduce([scalp_temp, 1, MPI.DOUBLE],
                           [scalp, 1, MPI.DOUBLE], op=MPI.SUM)
            if abs(scalp[0]) < 1e-30:
                break
            r_part = r_part - q_part / scalp[0]

        # Вычисляем (r, r) и проверяем раннюю остановку по норме невязки ||r|| < eps
        scalp_temp[0] = np.dot(r_part, r_part)
        comm.Allreduce([scalp_temp, 1, MPI.DOUBLE],
                       [scalp, 1, MPI.DOUBLE], op=MPI.SUM)
        if np.sqrt(scalp[0]) < eps or abs(scalp[0]) < 1e-30:
            break
        p_part = p_part + r_part / scalp[0]

        comm.Allgatherv([p_part, N_part, MPI.DOUBLE],
                        [p_full, rcounts_N, displs_N, MPI.DOUBLE])
        ap_local = np.dot(A_part, p_full)
        q_temp = np.dot(A_part.T, ap_local)
        comm.Reduce_scatter(q_temp, q_part, recvcounts=rcounts_N, op=MPI.SUM)

        scalp_temp[0] = np.dot(p_part, q_part)
        comm.Allreduce([scalp_temp, 1, MPI.DOUBLE],
                       [scalp, 1, MPI.DOUBLE], op=MPI.SUM)
        if abs(scalp[0]) < 1e-30:
            break
        x_part = x_part - p_part / scalp[0]

        s += 1

    return x_part, s - 1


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

# 2. Вспомогательные массивы rcounts и displs для M и N
if rank == 0:
    rcounts_M, displs_M = auxiliary_arrays_determination(M, size)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, size)
else:
    rcounts_M, displs_M = None, None
    rcounts_N = np.empty(size, dtype=np.int32)
    displs_N = np.empty(size, dtype=np.int32)

comm.Bcast([rcounts_N, size, MPI.INT], root=0)
comm.Bcast([displs_N, size, MPI.INT], root=0)

M_part_arr = np.array(0, dtype=np.int32)
comm.Scatter([rcounts_M, 1, MPI.INT], [M_part_arr, 1, MPI.INT], root=0)
M_part = int(M_part_arr)
N_part = int(rcounts_N[rank])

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

# 4. Инициализация начального приближения x = 0
x_init = np.zeros(N, dtype=np.float64) if rank == 0 else None
x_part = np.empty(N_part, dtype=np.float64)
comm.Scatterv([x_init, rcounts_N, displs_N, MPI.DOUBLE],
              [x_part, N_part, MPI.DOUBLE], root=0)

# 5. Замер времени только вычислительного ядра
comm.Barrier()
t_start = MPI.Wtime()

x_part, iters = cg_full(A_part, b_part, x_part, N, N_part, rcounts_N, displs_N)

comm.Barrier()
t_kernel = MPI.Wtime() - t_start

# 6. Сбор решения на процессе 0 и верификация
x_sol = np.empty(N, dtype=np.float64) if rank == 0 else None
comm.Gatherv([x_part, N_part, MPI.DOUBLE],
             [x_sol, rcounts_N, displs_N, MPI.DOUBLE], root=0)

if rank == 0:
    x_numpy = np.linalg.lstsq(A, b, rcond=None)[0]
    diff_norm = np.linalg.norm(x_sol - x_numpy) / np.linalg.norm(x_numpy)
    np.savetxt('data/x_cg_full.dat', x_sol, fmt='%.8f')
    print(f'[CG Full | Procs: {size}] Iters: {iters} | Kernel time: {t_kernel:.6f} sec | Rel diff vs lstsq: {diff_norm:.2e}')