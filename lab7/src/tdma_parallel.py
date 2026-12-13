import sys
import numpy as np
from mpi4py import MPI
from tridiag_utils import generate_tridiagonal, relative_residual, auxiliary_arrays_determination
from tdma_seq import tdma_solve_optimized


def distribute_tridiag(comm, a, b, c, d, n):
    """Этап 2.1: Равномерное распределение векторов (a, b, c, d) между процессами."""
    rank = comm.Get_rank()
    size = comm.Get_size()

    rcounts, displs = auxiliary_arrays_determination(n, size)
    m = int(rcounts[rank])

    if size == 1:
        return a.copy(), b.copy(), c.copy(), d.copy(), rcounts, displs

    a_loc = np.empty(m, dtype=np.float64)
    b_loc = np.empty(m, dtype=np.float64)
    c_loc = np.empty(m, dtype=np.float64)
    d_loc = np.empty(m, dtype=np.float64)

    comm.Scatterv([a, rcounts, displs, MPI.DOUBLE] if rank == 0 else None, [a_loc, m, MPI.DOUBLE], root=0)
    comm.Scatterv([b, rcounts, displs, MPI.DOUBLE] if rank == 0 else None, [b_loc, m, MPI.DOUBLE], root=0)
    comm.Scatterv([c, rcounts, displs, MPI.DOUBLE] if rank == 0 else None, [c_loc, m, MPI.DOUBLE], root=0)
    comm.Scatterv([d, rcounts, displs, MPI.DOUBLE] if rank == 0 else None, [d_loc, m, MPI.DOUBLE], root=0)
    return a_loc, b_loc, c_loc, d_loc, rcounts, displs


def tdma_parallel_kernel(comm, a_loc, b_loc, c_loc, d_loc):
    """
    Этапы 2.2 - 2.4: Вычислительное ядро параллельного метода прогонки
    (данные уже распределены по процессам).
    Возвращает (x_loc, t_comm, t_reduced).
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    m = len(b_loc)

    if size == 1:
        return tdma_solve_optimized(a_loc, b_loc, c_loc, d_loc), 0.0, 0.0

    if m < 2:
        if rank == 0:
            print(f"Ошибка: на процесс приходится m={m} < 2 уравнений (нужно N >= 2 * size).")
        comm.Abort(1)
        sys.exit(1)

    a = a_loc.tolist()
    b = b_loc.tolist()
    c = c_loc.tolist()
    d = d_loc.tolist()

    # Столбцы связи: u[i] при x_{prev} = x_{m-1}^{(r-1)}, w[i] при x_{m-1}^{(r)}
    u = [0.0] * (m - 1)
    w = [0.0] * (m - 1)
    u[0] = a[0]
    w[m - 2] = c[m - 2]

    # Этап 2.2.1: Параллельный прямой ход (обнуление нижней диагонали a[1..m-2])
    for i in range(1, m - 1):
        factor = a[i] / b[i - 1]
        b[i] -= factor * c[i - 1]
        d[i] -= factor * d[i - 1]
        u[i] -= factor * u[i - 1]

    # Этап 2.2.2: Параллельный обратный ход (обнуление верхней диагонали c[0..m-3])
    for i in range(m - 3, -1, -1):
        factor = c[i] / b[i + 1]
        d[i] -= factor * d[i + 1]
        u[i] -= factor * u[i + 1]
        w[i] -= factor * w[i + 1]

    # Исключение x_{m-2} из граничного уравнения (m-1)
    f_last = a[m - 1] / b[m - 2]
    A_r = -f_last * u[m - 2]
    B_r = b[m - 1] - f_last * w[m - 2]
    C_r = 0.0
    D_r = d[m - 1] - f_last * d[m - 2]

    # Этап 2.3: Обмен граничными уравнениями с соседями через Sendrecv (без deadlock)
    t_c0 = MPI.Wtime()
    send_row0 = np.array([u[0], b[0], w[0], d[0]], dtype=np.float64)
    recv_row0 = np.empty(4, dtype=np.float64)
    dest = rank - 1 if rank > 0 else MPI.PROC_NULL
    source = rank + 1 if rank < size - 1 else MPI.PROC_NULL

    comm.Sendrecv(
        [send_row0, 4, MPI.DOUBLE], dest=dest, sendtag=10,
        recvbuf=[recv_row0, 4, MPI.DOUBLE], source=source, recvtag=10,
    )

    if rank < size - 1:
        u_n, b_n, w_n, d_n = float(recv_row0[0]), float(recv_row0[1]), float(recv_row0[2]), float(recv_row0[3])
        alpha = c[m - 1] / b_n
        B_r -= alpha * u_n
        C_r = -alpha * w_n
        D_r -= alpha * d_n

    # Сбор редуцированной трёхдиагональной системы размера p x p на процессе 0
    local_red = np.array([A_r, B_r, C_r, D_r], dtype=np.float64)
    all_red = np.empty((size, 4), dtype=np.float64) if rank == 0 else None
    comm.Gather([local_red, 4, MPI.DOUBLE], [all_red, 4, MPI.DOUBLE] if rank == 0 else None, root=0)

    # Этап 2.4: Решение редуцированной системы на процессе 0 и рассылка (y_{r-1}, y_r)
    t_red0 = MPI.Wtime()
    if rank == 0:
        y = tdma_solve_optimized(all_red[:, 0], all_red[:, 1], all_red[:, 2], all_red[:, 3])
        iface_pairs = np.empty((size, 2), dtype=np.float64)
        iface_pairs[0, 0] = 0.0
        iface_pairs[0, 1] = y[0]
        for r in range(1, size):
            iface_pairs[r, 0] = y[r - 1]
            iface_pairs[r, 1] = y[r]
    else:
        iface_pairs = None
    t_reduced = MPI.Wtime() - t_red0

    my_iface = np.empty(2, dtype=np.float64)
    comm.Scatter([iface_pairs, 2, MPI.DOUBLE] if rank == 0 else None, [my_iface, 2, MPI.DOUBLE], root=0)
    t_comm = MPI.Wtime() - t_c0

    y_prev, y_curr = float(my_iface[0]), float(my_iface[1])

    # Финальное вычисление локальных неизвестных x_0 .. x_{m-1}
    x_list = [(d[i] - u[i] * y_prev - w[i] * y_curr) / b[i] for i in range(m - 1)]
    x_list.append(y_curr)
    x_loc = np.array(x_list, dtype=np.float64)

    return x_loc, t_comm, t_reduced


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        print(f"=== Верификация параллельного метода прогонки (procs={size}) ===", flush=True)

    for n in (100, 1000, 10_000):
        if rank == 0:
            a, b, c, d, x_true = generate_tridiagonal(n, seed=42)
            x_seq = tdma_solve_optimized(a, b, c, d)
        else:
            a = b = c = d = x_true = x_seq = None

        a_loc, b_loc, c_loc, d_loc, rcounts, displs = distribute_tridiag(comm, a, b, c, d, n)

        comm.Barrier()
        t0 = MPI.Wtime()
        x_loc, t_comm, _ = tdma_parallel_kernel(comm, a_loc, b_loc, c_loc, d_loc)
        comm.Barrier()
        t_kernel = MPI.Wtime() - t0

        x_par = np.empty(n, dtype=np.float64) if rank == 0 else None
        if size == 1:
            x_par = x_loc
        else:
            comm.Gatherv(
                [x_loc, int(rcounts[rank]), MPI.DOUBLE],
                [x_par, rcounts, displs, MPI.DOUBLE] if rank == 0 else None,
                root=0,
            )

        if rank == 0:
            diff_seq = float(np.linalg.norm(x_par - x_seq) / np.linalg.norm(x_seq))
            err_true = float(np.linalg.norm(x_par - x_true) / np.linalg.norm(x_true))
            res_par = relative_residual(a, b, c, d, x_par)
            print(
                f"[p={size:2d} | N={n:6d}] kernel={t_kernel:.6f}s (comm={t_comm:.6f}s) | "
                f"vs seq={diff_seq:.2e} | err_true={err_true:.2e} | res={res_par:.2e}",
                flush=True,
            )


if __name__ == "__main__":
    main()