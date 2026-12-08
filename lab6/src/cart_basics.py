import sys
import numpy as np
from mpi4py import MPI


def main():
    comm = MPI.COMM_WORLD
    world_rank = comm.Get_rank()
    numprocs = comm.Get_size()

    # Этап 1.1: проверка, что numprocs — квадрат натурального числа
    grid_dim = int(np.sqrt(numprocs))
    if grid_dim * grid_dim != numprocs:
        if world_rank == 0:
            print(f"Ошибка: numprocs={numprocs} не является квадратом натурального числа (нужно 1, 4, 9, 16, ...).")
        comm.Abort(1)
        sys.exit(1)

    num_row = num_col = grid_dim

    # Создание 2D-декартовой топологии типа "тор"
    comm_cart = comm.Create_cart(dims=(num_row, num_col), periods=(True, True), reorder=True)
    cart_rank = comm_cart.Get_rank()
    row_id, col_id = comm_cart.Get_coords(cart_rank)

    # Этап 1.2: определение соседей по вертикали (0) и горизонтали (1)
    neighbour_up, neighbour_down = comm_cart.Shift(direction=0, disp=1)
    neighbour_left, neighbour_right = comm_cart.Shift(direction=1, disp=1)

    # Упорядоченный вывод информации о рангах и соседях
    for r in range(numprocs):
        if cart_rank == r:
            print(
                f"world_rank={world_rank:2d} -> cart_rank={cart_rank:2d} coords=({row_id},{col_id}) | "
                f"up={neighbour_up:2d}, down={neighbour_down:2d}, "
                f"left={neighbour_left:2d}, right={neighbour_right:2d}",
                flush=True,
            )
        comm_cart.Barrier()

    # Этап 1.3: кольцевой обмен через Sendrecv_replace
    # Уникальный массив на каждом процессе: [cart_rank + 1, (cart_rank + 1) * 10]
    a = np.array([cart_rank + 1, (cart_rank + 1) * 10], dtype=np.float64)

    # 1) Горизонтальное кольцо (передача правому соседу, приём от левого)
    row_sum = a.copy()
    buf = a.copy()
    for _ in range(num_col - 1):
        comm_cart.Sendrecv_replace(
            [buf, buf.size, MPI.DOUBLE],
            dest=neighbour_right, sendtag=10,
            source=neighbour_left, recvtag=10,
        )
        row_sum += buf

    # 2) Вертикальное кольцо по полученным строчным суммам -> полная сумма всех процессов тора
    total_sum = row_sum.copy()
    buf = row_sum.copy()
    for _ in range(num_row - 1):
        comm_cart.Sendrecv_replace(
            [buf, buf.size, MPI.DOUBLE],
            dest=neighbour_down, sendtag=20,
            source=neighbour_up, recvtag=20,
        )
        total_sum += buf

    # Эталонная сумма всех процессов: sum(1..numprocs) = numprocs*(numprocs+1)/2
    expected_base = numprocs * (numprocs + 1) / 2.0
    expected_total = np.array([expected_base, expected_base * 10.0], dtype=np.float64)
    ok = np.allclose(total_sum, expected_total)

    if cart_rank == 0:
        print(f"\n--- Результат кольцевого суммирования (тор {num_row}x{num_col}) ---", flush=True)
    comm_cart.Barrier()

    for r in range(numprocs):
        if cart_rank == r:
            print(
                f"cart_rank={cart_rank:2d} ({row_id},{col_id}) | "
                f"a={a} -> row_sum={row_sum} -> total_sum={total_sum} | ok={ok}",
                flush=True,
            )
        comm_cart.Barrier()

    comm_cart.Free()


if __name__ == "__main__":
    main()