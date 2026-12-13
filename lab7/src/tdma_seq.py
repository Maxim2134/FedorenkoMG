import time
import numpy as np
from tridiag_utils import generate_tridiagonal, build_dense_matrix, relative_residual


def tdma_solve_basic(a, b, c, d):
    """Этап 1.1: Базовый последовательный метод прогонки (коэффициенты alpha, beta)."""
    n = len(b)
    if n == 1:
        return np.array([d[0] / b[0]], dtype=np.float64)

    alpha = np.empty(n, dtype=np.float64)
    beta = np.empty(n, dtype=np.float64)
    x = np.empty(n, dtype=np.float64)

    # Прямой ход
    alpha[0] = -c[0] / b[0]
    beta[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] + a[i] * alpha[i - 1]
        alpha[i] = -c[i] / denom
        beta[i] = (d[i] - a[i] * beta[i - 1]) / denom

    # Обратный ход
    x[n - 1] = beta[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = alpha[i] * x[i + 1] + beta[i]

    return x


def tdma_solve_optimized(a, b, c, d):
    """
    Этап 1.2: Оптимизированный последовательный метод прогонки:
    - 1 деление на шаг вместо 2 (вычисление inv = 1.0 / denom);
    - один вспомогательный массив c_prime вместо двух (alpha и beta);
    - работа со скалярными float Python без накладных расходов индексации NumPy.
    """
    n = len(b)
    if n == 1:
        return np.array([float(d[0] / b[0])], dtype=np.float64)

    a_l = a.tolist()
    b_l = b.tolist()
    c_l = c.tolist()
    d_l = d.tolist()

    c_prime = [0.0] * n
    x = [0.0] * n

    inv = 1.0 / b_l[0]
    c_prime[0] = c_l[0] * inv
    x[0] = d_l[0] * inv

    # Прямой ход
    for i in range(1, n - 1):
        ai = a_l[i]
        inv = 1.0 / (b_l[i] - ai * c_prime[i - 1])
        c_prime[i] = c_l[i] * inv
        x[i] = (d_l[i] - ai * x[i - 1]) * inv

    ai = a_l[n - 1]
    x[n - 1] = (d_l[n - 1] - ai * x[n - 2]) / (b_l[n - 1] - ai * c_prime[n - 2])

    # Обратный ход
    for i in range(n - 2, -1, -1):
        x[i] -= c_prime[i] * x[i + 1]

    return np.array(x, dtype=np.float64)


def main():
    print("=== Верификация и замеры последовательного метода прогонки ===")
    for n in (100, 1000, 10_000, 100_000, 500_000):
        a, b, c, d, x_true = generate_tridiagonal(n, seed=42)

        t0 = time.perf_counter()
        x_basic = tdma_solve_basic(a, b, c, d)
        t_basic = time.perf_counter() - t0

        t0 = time.perf_counter()
        x_opt = tdma_solve_optimized(a, b, c, d)
        t_opt = time.perf_counter() - t0

        err_basic = float(np.linalg.norm(x_basic - x_true) / np.linalg.norm(x_true))
        err_opt = float(np.linalg.norm(x_opt - x_true) / np.linalg.norm(x_true))
        res_opt = relative_residual(a, b, c, d, x_opt)

        solve_info = ""
        if n <= 1000:
            A_dense = build_dense_matrix(a, b, c)
            x_np = np.linalg.solve(A_dense, d)
            diff_np = float(np.linalg.norm(x_opt - x_np) / np.linalg.norm(x_np))
            solve_info = f" | vs np.linalg.solve={diff_np:.2e}"

        print(
            f"N={n:7d} | basic={t_basic:.6f}s (err={err_basic:.2e}) | "
            f"opt={t_opt:.6f}s (err={err_opt:.2e}, res={res_opt:.2e}) | "
            f"speedup_opt={t_basic / t_opt:.2f}x{solve_info}"
        )


if __name__ == "__main__":
    main()