import numpy as np


def tridiag_matvec(a, b, c, x):
    """Умножение трёхдиагональной матрицы (a, b, c) на вектор x за O(N)."""
    y = b * x
    y[1:] += a[1:] * x[:-1]
    y[:-1] += c[:-1] * x[1:]
    return y


def generate_tridiagonal(n, seed=42):
    """
    Генерирует СЛАУ Ax = d со строгим диагональным преобладанием.
    Соглашение индексации (длина всех векторов = n):
        a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i],  где a[0] = 0, c[n-1] = 0.
    """
    rng = np.random.default_rng(seed)
    a = -1.0 + 0.2 * rng.random(n)
    c = -1.0 + 0.2 * rng.random(n)
    a[0] = 0.0
    c[-1] = 0.0
    b = np.abs(a) + np.abs(c) + 2.0 + rng.random(n)

    x_true = np.sin(np.linspace(0.0, 4.0 * np.pi, n, dtype=np.float64))
    d = tridiag_matvec(a, b, c, x_true)
    return a, b, c, d, x_true


def build_dense_matrix(a, b, c):
    """Собирает плотную матрицу A (только для верификации через np.linalg.solve при малых N)."""
    return np.diag(b) + np.diag(a[1:], k=-1) + np.diag(c[:-1], k=1)


def relative_residual(a, b, c, d, x):
    """Относительная невязка ||Ax - d||_2 / ||d||_2 за O(N)."""
    r = tridiag_matvec(a, b, c, x) - d
    return float(np.linalg.norm(r) / np.linalg.norm(d))


def auxiliary_arrays_determination(length, numprocs):
    """Равномерное распределение length уравнений между numprocs процессами."""
    ave, res = divmod(length, numprocs)
    rcounts = np.array([ave + 1 if k < res else ave for k in range(numprocs)], dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    displs[1:] = np.cumsum(rcounts[:-1])
    return rcounts, displs