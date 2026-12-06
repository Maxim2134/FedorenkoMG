import os
import numpy as np

os.makedirs('data', exist_ok=True)

M, N = 1000, 500  # A: M x N, x: длина M, b = A.T @ x: длина N

np.random.seed(42)
A = np.random.uniform(-10, 10, size=(M, N))
x = np.random.uniform(-10, 10, size=M)

with open('data/in.dat', 'w') as f:
    f.write(f'{M}\n{N}\n')

np.savetxt('data/AData.dat', A.ravel(), fmt='%.6f')
np.savetxt('data/xData.dat', x, fmt='%.6f')

print(f'Данные сгенерированы в data/: матрица A ({M}x{N}), вектор x ({M})')