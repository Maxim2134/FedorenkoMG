import numpy as np

M, N = 1000, 1000  # M - строки, N - столбцы

np.random.seed(42)
A = np.random.uniform(-10, 10, size=(M, N))
x = np.random.uniform(-10, 10, size=N)

with open('in.dat', 'w') as f:
    f.write(f'{M}\n{N}\n')

np.savetxt('AData.dat', A.ravel(), fmt='%.6f')
np.savetxt('xData.dat', x, fmt='%.6f')

print(f'Данные сгенерированы: матрица {M}x{N}, вектор {N}')