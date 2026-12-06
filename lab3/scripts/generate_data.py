import os
import numpy as np

os.makedirs('data', exist_ok=True)

M, N = 1000, 500  # M > N (переопределённая система)

np.random.seed(42)
A = np.random.randn(M, N).astype(np.float64)
x_true = np.sin(np.linspace(0, 3 * np.pi, N)).astype(np.float64)
b = (A @ x_true + 0.01 * np.random.randn(M)).astype(np.float64)

with open('data/in.dat', 'w') as f:
    f.write(f'{N}\n{M}\n')  # В лекции и примере 3-1 на первой строке N, на второй M

np.savetxt('data/AData.dat', A.ravel(), fmt='%.8f')
np.savetxt('data/bData.dat', b, fmt='%.8f')

print(f'Данные готовы в data/: N={N}, M={M}, A=({M}x{N}), b=({M})')