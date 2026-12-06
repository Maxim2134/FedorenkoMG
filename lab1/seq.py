import time
import numpy as np

with open('in.dat', 'r') as f:
    M = int(f.readline())
    N = int(f.readline())

A = np.loadtxt('AData.dat', dtype=np.float64).reshape((M, N))
x = np.loadtxt('xData.dat', dtype=np.float64)

start = time.perf_counter()
b = np.dot(A, x)
elapsed = time.perf_counter() - start

np.savetxt('Results_seq.dat', b, fmt='%.6f')
print(f'[Последовательно] M={M}, N={N} | Время: {elapsed:.6f} сек')