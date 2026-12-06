import os
import matplotlib.pyplot as plt

os.makedirs('images', exist_ok=True)

procs = [1, 2, 3, 4]

# Часть 1: Скалярное произведение (M = 1_000_000)
t1_seq = 0.000458  # среднее по 3 замерам
t1_reduce = [t1_seq, 0.002484, 0.002829, 0.003421]
t1_allreduce = [t1_seq, 0.001892, 0.002014, 0.001935]

s1_reduce = [t1_seq / t for t in t1_reduce]
s1_allreduce = [t1_seq / t for t in t1_allreduce]

# Часть 2: Умножение A.T @ x (A: 1000x500)
t2_seq = 0.000549  # среднее по 3 замерам
t2_par = [t2_seq, 0.001507, 0.001396, 0.002946]
s2_par = [t2_seq / t for t in t2_par]

# 1. График времени выполнения (обе части)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(procs, t1_reduce, 'o-', label='MPI.Reduce')
axes[0].plot(procs, t1_allreduce, 's-', label='MPI.Allreduce')
axes[0].set_title('Часть 1: Скалярное произведение (M=1 000 000)')
axes[0].set_xlabel('Количество процессов')
axes[0].set_ylabel('Время, сек')
axes[0].set_xticks(procs)
axes[0].grid(True)
axes[0].legend()

axes[1].plot(procs, t2_par, 'o-', color='tab:green', label='Scatterv + Reduce')
axes[1].set_title('Часть 2: Умножение A.T @ x (1000x500)')
axes[1].set_xlabel('Количество процессов')
axes[1].set_ylabel('Время, сек')
axes[1].set_xticks(procs)
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.savefig('images/execution_time.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. График ускорения (обе части)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(procs, s1_reduce, 'o-', label='MPI.Reduce')
axes[0].plot(procs, s1_allreduce, 's-', label='MPI.Allreduce')
axes[0].plot(procs, procs, '--', color='gray', label='Идеальное (S = n)')
axes[0].set_title('Часть 1: Ускорение (Speedup)')
axes[0].set_xlabel('Количество процессов')
axes[0].set_ylabel('Ускорение (T_seq / T_parallel)')
axes[0].set_xticks(procs)
axes[0].grid(True)
axes[0].legend()

axes[1].plot(procs, s2_par, 'o-', color='tab:green', label='Scatterv + Reduce')
axes[1].plot(procs, procs, '--', color='gray', label='Идеальное (S = n)')
axes[1].set_title('Часть 2: Ускорение (Speedup)')
axes[1].set_xlabel('Количество процессов')
axes[1].set_ylabel('Ускорение (T_seq / T_parallel)')
axes[1].set_xticks(procs)
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.savefig('images/speedup.png', dpi=150, bbox_inches='tight')
plt.close()

print('Графики сохранены в images/')