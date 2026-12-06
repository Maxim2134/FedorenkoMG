import os
import matplotlib.pyplot as plt

os.makedirs('images', exist_ok=True)

procs = [1, 2, 4, 8]
t_seq = 0.001300

t_sr = [t_seq, 0.004496, 0.004950, 0.019700]
t_coll = [t_seq, 0.004253, 0.005843, 0.042631]

s_sr = [t_seq / t for t in t_sr]
s_coll = [t_seq / t for t in t_coll]

e_sr = [s / p for s, p in zip(s_sr, procs)]
e_coll = [s / p for s, p in zip(s_coll, procs)]

# 1. График времени выполнения
plt.figure(figsize=(8, 5))
plt.plot(procs, t_sr, 'o-', label='Send / Recv')
plt.plot(procs, t_coll, 's-', label='Scatterv / Gatherv')
plt.title('Время выполнения (матрица 1000x1000)')
plt.xlabel('Количество процессов')
plt.ylabel('Время, сек')
plt.xticks(procs)
plt.grid(True)
plt.legend()
plt.savefig('images/execution_time.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. График ускорения
plt.figure(figsize=(8, 5))
plt.plot(procs, s_sr, 'o-', label='Send / Recv')
plt.plot(procs, s_coll, 's-', label='Scatterv / Gatherv')
plt.plot(procs, procs, '--', color='gray', label='Идеальное ускорение (S = n)')
plt.title('Ускорение (Speedup)')
plt.xlabel('Количество процессов')
plt.ylabel('Ускорение (T_seq / T_parallel)')
plt.xticks(procs)
plt.grid(True)
plt.legend()
plt.savefig('images/speedup.png', dpi=150, bbox_inches='tight')
plt.close()

# 3. График эффективности
plt.figure(figsize=(8, 5))
plt.plot(procs, e_sr, 'o-', label='Send / Recv')
plt.plot(procs, e_coll, 's-', label='Scatterv / Gatherv')
plt.title('Эффективность распараллеливания (Efficiency)')
plt.xlabel('Количество процессов')
plt.ylabel('Эффективность (S / n)')
plt.xticks(procs)
plt.grid(True)
plt.legend()
plt.savefig('images/efficiency.png', dpi=150, bbox_inches='tight')
plt.close()

print('Графики сохранены в папку images/')