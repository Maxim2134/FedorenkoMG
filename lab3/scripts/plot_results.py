import os
import matplotlib.pyplot as plt

os.makedirs('images', exist_ok=True)

procs = [1, 2, 4, 8]

# Время выполнения вычислительного ядра (секунды)
t_full = [0.105057, 0.039103, 0.066467, 0.041202]
t_simp = [0.089674, 0.020221, 0.024373, 0.023022]

# Ускорение (Speedup = T_1 / T_n)
s_full = [t_full[0] / t for t in t_full]
s_simp = [t_simp[0] / t for t in t_simp]

# Эффективность (Efficiency = S_n / n)
e_full = [s / p for s, p in zip(s_full, procs)]
e_simp = [s / p for s, p in zip(s_simp, procs)]

# 1. График времени выполнения
plt.figure(figsize=(8, 5))
plt.plot(procs, t_full, 'o-', label='Полная версия (cg_full)')
plt.plot(procs, t_simp, 's-', label='Упрощённая версия (cg_simplified)')
plt.title('Время выполнения ядра МСГ (A: 1000x500)')
plt.xlabel('Количество процессов')
plt.ylabel('Время, сек')
plt.xticks(procs)
plt.grid(True)
plt.legend()
plt.savefig('images/execution_time.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. График ускорения
plt.figure(figsize=(8, 5))
plt.plot(procs, s_full, 'o-', label='Полная версия (cg_full)')
plt.plot(procs, s_simp, 's-', label='Упрощённая версия (cg_simplified)')
plt.plot(procs, procs, '--', color='gray', label='Идеальное ускорение (S = n)')
plt.title('Ускорение (Speedup)')
plt.xlabel('Количество процессов')
plt.ylabel('Ускорение (T_1 / T_n)')
plt.xticks(procs)
plt.grid(True)
plt.legend()
plt.savefig('images/speedup.png', dpi=150, bbox_inches='tight')
plt.close()

# 3. График эффективности
plt.figure(figsize=(8, 5))
plt.plot(procs, e_full, 'o-', label='Полная версия (cg_full)')
plt.plot(procs, e_simp, 's-', label='Упрощённая версия (cg_simplified)')
plt.axhline(1.0, linestyle='--', color='gray', label='Идеальная эффективность (E = 1.0)')
plt.title('Эффективность распараллеливания (Efficiency)')
plt.xlabel('Количество процессов')
plt.ylabel('Эффективность (S_n / n)')
plt.xticks(procs)
plt.grid(True)
plt.legend()
plt.savefig('images/efficiency.png', dpi=150, bbox_inches='tight')
plt.close()

print('Графики сохранены в images/')