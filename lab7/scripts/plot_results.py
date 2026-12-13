import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

LAB7_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = LAB7_DIR / "data" / "lab7_results.csv"
IMG_DIR = LAB7_DIR / "images"
IMG_DIR.mkdir(exist_ok=True)

rows = []
with open(CSV_PATH, "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows.append({
            "N": int(r["N"]),
            "version": r["version"],
            "procs": int(r["procs"]),
            "t_kernel": float(r["t_kernel_mean"]),
            "t_std": float(r["t_kernel_std"]),
            "t_total": float(r["t_total_mean"]),
            "t_comm": float(r["t_comm_mean"]),
            "t_comp": float(r["t_comp_mean"]),
            "rel_err": float(r["rel_err"]),
        })

# Группировка: by_n[N][(version, procs)] = row
by_n = defaultdict(dict)
for r in rows:
    by_n[r["N"]][(r["version"], r["procs"])] = r

N_ALL = sorted(by_n.keys())
N_LARGE = [10_000, 100_000, 500_000, 1_000_000]
PROCS = [1, 2, 4, 8, 16]

# 1. Зависимость времени выполнения от размера системы N (log-log)
plt.figure(figsize=(9, 5.5))
t_seq_basic = [by_n[n][("seq_basic", 1)]["t_kernel"] for n in N_ALL]
t_seq_opt = [by_n[n][("seq_opt", 1)]["t_kernel"] for n in N_ALL]
plt.loglog(N_ALL, t_seq_basic, "k--", marker="x", label="Последоват. базовая (seq_basic)")
plt.loglog(N_ALL, t_seq_opt, "k-", marker="o", linewidth=2, label="Последоват. оптим. (seq_opt)")

for p, color, marker in ((2, "tab:blue", "s"), (4, "tab:green", "^"), (8, "tab:orange", "D"), (16, "tab:red", "v")):
    t_k = [by_n[n][("parallel", p)]["t_kernel"] for n in N_ALL]
    plt.loglog(N_ALL, t_k, color=color, marker=marker, label=f"Параллельная (ядро), p={p}")

plt.title("Время решения трёхдиагональной СЛАУ от размерности N")
plt.xlabel("Размер системы N (уравнений)")
plt.ylabel("Время выполнения, с")
plt.grid(True, which="both", alpha=0.35)
plt.legend(fontsize=8.5)
plt.tight_layout()
plt.savefig(IMG_DIR / "time_vs_n.png", dpi=150, bbox_inches="tight")
plt.close()

# 2. Ускорение (Speedup относительно seq_opt) и теоретический предел блочной прогонки
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

p_arr = np.array(PROCS, dtype=float)
# Теоретический потолок ускорения метода разбиения без учёта коммуникаций: ~ (8 / 19) * p для p >= 2
s_theory = np.array([1.0 if p == 1 else (8.0 / 19.0) * p for p in PROCS])

for ax, key, title in (
    (axes[0], "t_kernel", "Ускорение ядра (без Scatterv/Gatherv)"),
    (axes[1], "t_total", "Полное ускорение (со Scatterv/Gatherv)"),
):
    for n, color, marker in (
        (100, "gray", "."),
        (1000, "tab:purple", "x"),
        (10_000, "tab:blue", "s"),
        (100_000, "tab:green", "^"),
        (500_000, "tab:orange", "D"),
        (1_000_000, "tab:red", "o"),
    ):
        t1 = by_n[n][("seq_opt", 1)]["t_kernel"]
        sp = [1.0] + [t1 / by_n[n][("parallel", p)][key] for p in PROCS[1:]]
        ax.plot(PROCS, sp, marker=marker, color=color, label=f"N = {n:,}".replace(",", " "))
    ax.plot(PROCS, s_theory, "k--", alpha=0.75, label="Теор. предел алгоритма (8/19·p)")
    ax.axhline(1.0, linestyle=":", color="black", alpha=0.5)
    ax.set_title(title)
    ax.set_xlabel("Количество процессов (p)")
    ax.set_ylabel("Ускорение S = T_seq_opt / T_p")
    ax.set_xticks(PROCS)
    ax.set_ylim(0, 3.6)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8)

plt.suptitle("Ускорение параллельного метода прогонки (база — seq_opt)", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "speedup.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Эффективность распараллеливания (Efficiency = S / p)
plt.figure(figsize=(8.5, 5))
for n, color, marker in (
    (10_000, "tab:blue", "s"),
    (100_000, "tab:green", "^"),
    (500_000, "tab:orange", "D"),
    (1_000_000, "tab:red", "o"),
):
    t1 = by_n[n][("seq_opt", 1)]["t_kernel"]
    eff = [1.0] + [(t1 / by_n[n][("parallel", p)]["t_kernel"]) / p for p in PROCS[1:]]
    plt.plot(PROCS, eff, marker=marker, color=color, label=f"N = {n:,} (ядро)".replace(",", " "))

plt.axhline(8.0 / 19.0, linestyle="--", color="gray", label="Теор. предел эффективности (~0.42)")
plt.title("Эффективность параллельного метода прогонки (E = S / p)")
plt.xlabel("Количество процессов (p)")
plt.ylabel("Эффективность E")
plt.xticks(PROCS)
plt.ylim(0, 1.08)
plt.grid(True, alpha=0.4)
plt.legend(fontsize=8.5)
plt.tight_layout()
plt.savefig(IMG_DIR / "efficiency.png", dpi=150, bbox_inches="tight")
plt.close()

# 4. Почему много процессов хуже: структура времени ядра (вычисления vs коммуникации)
fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
p_par = [2, 4, 8, 16]
x = np.arange(len(p_par))

for ax, n in zip(axes.flat, N_LARGE):
    comp = np.array([by_n[n][("parallel", p)]["t_comp"] * 1000.0 for p in p_par])
    comm = np.array([by_n[n][("parallel", p)]["t_comm"] * 1000.0 for p in p_par])
    t_seq = by_n[n][("seq_opt", 1)]["t_kernel"] * 1000.0

    ax.bar(x, comp, label="Локальные вычисления (comp)", color="steelblue")
    ax.bar(x, comm, bottom=comp, label="Коммуникации + редуц. СЛАУ (comm)", color="crimson")
    ax.axhline(t_seq, linestyle="--", color="black", linewidth=1.3, label=f"seq_opt ({t_seq:.2f} мс)")
    ax.set_title(f"N = {n:,}".replace(",", " "))
    ax.set_xticks(x)
    ax.set_xticklabels([f"p={p}" for p in p_par])
    ax.set_ylabel("Время ядра, мс")
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8)

plt.suptitle("Декомпозиция времени ядра: рост накладных расходов при увеличении p", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "comm_vs_comp.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"Все 4 графика сохранены в {IMG_DIR}")