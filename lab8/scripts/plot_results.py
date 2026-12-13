import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

LAB8_DIR = Path(__file__).resolve().parent.parent
SNAP_PATH = LAB8_DIR / "data" / "seq_snapshots.npz"
CSV_PATH = LAB8_DIR / "data" / "lab8_results.csv"
IMG_DIR = LAB8_DIR / "images"
IMG_DIR.mkdir(exist_ok=True)

# 1. Верификация решения u(x, t): профили и пространственно-временная карта
snap = np.load(SNAP_PATH)
x = snap["x"]
t_snaps = snap["t_snaps"]
u_snaps = snap["u_snaps"]
heat_t = snap["heat_t"]
heat_u = snap["heat_u"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
cmap = plt.get_cmap("viridis")
for idx, (ti, ui) in enumerate(zip(t_snaps, u_snaps)):
    color = cmap(idx / max(1, len(t_snaps) - 1))
    axes[0].plot(x, ui, color=color, linewidth=1.8, label=f"t = {ti:.1f}")
axes[0].set_title("Эволюция профиля решения u(x, t)")
axes[0].set_xlabel("Координата x")
axes[0].set_ylabel("u(x, t)")
axes[0].grid(True, alpha=0.4)
axes[0].legend(fontsize=8.5, ncol=2)

im = axes[1].imshow(
    heat_u,
    aspect="auto",
    origin="lower",
    extent=[x[0], x[-1], heat_t[0], heat_t[-1]],
    cmap="coolwarm",
)
axes[1].set_title("Пространственно-временная карта u(x, t)")
axes[1].set_xlabel("Координата x")
axes[1].set_ylabel("Время t")
plt.colorbar(im, ax=axes[1], label="u(x, t)")

plt.suptitle("Верификация решения одномерного нелинейного уравнения теплопроводности", fontsize=12.5)
plt.tight_layout()
plt.savefig(IMG_DIR / "solution_verification.png", dpi=150, bbox_inches="tight")
plt.close()

# Загрузка результатов бенчмарка
by_ver = defaultdict(list)
t_seq = None
with open(CSV_PATH, "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        row = {
            "version": r["version"],
            "procs": int(r["procs"]),
            "t_total": float(r["t_total"]),
            "t_comp": float(r["t_comp"]),
            "t_comm": float(r["t_comm"]),
        }
        if row["version"] == "seq_vec":
            t_seq = row["t_total"]
        else:
            by_ver[row["version"]].append(row)

for v in by_ver:
    by_ver[v].sort(key=lambda item: item["procs"])

VERSIONS = [
    ("scatter_gather", "Scatterv / Gatherv (Часть 2)", "s-", "tab:blue"),
    ("sendrecv", "Create_cart + Sendrecv, K=1 (Часть 3)", "o-", "tab:orange"),
    ("sendrecv_k16", "Оптим. Sendrecv, K=16 (halo=16)", "^-", "tab:green"),
]
PROCS = [2, 4, 8, 16]

# 2. Время выполнения и ускорение (N=800, M=300 000)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].axhline(t_seq, linestyle="--", color="black", linewidth=1.5, label=f"Последоват. NumPy ({t_seq:.2f} с)")
for v_key, v_label, fmt, color in VERSIONS:
    rs = by_ver[v_key]
    p = [r["procs"] for r in rs]
    t = [r["t_total"] for r in rs]
    sp = [t_seq / r["t_total"] for r in rs]
    axes[0].plot(p, t, fmt, color=color, linewidth=1.8, label=v_label)
    axes[1].plot(p, sp, fmt, color=color, linewidth=1.8, label=v_label)

axes[0].set_title("Время выполнения (N = 800, M = 300 000)")
axes[0].set_xlabel("Количество процессов (p)")
axes[0].set_ylabel("Время выполнения, с")
axes[0].set_xscale("log", base=2)
axes[0].set_xticks(PROCS)
axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
axes[0].grid(True, alpha=0.4)
axes[0].legend(fontsize=8.5)

axes[1].axhline(1.0, linestyle="--", color="black", linewidth=1.3, label="Уровень последовательной (S = 1.0)")
axes[1].set_title("Ускорение относительно seq_vec (S = T₁ / Tₚ)")
axes[1].set_xlabel("Количество процессов (p)")
axes[1].set_ylabel("Ускорение S")
axes[1].set_xscale("log", base=2)
axes[1].set_xticks(PROCS)
axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
axes[1].set_ylim(0, 1.35)
axes[1].grid(True, alpha=0.4)
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(IMG_DIR / "time_and_speedup.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Разложение времени: вычисления vs коммуникации по каждой версии
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
x_idx = np.arange(len(PROCS))

for ax, (v_key, v_label, _, _) in zip(axes, VERSIONS):
    rs = by_ver[v_key]
    comp = np.array([r["t_comp"] for r in rs])
    comm = np.array([r["t_comm"] for r in rs])
    ax.bar(x_idx, comp, label="Вычисления (comp)", color="steelblue")
    ax.bar(x_idx, comm, bottom=comp, label="Коммуникации MPI (comm)", color="crimson")
    ax.axhline(t_seq, linestyle="--", color="black", linewidth=1.2, label=f"seq_vec ({t_seq:.2f} с)")
    ax.set_title(v_label, fontsize=10)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"p={p}" for p in PROCS])
    ax.set_xlabel("Количество процессов")
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8)

axes[0].set_ylabel("Время выполнения, с")
plt.suptitle("Структура затрат времени: локальные вычисления и коммуникации MPI", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "comm_breakdown.png", dpi=150, bbox_inches="tight")
plt.close()

# 4. Прямое сравнение коммуникационных затрат между версиями
plt.figure(figsize=(9, 5))
w = 0.25
for idx, (v_key, v_label, _, color) in enumerate(VERSIONS):
    rs = by_ver[v_key]
    comm = [r["t_comm"] for r in rs]
    plt.bar(x_idx + (idx - 1) * w, comm, width=w, label=v_label, color=color)

plt.title("Сравнение времени коммуникаций MPI (N = 800, M = 300 000)")
plt.xticks(x_idx, [f"p = {p}" for p in PROCS])
plt.ylabel("Суммарное время коммуникаций, с")
plt.grid(True, axis="y", alpha=0.4)
plt.legend(fontsize=9)
plt.tight_layout()
plt.savefig(IMG_DIR / "comm_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"Все 4 графика сохранены в {IMG_DIR}")