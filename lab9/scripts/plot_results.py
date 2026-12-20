import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

LAB9_DIR = Path(__file__).resolve().parent.parent
SNAP_PATH = LAB9_DIR / "data" / "ros1_snapshots.npz"
CSV_PATH = LAB9_DIR / "data" / "lab9_results.csv"
IMG_DIR = LAB9_DIR / "images"
IMG_DIR.mkdir(exist_ok=True)

# 1. Верификация решения ROS1 u(x, t)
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
axes[0].set_title("Эволюция профиля решения u(x, t) (ROS1)")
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
axes[1].set_title("Пространственно-временная карта u(x, t) (T = 2.0)")
axes[1].set_xlabel("Координата x")
axes[1].set_ylabel("Время t")
plt.colorbar(im, ax=axes[1], label="u(x, t)")

plt.suptitle("Верификация решения неявной схемы Розенброка (ROS1)", fontsize=12.5)
plt.tight_layout()
plt.savefig(IMG_DIR / "ros1_solution.png", dpi=150, bbox_inches="tight")
plt.close()

# Загрузка результатов бенчмарка: data[(N, M)][version] = list of rows
data = defaultdict(lambda: defaultdict(list))
with open(CSV_PATH, "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        key = (int(r["N"]), int(r["M"]))
        data[key][r["version"]].append({
            "procs": int(r["procs"]),
            "t_total": float(r["t_total"]),
            "t_prep": float(r["t_prep"]),
            "t_tdma": float(r["t_tdma_comp"]),
            "t_comm": float(r["t_comm"]),
            "max_err": float(r["max_err"]),
        })

for k in data:
    for v in data[k]:
        data[k][v].sort(key=lambda item: item["procs"])

# 2. Основной тест (N=20000, M=5000): Время, Ускорение, Эффективность
main_key = (20_000, 5_000)
t1_main = data[main_key]["seq_opt"][0]["t_total"]
procs_main = [1, 2, 4, 8, 16]

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

for v_key, v_label, fmt, color in (
    ("parallel", "Параллельная ROS1 (Gather+Scatter)", "o-", "tab:blue"),
    ("parallel_opt", "Оптимизированная ROS1 (Allgather)", "^-", "tab:green"),
):
    rs = data[main_key][v_key]
    p = [1] + [r["procs"] for r in rs]
    t = [t1_main] + [r["t_total"] for r in rs]
    sp = [t1_main / ti for ti in t]
    eff = [s / pi for s, pi in zip(sp, p)]

    axes[0].plot(p, t, fmt, color=color, linewidth=1.8, label=v_label)
    axes[1].plot(p, sp, fmt, color=color, linewidth=1.8, label=v_label)
    axes[2].plot(p, eff, fmt, color=color, linewidth=1.8, label=v_label)

# Теоретический потолок блочной прогонки ~ (8/19)*p
s_th = [1.0 if p == 1 else (8.0 / 19.0) * p for p in procs_main]
axes[1].plot(procs_main, s_th, "k--", alpha=0.7, label="Предел прогонки (8/19·p)")
axes[2].axhline(8.0 / 19.0, linestyle="--", color="gray", label="Предел прогонки (~0.42)")

axes[0].set_title("Время выполнения")
axes[0].set_ylabel("Время, с")
axes[1].set_title("Ускорение S = T₁ / Tₚ")
axes[1].set_ylabel("Ускорение S")
axes[2].set_title("Эффективность E = S / p")
axes[2].set_ylabel("Эффективность E")
axes[2].set_ylim(0, 1.08)

for ax in axes:
    ax.set_xlabel("Количество процессов (p)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(procs_main)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8)

plt.suptitle("Производительность неявной схемы ROS1 (N = 20 000, M = 5 000)", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "ros1_main_scaling.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Разложение времени (prep / tdma / comm) на основном тесте N=20000, M=5000
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
p_par = [2, 4, 8, 16]
x_idx = np.arange(len(p_par))

for ax, v_key, title in (
    (axes[0], "parallel", "Базовая параллельная ROS1 (5 MPI-вызовов/шаг)"),
    (axes[1], "parallel_opt", "Оптимизированная ROS1 (3 MPI-вызова/шаг)"),
):
    rs = data[main_key][v_key]
    prep = np.array([r["t_prep"] for r in rs])
    tdma = np.array([r["t_tdma"] for r in rs])
    comm = np.array([r["t_comm"] for r in rs])

    ax.bar(x_idx, prep, label="Подготовка f и якобиана (prep)", color="gold")
    ax.bar(x_idx, tdma, bottom=prep, label="Вычисления прогонки (tdma)", color="steelblue")
    ax.bar(x_idx, comm, bottom=prep + tdma, label="Коммуникации MPI (comm)", color="crimson")
    ax.axhline(t1_main, linestyle="--", color="black", linewidth=1.2, label=f"seq_opt ({t1_main:.1f} с)")
    ax.set_title(title, fontsize=10.5)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"p={p}" for p in p_par])
    ax.set_xlabel("Количество процессов")
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8)

axes[0].set_ylabel("Время выполнения, с")
plt.suptitle("Структура затрат времени ROS1 (N = 20 000, M = 5 000)", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "ros1_breakdown.png", dpi=150, bbox_inches="tight")
plt.close()

# 4. Влияние параметров N и M на ускорение (базовая параллельная версия)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
configs_plot = [
    ((2_000, 500), "N=2 000, M=500", "s-", "tab:purple"),
    ((20_000, 5_000), "N=20 000, M=5 000", "o-", "tab:blue"),
    ((50_000, 1_000), "N=50 000, M=1 000", "D-", "tab:orange"),
]

for cfg, label, fmt, color in configs_plot:
    t1 = data[cfg]["seq_opt"][0]["t_total"]
    rs = data[cfg]["parallel"]
    p = [1] + [r["procs"] for r in rs]
    sp = [1.0] + [t1 / r["t_total"] for r in rs]
    comm_share = [0.0] + [100.0 * r["t_comm"] / r["t_total"] for r in rs]

    axes[0].plot(p, sp, fmt, color=color, linewidth=1.8, label=label)
    axes[1].plot(p[1:], comm_share[1:], fmt, color=color, linewidth=1.8, label=label)

axes[0].axhline(1.0, linestyle=":", color="gray")
axes[0].set_title("Ускорение S при различных N и M")
axes[0].set_xlabel("Количество процессов (p)")
axes[0].set_ylabel("Ускорение S = T₁ / Tₚ")
axes[0].set_xscale("log", base=2)
axes[0].set_xticks([1, 2, 4, 8, 16])
axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
axes[0].grid(True, alpha=0.4)
axes[0].legend(fontsize=8.5)

axes[1].set_title("Доля времени коммуникаций MPI (%)")
axes[1].set_xlabel("Количество процессов (p)")
axes[1].set_ylabel("Доля коммуникаций, %")
axes[1].set_xscale("log", base=2)
axes[1].set_xticks([2, 4, 8, 16])
axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
axes[1].grid(True, alpha=0.4)
axes[1].legend(fontsize=8.5)

plt.suptitle("Влияние размерности сетки N и числа шагов M на масштабируемость ROS1", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "ros1_nm_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"Все 4 графика сохранены в {IMG_DIR}")