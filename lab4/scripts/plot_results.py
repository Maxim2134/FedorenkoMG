import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

LAB4_DIR = Path(__file__).resolve().parent.parent
STRONG_CSV = LAB4_DIR / "data" / "strong_results.csv"
WEAK_CSV = LAB4_DIR / "data" / "weak_results.csv"
IMG_DIR = LAB4_DIR / "images"
IMG_DIR.mkdir(exist_ok=True)


def load_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "version": r["version"],
                "dataset": r["dataset"],
                "M": int(r["M"]),
                "N": int(r["N"]),
                "procs": int(r["procs"]),
                "iters": int(r["iters"]),
                "t_total": float(r["t_total"]),
                "t_comp": float(r["t_comp"]),
                "t_comm": float(r["t_comm"]),
                "t_ag": float(r["t_allgatherv"]),
                "t_rs": float(r["t_reduce_scatter"]),
                "t_ar": float(r["t_allreduce"]),
                "rel_err": float(r["rel_err"]),
            })
    return rows


strong = load_csv(STRONG_CSV)
weak = load_csv(WEAK_CSV)

# Группировка сильной масштабируемости: data[dataset][version] = list of rows sorted by procs
s_data = defaultdict(lambda: defaultdict(list))
for r in strong:
    s_data[r["dataset"]][r["version"]].append(r)
for ds in s_data:
    for v in s_data[ds]:
        s_data[ds][v].sort(key=lambda x: x["procs"])

VERSIONS = [
    ("full", "Полная (3-1, float64)", "o-", "tab:blue"),
    ("simplified", "Упрощённая (3-2, float64)", "s-", "tab:orange"),
    ("optimized", "Оптимизированная (float32, IN_PLACE)", "^-", "tab:green"),
]
SET_TITLES = {
    "A": "Набор A (M=2 000 000, N=200)",
    "B": "Набор B (M=800 000, N=500)",
    "C": "Набор C (M=200 000, N=1000)",
}

# 1. Время выполнения (сильная масштабируемость)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, ds in zip(axes, ("A", "B", "C")):
    for v_key, v_label, fmt, color in VERSIONS:
        rows = s_data[ds][v_key]
        p = [r["procs"] for r in rows]
        t = [r["t_total"] for r in rows]
        ax.plot(p, t, fmt, color=color, label=v_label)
    ax.set_title(SET_TITLES[ds])
    ax.set_xlabel("Количество процессов (p)")
    ax.set_ylabel("Время выполнения, с")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8)
plt.suptitle("Сильная масштабируемость: время выполнения", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "strong_time.png", dpi=150, bbox_inches="tight")
plt.close()

# 2. Ускорение + теоретические кривые закона Амдала
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
p_grid = np.array([1, 2, 4, 8, 16, 32], dtype=float)
for ax, ds in zip(axes, ("A", "B", "C")):
    for v_key, v_label, fmt, color in VERSIONS:
        rows = s_data[ds][v_key]
        p = [r["procs"] for r in rows]
        t1 = rows[0]["t_total"]
        speedup = [t1 / r["t_total"] for r in rows]
        ax.plot(p, speedup, fmt, color=color, label=v_label)
    # Кривые закона Амдала: S(p) = 1 / (f + (1 - f)/p)
    for f_seq, ls in ((0.25, "--"), (0.50, ":")):
        amdahl = 1.0 / (f_seq + (1.0 - f_seq) / p_grid)
        ax.plot(p_grid, amdahl, ls, color="gray", alpha=0.8, label=f"Амдал (f={f_seq:.2f})")
    ax.set_title(SET_TITLES[ds])
    ax.set_xlabel("Количество процессов (p)")
    ax.set_ylabel("Ускорение S = T₁ / Tₚ")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(0, 4.2)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=7.5)
plt.suptitle("Сильная масштабируемость: ускорение и закон Амдала", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "strong_speedup.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Эффективность распараллеливания
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
for ax, ds in zip(axes, ("A", "B", "C")):
    for v_key, v_label, fmt, color in VERSIONS:
        rows = s_data[ds][v_key]
        p = [r["procs"] for r in rows]
        t1 = rows[0]["t_total"]
        eff = [(t1 / r["t_total"]) / r["procs"] for r in rows]
        ax.plot(p, eff, fmt, color=color, label=v_label)
    ax.axhline(1.0, linestyle="--", color="gray", alpha=0.7, label="Идеальная (E = 1.0)")
    ax.set_title(SET_TITLES[ds])
    ax.set_xlabel("Количество процессов (p)")
    ax.set_ylabel("Эффективность E = S / p")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8)
plt.suptitle("Сильная масштабируемость: эффективность", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "strong_efficiency.png", dpi=150, bbox_inches="tight")
plt.close()

# 4. Разбор коммуникаций (набор B: вычисления vs Allgatherv / Reduce_scatter / Allreduce)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# 4a: Полная версия (набор B) — структура времени по числу процессов
rows_fb = s_data["B"]["full"]
labels_p = [str(r["procs"]) for r in rows_fb]
x = np.arange(len(labels_p))
comp = np.array([r["t_comp"] for r in rows_fb])
ag = np.array([r["t_ag"] for r in rows_fb])
rs = np.array([r["t_rs"] for r in rows_fb])
ar = np.array([r["t_ar"] for r in rows_fb])

axes[0].bar(x, comp, label="Вычисления (comp)", color="steelblue")
axes[0].bar(x, rs, bottom=comp, label="MPI.Reduce_scatter", color="crimson")
axes[0].bar(x, ag, bottom=comp + rs, label="MPI.Allgatherv", color="darkorange")
axes[0].bar(x, ar, bottom=comp + rs + ag, label="MPI.Allreduce", color="mediumpurple")
axes[0].set_title("Полная версия (набор B): вычисления vs MPI")
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels_p)
axes[0].set_xlabel("Количество процессов (p)")
axes[0].set_ylabel("Время, с")
axes[0].grid(True, axis="y", alpha=0.4)
axes[0].legend(fontsize=8)

# 4b: Сравнение времени коммуникаций при p=32 для всех наборов и версий
ds_list = ["A", "B", "C"]
x2 = np.arange(len(ds_list))
w = 0.25
for idx, (v_key, v_label, _, color) in enumerate(VERSIONS):
    comm_32 = [
        next(r["t_comm"] for r in s_data[ds][v_key] if r["procs"] == 32)
        for ds in ds_list
    ]
    axes[1].bar(x2 + (idx - 1) * w, comm_32, width=w, label=v_label, color=color)
axes[1].set_title("Время коммуникаций при p=32 (переподписка)")
axes[1].set_xticks(x2)
axes[1].set_xticklabels([f"Набор {d}" for d in ds_list])
axes[1].set_ylabel("Суммарное время MPI, с")
axes[1].grid(True, axis="y", alpha=0.4)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(IMG_DIR / "comm_breakdown.png", dpi=150, bbox_inches="tight")
plt.close()

# 5. Слабая масштабируемость (M/p = 100 000, N = 500)
w_data = defaultdict(list)
for r in weak:
    w_data[r["version"]].append(r)
for v in w_data:
    w_data[v].sort(key=lambda x: x["procs"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for v_key, v_label, fmt, color in VERSIONS[:2]:
    rows = w_data[v_key]
    p = [r["procs"] for r in rows]
    t_tot = [r["t_total"] for r in rows]
    t_iter = [r["t_total"] / r["iters"] for r in rows]
    e_weak = [t_tot[0] / t for t in t_tot]
    e_iter = [t_iter[0] / ti for ti in t_iter]

    axes[0].plot(p, t_tot, fmt, color=color, label=f"{v_label} (общее)")
    axes[1].plot(p, e_weak, fmt, color=color, label=f"{v_label} (T₁ / Tₚ)")
    axes[1].plot(p, e_iter, "--", color=color, alpha=0.6, label=f"{v_label} (на итерацию)")

axes[0].set_title("Слабая масштабируемость: время (M/p=100k, N=500)")
axes[0].set_xlabel("Количество процессов (p)")
axes[0].set_ylabel("Время выполнения, с")
axes[0].set_xscale("log", base=2)
axes[0].set_xticks([1, 2, 4, 8, 16])
axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
axes[0].grid(True, alpha=0.4)
axes[0].legend(fontsize=8)

axes[1].axhline(1.0, linestyle="--", color="gray", alpha=0.7, label="Идеальная (E = 1.0)")
axes[1].set_title("Слабая масштабируемость: эффективность")
axes[1].set_xlabel("Количество процессов (p)")
axes[1].set_ylabel("Эффективность E_weak")
axes[1].set_xscale("log", base=2)
axes[1].set_xticks([1, 2, 4, 8, 16])
axes[1].get_xaxis().set_major_formatter(plt.ScalarFormatter())
axes[1].set_ylim(0, 1.1)
axes[1].grid(True, alpha=0.4)
axes[1].legend(fontsize=7.5)

plt.tight_layout()
plt.savefig(IMG_DIR / "weak_scaling.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"Все 5 графиков сохранены в {IMG_DIR}")