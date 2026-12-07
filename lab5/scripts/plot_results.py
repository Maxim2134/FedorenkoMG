import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

LAB5_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = LAB5_DIR / "data" / "lab5_results.csv"
IMG_DIR = LAB5_DIR / "images"
IMG_DIR.mkdir(exist_ok=True)

rows = []
with open(CSV_PATH, "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows.append({
            "dataset": r["dataset"],
            "M": int(r["M"]),
            "N": int(r["N"]),
            "version": r["version"],
            "procs": int(r["procs"]),
            "iters": int(r["iters"]),
            "t_mean": float(r["t_mean"]),
            "t_std": float(r["t_std"]),
        })

data = defaultdict(lambda: defaultdict(list))
for r in rows:
    data[r["dataset"]][r["version"]].append(r)
for ds in data:
    for v in data[ds]:
        data[ds][v].sort(key=lambda x: x["procs"])

DATASETS = ["A", "B", "C", "D"]
TITLES = {
    "A": "Набор A (2 000 000 × 200, M/N=10000)",
    "B": "Набор B (800 000 × 500, M/N=1600)",
    "C": "Набор C (200 000 × 1000, M/N=200)",
    "D": "Набор D (10 000 × 5000, M/N=2)",
}
VERSIONS = [
    ("2d", "2D-декомпозиция (ЛР5)", "o-", "tab:green"),
    ("1d_full", "1D полная (3-1, ЛР3)", "s--", "tab:blue"),
    ("1d_simplified", "1D упрощённая (3-2, ЛР3)", "^-.", "tab:orange"),
]
PROCS = [1, 4, 9, 16]

# 1. Время выполнения (с разбросом ±std)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, ds in zip(axes.flat, DATASETS):
    for v_key, v_label, fmt, color in VERSIONS:
        rs = data[ds][v_key]
        p = [r["procs"] for r in rs]
        tm = [r["t_mean"] for r in rs]
        ts = [r["t_std"] for r in rs]
        ax.errorbar(p, tm, yerr=ts, fmt=fmt, color=color, capsize=3, label=v_label)
    ax.set_title(TITLES[ds])
    ax.set_xlabel("Количество процессов (p)")
    ax.set_ylabel("Среднее время (5 запусков), с")
    ax.set_xticks(PROCS)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8.5)
plt.suptitle("Сравнение времени выполнения: 2D vs 1D (МСГ)", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "comparison_time.png", dpi=150, bbox_inches="tight")
plt.close()

# 2. Ускорение (Speedup = T_1 / T_p)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, ds in zip(axes.flat, DATASETS):
    for v_key, v_label, fmt, color in VERSIONS:
        rs = data[ds][v_key]
        p = [r["procs"] for r in rs]
        t1 = rs[0]["t_mean"]
        sp = [t1 / r["t_mean"] for r in rs]
        ax.plot(p, sp, fmt, color=color, label=v_label)
    ax.axhline(1.0, linestyle=":", color="gray", alpha=0.8, label="База (S = 1.0)")
    ax.set_title(TITLES[ds])
    ax.set_xlabel("Количество процессов (p)")
    ax.set_ylabel("Ускорение S = T₁ / Tₚ")
    ax.set_xticks(PROCS)
    ax.set_ylim(0.6, 2.3)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8.5)
plt.suptitle("Сравнение ускорения (Speedup): 2D vs 1D", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "comparison_speedup.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Эффективность (Efficiency = S / p)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, ds in zip(axes.flat, DATASETS):
    for v_key, v_label, fmt, color in VERSIONS:
        rs = data[ds][v_key]
        p = [r["procs"] for r in rs]
        t1 = rs[0]["t_mean"]
        eff = [(t1 / r["t_mean"]) / r["procs"] for r in rs]
        ax.plot(p, eff, fmt, color=color, label=v_label)
    ax.axhline(1.0, linestyle=":", color="gray", alpha=0.8, label="Идеальная (E = 1.0)")
    ax.set_title(TITLES[ds])
    ax.set_xlabel("Количество процессов (p)")
    ax.set_ylabel("Эффективность E = S / p")
    ax.set_xticks(PROCS)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8.5)
plt.suptitle("Сравнение эффективности (Efficiency): 2D vs 1D", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "comparison_efficiency.png", dpi=150, bbox_inches="tight")
plt.close()

# 4. Влияние соотношения M/N: относительное ускорение 2D против 1D (T_1d / T_2d)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
x = np.arange(len(DATASETS))
w = 0.25
ds_labels = ["A\n(M/N=10000)", "B\n(M/N=1600)", "C\n(M/N=200)", "D\n(M/N=2)"]

for ax, ref_ver, ref_title in (
    (axes[0], "1d_full", "2D против 1D полной (T_1d_full / T_2d)"),
    (axes[1], "1d_simplified", "2D против 1D упрощённой (T_1d_simp / T_2d)"),
):
    for idx, p_val in enumerate((4, 9, 16)):
        ratios = []
        for ds in DATASETS:
            t_2d = next(r["t_mean"] for r in data[ds]["2d"] if r["procs"] == p_val)
            t_ref = next(r["t_mean"] for r in data[ds][ref_ver] if r["procs"] == p_val)
            ratios.append(t_ref / t_2d)
        ax.bar(x + (idx - 1) * w, ratios, width=w, label=f"p = {p_val}")
    ax.axhline(1.0, linestyle="--", color="crimson", linewidth=1.2, label="Паритет (= 1.0)")
    ax.set_title(ref_title)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels)
    ax.set_ylabel("Во сколько раз 2D быстрее (>1 = 2D лучше)")
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8.5)

plt.suptitle("Влияние соотношения M/N на выигрыш двумерной декомпозиции", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "aspect_ratio_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"Все 4 графика сохранены в {IMG_DIR}")