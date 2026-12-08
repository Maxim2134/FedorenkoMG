import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

LAB6_DIR = Path(__file__).resolve().parent.parent
LAB5_CSV = LAB6_DIR.parent / "lab5" / "data" / "lab5_results.csv"
LAB6_CSV = LAB6_DIR / "data" / "lab6_cart_results.csv"
IMG_DIR = LAB6_DIR / "images"
IMG_DIR.mkdir(exist_ok=True)


def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {
                "dataset": r["dataset"],
                "M": int(r["M"]),
                "N": int(r["N"]),
                "version": r["version"],
                "procs": int(r["procs"]),
                "iters": int(r["iters"]),
                "t_mean": float(r["t_mean"]),
                "t_std": float(r["t_std"]),
                "rel_err": float(r["rel_err"]),
            }
            if "t_comp" in r:
                row["t_comp"] = float(r["t_comp"])
                row["t_comm"] = float(r["t_comm"])
                row["t_horiz"] = float(r["t_horiz"])
                row["t_vert"] = float(r["t_vert"])
                row["t_scalar"] = float(r["t_scalar"])
            rows.append(row)
    return rows


all_rows = load_rows(LAB5_CSV) + load_rows(LAB6_CSV)

data = defaultdict(lambda: defaultdict(list))
for r in all_rows:
    data[r["dataset"]][r["version"]].append(r)
for ds in data:
    for v in data[ds]:
        data[ds][v].sort(key=lambda x: x["procs"])

DATASETS = ["A", "B", "C", "D"]
TITLES = {
    "A": "Набор A (2 000 000 × 200)",
    "B": "Набор B (800 000 × 500)",
    "C": "Набор C (200 000 × 1000)",
    "D": "Набор D (10 000 × 5000)",
}
VERSIONS = [
    ("2d_cart_ring", "2D тор + Sendrecv_replace (ЛР6)", "D-", "tab:red"),
    ("2d", "2D Split + Reduce/Bcast (ЛР5)", "o-", "tab:green"),
    ("1d_full", "1D полная 3-1 (ЛР3)", "s--", "tab:blue"),
    ("1d_simplified", "1D упрощённая 3-2 (ЛР3)", "^-.", "tab:orange"),
]
PROCS = [1, 4, 9, 16]

# 1. Среднее время одной итерации (честное сравнение скорости независимо от числа итераций)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, ds in zip(axes.flat, DATASETS):
    for v_key, v_label, fmt, color in VERSIONS:
        rs = data[ds][v_key]
        p = [r["procs"] for r in rs]
        t_iter = [1000.0 * r["t_mean"] / r["iters"] for r in rs]
        ax.plot(p, t_iter, fmt, color=color, label=v_label)
    ax.set_title(TITLES[ds])
    ax.set_xlabel("Количество процессов (p)")
    ax.set_ylabel("Время одной итерации, мс")
    ax.set_xticks(PROCS)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8)
plt.suptitle("Сравнение времени одной итерации: ЛР3 vs ЛР5 vs ЛР6", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "comparison_time_per_iter.png", dpi=150, bbox_inches="tight")
plt.close()

# 2. Ускорение (Speedup = T_1 / T_p) + пунктиром ускорение на итерацию для ЛР6
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, ds in zip(axes.flat, DATASETS):
    for v_key, v_label, fmt, color in VERSIONS:
        rs = data[ds][v_key]
        p = [r["procs"] for r in rs]
        t1 = rs[0]["t_mean"]
        sp = [t1 / r["t_mean"] for r in rs]
        ax.plot(p, sp, fmt, color=color, label=v_label)
        if v_key == "2d_cart_ring" and ds in ("A", "B", "C"):
            t1_it = rs[0]["t_mean"] / rs[0]["iters"]
            sp_it = [t1_it / (r["t_mean"] / r["iters"]) for r in rs]
            ax.plot(p, sp_it, "D:", color=color, alpha=0.55, label="ЛР6 (в пересчёте на итерацию)")
    ax.axhline(1.0, linestyle=":", color="gray", alpha=0.8)
    ax.set_title(TITLES[ds])
    ax.set_xlabel("Количество процессов (p)")
    ax.set_ylabel("Ускорение S = T₁ / Tₚ")
    ax.set_xticks(PROCS)
    ax.set_ylim(0.2, 2.3)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=7.5)
plt.suptitle("Сравнение ускорения (Speedup): ЛР3 vs ЛР5 vs ЛР6", fontsize=13)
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
    ax.legend(fontsize=8)
plt.suptitle("Сравнение эффективности (Efficiency): ЛР3 vs ЛР5 vs ЛР6", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "comparison_efficiency.png", dpi=150, bbox_inches="tight")
plt.close()

# 4. Разбор коммуникационных паттернов в ЛР6 (вычисления vs H / V / S кольца)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, ds in zip(axes.flat, DATASETS):
    rs = data[ds]["2d_cart_ring"]
    labels = [f"p={r['procs']}\n({r['iters']} ит.)" for r in rs]
    x = np.arange(len(labels))
    comp = np.array([r["t_comp"] for r in rs])
    th = np.array([r["t_horiz"] for r in rs])
    tv = np.array([r["t_vert"] for r in rs])
    ts = np.array([r["t_scalar"] for r in rs])

    ax.bar(x, comp, label="Вычисления (comp)", color="steelblue")
    ax.bar(x, th, bottom=comp, label="Гориз. кольцо (H: A@p)", color="crimson")
    ax.bar(x, tv, bottom=comp + th, label="Верт. кольцо (V: A.T@ap)", color="darkorange")
    ax.bar(x, ts, bottom=comp + th + tv, label="Скалярные кольца (S: dot+stop)", color="mediumpurple")
    ax.set_title(TITLES[ds])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Общее время, с")
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8)
plt.suptitle("ЛР6 (2D тор + Sendrecv_replace): структура вычислений и коммуникаций", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "cart_comm_breakdown.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"Все 4 графика сохранены в {IMG_DIR}")