import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

LAB10_DIR = Path(__file__).resolve().parent.parent
SNAP_PATH = LAB10_DIR / "data" / "results_50_500.npz"
CSV_PATH = LAB10_DIR / "data" / "lab10_results.csv"
IMG_DIR = LAB10_DIR / "images"
IMG_DIR.mkdir(exist_ok=True)

# 1. Верификация решения: 4 среза по времени + анимация .gif
snap = np.load(SNAP_PATH)
x = snap["x"]
y = snap["y"]
t_hist = snap["t"]
u_hist = snap["u"]
vmin, vmax = float(u_hist.min()), float(u_hist.max())

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
frame_ids = np.linspace(0, len(t_hist) - 1, 4, dtype=int)
im = None
for ax, fid in zip(axes, frame_ids):
    im = ax.imshow(
        u_hist[fid].T,
        origin="lower",
        extent=[x[0], x[-1], y[0], y[-1]],
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(f"t = {t_hist[fid]:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
fig.colorbar(im, ax=axes, shrink=0.85, label="u(x, y, t)")
fig.suptitle("Верификация 2D уравнения теплопроводности (50×50, M=500)", fontsize=13)
plt.savefig(IMG_DIR / "solution_2d_snapshots.png", dpi=150, bbox_inches="tight")
plt.close()

# Построение анимации GIF (требование Части 1)
try:
    fig_a, ax_a = plt.subplots(figsize=(5.5, 4.8))
    im_a = ax_a.imshow(
        u_hist[0].T,
        origin="lower",
        extent=[x[0], x[-1], y[0], y[-1]],
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
    )
    fig_a.colorbar(im_a, ax=ax_a, label="u(x, y, t)")
    ax_a.set_xlabel("x")
    ax_a.set_ylabel("y")
    title_a = ax_a.set_title(f"2D теплопроводность, t = {t_hist[0]:.2f}")

    anim_frames = np.linspace(0, len(t_hist) - 1, min(50, len(t_hist)), dtype=int)

    def update(frame_idx):
        im_a.set_data(u_hist[frame_idx].T)
        title_a.set_text(f"2D теплопроводность, t = {t_hist[frame_idx]:.2f}")
        return [im_a, title_a]

    ani = FuncAnimation(fig_a, update, frames=anim_frames, interval=100, blit=False)
    ani.save(IMG_DIR / "solution_2d_animation.gif", writer=PillowWriter(fps=12))
    plt.close(fig_a)
    print(f"Анимация сохранена: {IMG_DIR / 'solution_2d_animation.gif'}")
except Exception as exc:
    print(f"Не удалось сохранить GIF (установите pillow, если нужна анимация): {exc}")

# Загрузка результатов бенчмарка: data[(Nx, Ny, M)][version] = sorted rows
data = defaultdict(lambda: defaultdict(list))
with open(CSV_PATH, "r", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        key = (int(r["Nx"]), int(r["Ny"]), int(r["M"]))
        data[key][r["version"]].append({
            "procs": int(r["procs"]),
            "grid": r["grid"],
            "t_total": float(r["t_total"]),
            "t_std": float(r["t_std"]),
            "t_comp": float(r["t_comp"]),
            "t_comm": float(r["t_comm"]),
            "t_comm_x": float(r["t_comm_x"]),
            "t_comm_y": float(r["t_comm_y"]),
        })

for k in data:
    for v in data[k]:
        data[k][v].sort(key=lambda item: item["procs"])


def plot_scaling(grid_key, title_prefix, out_name):
    t1 = data[grid_key]["seq_vec"][0]["t_total"]
    procs_all = [1, 2, 4, 8, 9, 16]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for v_key, v_label, fmt, color in (
        ("1d", "1D-декомпозиция (линейка)", "o-", "tab:blue"),
        ("2d", "2D-декомпозиция (сетка)", "^-", "tab:green"),
    ):
        rs = data[grid_key][v_key]
        p = [1] + [r["procs"] for r in rs]
        t = [t1] + [r["t_total"] for r in rs]
        t_err = [0.0] + [r["t_std"] for r in rs]
        sp = [t1 / ti for ti in t]
        eff = [s / pi for s, pi in zip(sp, p)]

        axes[0].errorbar(p, t, yerr=t_err, fmt=fmt, color=color, capsize=3, linewidth=1.8, label=v_label)
        axes[1].plot(p, sp, fmt, color=color, linewidth=1.8, label=v_label)
        axes[2].plot(p, eff, fmt, color=color, linewidth=1.8, label=v_label)

    axes[1].plot(procs_all, procs_all, "k--", alpha=0.55, label="Идеальное (S = p)")
    axes[2].axhline(1.0, linestyle="--", color="gray", label="Идеальная (E = 1.0)")

    axes[0].set_title("Время выполнения")
    axes[0].set_ylabel("Время, с")
    axes[1].set_title("Ускорение S = T₁ / Tₚ")
    axes[1].set_ylabel("Ускорение S")
    axes[2].set_title("Эффективность E = S / p")
    axes[2].set_ylabel("Эффективность E")

    for ax in axes:
        ax.set_xlabel("Количество процессов (p)")
        ax.set_xticks(procs_all)
        ax.grid(True, alpha=0.4)
        ax.legend(fontsize=8.5)

    plt.suptitle(f"{title_prefix}: 1D vs 2D декомпозиция", fontsize=13)
    plt.tight_layout()
    plt.savefig(IMG_DIR / out_name, dpi=150, bbox_inches="tight")
    plt.close()


# 2 и 3. Графики масштабируемости для 200x200 и 400x400
plot_scaling((200, 200, 4000), "Основная сетка 200×200 (M = 4000)", "scaling_200x200.png")
plot_scaling((400, 400, 6000), "Крупная сетка 400×400 (M = 6000)", "scaling_400x400.png")

# 4. Разбор вычислений и коммуникаций (1D vs 2D) для обеих сеток
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
procs_par = [2, 4, 8, 9, 16]
x_idx = np.arange(len(procs_par))

panel_specs = [
    (axes[0, 0], (200, 200, 4000), "1d", "200×200 (M=4000) — 1D декомпозиция"),
    (axes[0, 1], (200, 200, 4000), "2d", "200×200 (M=4000) — 2D декомпозиция"),
    (axes[1, 0], (400, 400, 6000), "1d", "400×400 (M=6000) — 1D декомпозиция"),
    (axes[1, 1], (400, 400, 6000), "2d", "400×400 (M=6000) — 2D декомпозиция"),
]

for ax, key, ver, title in panel_specs:
    rs = data[key][ver]
    comp = np.array([r["t_comp"] for r in rs])
    comm = np.array([r["t_comm"] for r in rs])
    labels = [f"p={r['procs']}\n({r['grid']})" for r in rs]

    ax.bar(x_idx, comp, label="Вычисления (comp)", color="steelblue")
    ax.bar(x_idx, comm, bottom=comp, label="Коммуникации MPI (comm)", color="crimson")
    ax.set_title(title, fontsize=10.5)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Время, с")
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8.5)

plt.suptitle("Структура затрат времени: локальные вычисления и обмены Sendrecv", fontsize=13)
plt.tight_layout()
plt.savefig(IMG_DIR / "comm_breakdown.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"Все 4 графика сохранены в {IMG_DIR}")