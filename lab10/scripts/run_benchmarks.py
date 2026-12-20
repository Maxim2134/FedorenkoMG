import subprocess
import sys
import time
from pathlib import Path

LAB10_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = LAB10_DIR / "src"
OUT_CSV = LAB10_DIR / "data" / "lab10_results.csv"

if OUT_CSV.exists():
    OUT_CSV.unlink()

configs = [
    # Основная сетка из требований к отчёту (усреднение по 3 запускам)
    (200, 200, 4000, 3, (2, 4, 8, 9, 16)),
    # Увеличенная сетка для анализа масштабируемости (устойчивая: CFL ~ 0.42)
    (400, 400, 6000, 2, (2, 4, 8, 9, 16)),
]

tasks = []
for Nx, Ny, M, reps, procs_list in configs:
    tasks.append((
        f"seq_vec | {Nx}x{Ny} M={M} | p=1",
        [
            sys.executable, str(SRC_DIR / "heat2d_seq.py"),
            "--Nx", str(Nx), "--Ny", str(Ny), "--M", str(M),
            "--repeats", str(reps), "--csv", str(OUT_CSV),
        ],
    ))
    for script_name in ("heat2d_1d.py", "heat2d_2d.py"):
        for p in procs_list:
            tasks.append((
                f"{script_name} | {Nx}x{Ny} M={M} | p={p}",
                [
                    "mpiexec", "-n", str(p),
                    sys.executable, str(SRC_DIR / script_name),
                    "--Nx", str(Nx), "--Ny", str(Ny), "--M", str(M),
                    "--repeats", str(reps), "--csv", str(OUT_CSV),
                ],
            ))

print(f"Всего запланировано конфигураций: {len(tasks)}. Старт...\n")
t_all = time.perf_counter()

try:
    for idx, (desc, cmd) in enumerate(tasks, 1):
        print(f"=== [{idx}/{len(tasks)}] {desc} ===", flush=True)
        res = subprocess.run(cmd, cwd=LAB10_DIR)
        if res.returncode != 0:
            print(f"!!! Ошибка (код {res.returncode}) на задаче: {desc}", flush=True)
except KeyboardInterrupt:
    print("\nПрервано пользователем. Завершённые замеры сохранены в CSV.")

print(f"\nГотово за {(time.perf_counter() - t_all) / 60:.1f} мин. Файл: {OUT_CSV}")