import subprocess
import sys
import time
from pathlib import Path

LAB5_DIR = Path(__file__).resolve().parent.parent
BENCH_SCRIPT = LAB5_DIR / "src" / "cg_bench_lab5.py"
OUT_CSV = LAB5_DIR / "data" / "lab5_results.csv"

if OUT_CSV.exists():
    OUT_CSV.unlink()

tasks = []
for dataset in ("A", "B", "C", "D"):
    for version in ("2d", "1d_full", "1d_simplified"):
        for procs in (1, 4, 9, 16):
            tasks.append((
                f"set={dataset} | ver={version} | p={procs}",
                [
                    "mpiexec", "-n", str(procs),
                    sys.executable, str(BENCH_SCRIPT),
                    "--version", version,
                    "--set", dataset,
                    "--repeats", "5",
                    "--csv", str(OUT_CSV),
                ],
            ))

print(f"Всего запланировано конфигураций: {len(tasks)} (по 5 запусков на каждую). Старт...\n")
t_all = time.perf_counter()

try:
    for idx, (desc, cmd) in enumerate(tasks, 1):
        print(f"=== [{idx}/{len(tasks)}] {desc} ===", flush=True)
        res = subprocess.run(cmd, cwd=LAB5_DIR)
        if res.returncode != 0:
            print(f"!!! Ошибка (код {res.returncode}) на задаче: {desc}", flush=True)
except KeyboardInterrupt:
    print("\nПрервано пользователем. Завершённые замеры сохранены в CSV.")

print(f"\nГотово за {(time.perf_counter() - t_all) / 60:.1f} мин. Файл: {OUT_CSV}")