import subprocess
import sys
import time
from pathlib import Path

LAB7_DIR = Path(__file__).resolve().parent.parent
BENCH_SCRIPT = LAB7_DIR / "src" / "tdma_bench.py"
OUT_CSV = LAB7_DIR / "data" / "lab7_results.csv"

if OUT_CSV.exists():
    OUT_CSV.unlink()

tasks = []
for n in (100, 1000, 10_000, 100_000, 500_000, 1_000_000):
    for procs in (1, 2, 4, 8, 16):
        tasks.append((
            f"N={n} | p={procs}",
            [
                "mpiexec", "-n", str(procs),
                sys.executable, str(BENCH_SCRIPT),
                "--N", str(n),
                "--repeats", "5",
                "--csv", str(OUT_CSV),
            ],
        ))

print(f"Всего запланировано конфигураций: {len(tasks)} (по 5 повторений). Старт...\n")
t_all = time.perf_counter()

try:
    for idx, (desc, cmd) in enumerate(tasks, 1):
        print(f"=== [{idx}/{len(tasks)}] {desc} ===", flush=True)
        res = subprocess.run(cmd, cwd=LAB7_DIR)
        if res.returncode != 0:
            print(f"!!! Ошибка (код {res.returncode}) на задаче: {desc}", flush=True)
except KeyboardInterrupt:
    print("\nПрервано пользователем. Завершённые замеры сохранены в CSV.")

print(f"\nГотово за {(time.perf_counter() - t_all) / 60:.1f} мин. Файл: {OUT_CSV}")