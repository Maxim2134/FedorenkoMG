import subprocess
import sys
import time
from pathlib import Path

LAB4_DIR = Path(__file__).resolve().parent.parent
BENCH_SCRIPT = LAB4_DIR / "src" / "cg_bench.py"
STRONG_CSV = LAB4_DIR / "data" / "strong_results.csv"
WEAK_CSV = LAB4_DIR / "data" / "weak_results.csv"

# Удаляем старые CSV, чтобы не дублировать строки при перезапуске
for csv_file in (STRONG_CSV, WEAK_CSV):
    if csv_file.exists():
        csv_file.unlink()

tasks = []

# Части 1 и 2: Сильная масштабируемость + оптимизированная версия
for dataset in ("A", "B", "C"):
    for version in ("full", "simplified", "optimized"):
        for procs in (1, 2, 4, 8, 16, 32):
            tasks.append((
                f"Strong | set={dataset} | ver={version} | p={procs}",
                [
                    "mpiexec", "-n", str(procs),
                    sys.executable, str(BENCH_SCRIPT),
                    "--version", version,
                    "--set", dataset,
                    "--scale", "0.1",
                    "--csv", str(STRONG_CSV),
                ],
            ))

# Часть 3: Слабая масштабируемость (постоянная нагрузка 100 000 строк на процесс, N=500)
for version in ("full", "simplified"):
    for procs in (1, 2, 4, 8, 16):
        tasks.append((
            f"Weak   | M/p=100k N=500 | ver={version} | p={procs}",
            [
                "mpiexec", "-n", str(procs),
                sys.executable, str(BENCH_SCRIPT),
                "--version", version,
                "--weak",
                "--M_per_proc", "100000",
                "--N", "500",
                "--csv", str(WEAK_CSV),
            ],
        ))

print(f"Всего запланировано прогонов: {len(tasks)}. Старт...\n")
t_all = time.perf_counter()

try:
    for idx, (desc, cmd) in enumerate(tasks, 1):
        print(f"=== [{idx}/{len(tasks)}] {desc} ===", flush=True)
        res = subprocess.run(cmd, cwd=LAB4_DIR)
        if res.returncode != 0:
            print(f"!!! Ошибка (код {res.returncode}) на задаче: {desc}", flush=True)
except KeyboardInterrupt:
    print("\nПрервано пользователем. Завершённые замеры уже сохранены в CSV.")

elapsed = time.perf_counter() - t_all
print(f"\nГотово за {elapsed / 60:.1f} мин.")
print(f"Результаты:\n  {STRONG_CSV}\n  {WEAK_CSV}")