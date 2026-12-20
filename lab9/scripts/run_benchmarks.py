import subprocess
import sys
import time
from pathlib import Path

LAB9_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = LAB9_DIR / "src"
OUT_CSV = LAB9_DIR / "data" / "lab9_results.csv"

if OUT_CSV.exists():
    OUT_CSV.unlink()

configs = [
    # Основной тест из требований отчёта (N=20000, M=5000)
    (20_000, 5_000, (2, 4, 8, 16)),
    # Дополнительные тесты для анализа влияния N и M (Часть 3.3)
    (2_000, 500, (2, 4, 8)),
    (50_000, 1_000, (2, 4, 8)),
]

tasks = []
for N, M, procs_list in configs:
    tasks.append((
        f"seq_opt | N={N} M={M} | p=1",
        [sys.executable, str(SRC_DIR / "ros1_seq.py"), "--N", str(N), "--M", str(M), "--csv", str(OUT_CSV)],
    ))
    for script_name in ("ros1_parallel.py", "ros1_parallel_opt.py"):
        for p in procs_list:
            tasks.append((
                f"{script_name} | N={N} M={M} | p={p}",
                [
                    "mpiexec", "-n", str(p),
                    sys.executable, str(SRC_DIR / script_name),
                    "--N", str(N), "--M", str(M),
                    "--csv", str(OUT_CSV),
                ],
            ))

print(f"Всего запланировано прогонов: {len(tasks)}. Старт...\n")
t_all = time.perf_counter()

try:
    for idx, (desc, cmd) in enumerate(tasks, 1):
        print(f"=== [{idx}/{len(tasks)}] {desc} ===", flush=True)
        res = subprocess.run(cmd, cwd=LAB9_DIR)
        if res.returncode != 0:
            print(f"!!! Ошибка (код {res.returncode}) на задаче: {desc}", flush=True)
except KeyboardInterrupt:
    print("\nПрервано пользователем. Завершённые замеры сохранены в CSV.")

print(f"\nГотово за {(time.perf_counter() - t_all) / 60:.1f} мин. Файл: {OUT_CSV}")