import subprocess
import sys
import time
from pathlib import Path

LAB8_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = LAB8_DIR / "src"
OUT_CSV = LAB8_DIR / "data" / "lab8_results.csv"

if OUT_CSV.exists():
    OUT_CSV.unlink()

N, M = 800, 300_000
PROCS = (2, 4, 8, 16)

tasks = [
    (
        f"seq_vec | N={N} M={M} | p=1",
        [sys.executable, str(SRC_DIR / "heat_seq.py"), "--N", str(N), "--M", str(M), "--csv", str(OUT_CSV)],
    )
]

for script_name, extra_args in (
    ("heat_scatter_gather.py", []),
    ("heat_sendrecv.py", []),
    ("heat_sendrecv_opt.py", ["--halo", "16"]),
):
    for p in PROCS:
        tasks.append((
            f"{script_name} | N={N} M={M} | p={p}",
            [
                "mpiexec", "-n", str(p),
                sys.executable, str(SRC_DIR / script_name),
                "--N", str(N), "--M", str(M),
                *extra_args,
                "--csv", str(OUT_CSV),
            ],
        ))

print(f"Всего запланировано прогонов: {len(tasks)} (N={N}, M={M}). Старт...\n")
t_all = time.perf_counter()

try:
    for idx, (desc, cmd) in enumerate(tasks, 1):
        print(f"=== [{idx}/{len(tasks)}] {desc} ===", flush=True)
        res = subprocess.run(cmd, cwd=LAB8_DIR)
        if res.returncode != 0:
            print(f"!!! Ошибка (код {res.returncode}) на задаче: {desc}", flush=True)
except KeyboardInterrupt:
    print("\nПрервано пользователем. Завершённые замеры сохранены в CSV.")

print(f"\nГотово за {(time.perf_counter() - t_all) / 60:.1f} мин. Файл: {OUT_CSV}")