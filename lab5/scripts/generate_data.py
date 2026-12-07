from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

M, N = 1000, 500  # Не делятся нацело на 3 (для проверки сетки 3x3 при p=9)

rng = np.random.default_rng(42)
A = rng.standard_normal((M, N)).astype(np.float64)
x = np.sin(np.linspace(0, 3 * np.pi, N, dtype=np.float64))
b = (A @ x + 0.01 * rng.standard_normal(M)).astype(np.float64)

with open(DATA_DIR / "in.dat", "w", encoding="utf-8") as f:
    f.write(f"{M}\n{N}\n")

np.savetxt(DATA_DIR / "AData.dat", A.ravel(), fmt="%.8f")
np.savetxt(DATA_DIR / "xData.dat", x, fmt="%.8f")
np.savetxt(DATA_DIR / "bData.dat", b, fmt="%.8f")

print(f"Файлы созданы в {DATA_DIR}: A=({M}x{N}), x=({N}), b=({M})")