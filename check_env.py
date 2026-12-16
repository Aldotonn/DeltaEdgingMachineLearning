"""Quick check that the project environment is installed correctly.

Usage:  python check_env.py  [path/to/option_dataset.parquet.gzip]
"""
import sys
import importlib

PACKAGES = ["numpy", "pandas", "pyarrow", "scipy", "sklearn", "statsmodels",
            "torch", "matplotlib", "jupyterlab", "tqdm"]

print(f"Python {sys.version.split()[0]}")
if sys.version_info[:2] != (3, 11):
    print("  WARNING: expected Python 3.11")

failed = []
for name in PACKAGES:
    try:
        mod = importlib.import_module(name)
        print(f"  OK   {name:<12} {getattr(mod, '__version__', '?')}")
    except Exception as exc:  # noqa: BLE001
        failed.append(name)
        print(f"  FAIL {name:<12} {exc}")

# Small smoke tests
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LinearRegression

x = np.random.default_rng(0).normal(size=(100, 3))
LinearRegression().fit(x, x @ np.array([1.0, -2.0, 0.5]))
torch.nn.Linear(3, 1)(torch.from_numpy(x).float()).sum().backward()
print(f"  torch CUDA available: {torch.cuda.is_available()}")

# Parquet round trip (gzip compression, same format as the dataset)
df = pd.DataFrame({"strike": [90.0, 100.0], "iv": [0.25, 0.20]})
df.to_parquet("_check.parquet.gzip", compression="gzip")
assert pd.read_parquet("_check.parquet.gzip").equals(df)
import os; os.remove("_check.parquet.gzip")
print("  parquet read/write OK")

if len(sys.argv) > 1:
    data = pd.read_parquet(sys.argv[1])
    print(f"  dataset loaded: {data.shape[0]:,} rows x {data.shape[1]} columns")

print("\nAll good!" if not failed else f"\nProblems with: {', '.join(failed)}")
sys.exit(1 if failed else 0)
