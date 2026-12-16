# Project environment: IV surface dynamics & delta hedging

Everyone uses the **same Python 3.11 environment** with the same pinned library versions, so code behaves the same on every branch and every computer.

> 🇮🇹 **In breve:** copia questi 4 file nella cartella principale del repository, poi segui l'Opzione A (conda) oppure l'Opzione B (venv). Alla fine lancia `python check_env.py`: se stampa "All good!" è tutto pronto.

## Files

| File | What it is |
|---|---|
| `environment.yml` | conda recipe (Python 3.11 + the packages in `requirements.txt`) |
| `requirements.txt` | pinned package list (used by both conda and pip) |
| `check_env.py` | checks that everything is installed and works |
| `README.md` | this file |

Put all four files in the **root of the repository** and commit them, so every branch has them.

Packages: numpy, pandas, pyarrow, scipy, scikit-learn, statsmodels, PyTorch (CPU), matplotlib, jupyterlab, tqdm.

---

## Option A: conda (recommended)

1. Install [Miniforge](https://github.com/conda-forge/miniforge) (or Miniconda/Anaconda if you already have it).
2. Open a terminal (on Windows: "Miniforge Prompt") in the repository folder.
3. Create the environment (takes a few minutes the first time):
   ```bash
   conda env create -f environment.yml
   ```
4. Activate it (do this every time you open a new terminal):
   ```bash
   conda activate ivsurf
   ```

## Option B: plain Python + venv

1. Install **Python 3.11** from [python.org](https://www.python.org/downloads/).
2. In the repository folder, create and activate a virtual environment:
   ```bash
   # macOS / Linux
   python3.11 -m venv .venv
   source .venv/bin/activate

   # Windows (PowerShell)
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. Install the packages:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

Add `.venv/` to `.gitignore` so the environment itself is not committed.

---

## Verify the install

With the environment active:

```bash
python check_env.py
# optionally also test loading the dataset:
python check_env.py data/option_dataset.parquet.gzip
```

You should see `OK` next to each package and **All good!** at the end.

## Load the dataset

```python
import pandas as pd

df = pd.read_parquet("data/option_dataset.parquet.gzip")   # adjust the path
print(df.shape)
df.head()
```

The `.gzip` ending is just the compression used inside the parquet file; pandas (with pyarrow) reads it directly, no unzipping needed. Keep the data file out of git (add it to `.gitignore`) if it is large.

## Start Jupyter

```bash
jupyter lab
```

Notebooks automatically use the active environment.

---

## Changing the environment

If someone needs a new library:

1. Add it with a pinned version to `requirements.txt` (e.g. `seaborn==0.13.2`).
2. Commit the change and tell the others.
3. Everyone updates:
   - conda: `conda env update -f environment.yml --prune`
   - venv: `pip install -r requirements.txt`

## Notes

- **GPU (optional):** the default is CPU-only PyTorch (smaller and works everywhere). On a machine with an NVIDIA GPU, install the environment as above, then replace torch with the CUDA build using the command from the [PyTorch install page](https://pytorch.org/get-started/locally/) (keep version 2.15.0). Don't commit that change.
- **Apple Silicon Macs:** works as is; PyTorch can use the Mac GPU via `torch.device("mps")`.
- **Start from scratch:** `conda env remove -n ivsurf` (or delete the `.venv` folder) and repeat the install.
