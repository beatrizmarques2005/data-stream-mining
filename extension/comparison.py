from pathlib import Path
ROOT = Path.cwd().resolve().parent
BASELINE = ROOT/"baseline"
OUT = ROOT/"results"/"baseline"
OUT.mkdir(parents=True, exist_ok=True)

from river import datasets
from river.datasets import synth   
import numpy as np
import pandas as pd

# DATASET 1: SEA Concepts
def build_abrupt_sea(n_samples=12000, drift_points=(3000, 6000, 9000), seed=42):
    """Abrupt drift stream built by switching SEA concept thresholds at known indices."""
    variants = [0, 1, 2, 3]
    boundaries = [0] + list(drift_points) + [n_samples]
    X_list, y_list = [], []
    for idx in range(len(boundaries) - 1):
        seg_len = boundaries[idx + 1] - boundaries[idx]
        gen = synth.SEA(variant=variants[idx % len(variants)], noise=0.1, seed=seed + idx)
        for x, y in gen.take(seg_len):
            X_list.append(list(x.values()))
            y_list.append(int(y))
    return np.asarray(X_list, dtype=float), np.asarray(y_list, dtype=int)

# DATASET 2: Rotating Hyperplane
def build_gradual_hyperplane(n_samples=12000, seed=42):
    """Gradual drift stream using Rotating Hyperplane (continuous boundary rotation)."""
    gen = synth.Hyperplane(
        seed=seed,
        n_features=6,
        n_drift_features=4,
        mag_change=0.001,
        noise_percentage=0.05,
        sigma=0.1,
    )
    X_list, y_list = [], []
    for x, y in gen.take(n_samples):
        X_list.append(list(x.values()))
        y_list.append(int(y))
    return np.asarray(X_list, dtype=float), np.asarray(y_list, dtype=int)

# DATASET 3: STAGGER Concepts

# DATASET 4. Sine1 / Sine2
def build_recurring_sine(n_samples=12000, drift_points=(3000, 6000, 9000), seed=42):
    """Recurring drift stream cycling Sine classification functions: F0 -> F1 -> F0 -> F1."""
    functions = [0, 1, 0, 1]
    boundaries = [0] + list(drift_points) + [n_samples]
    X_list, y_list = [], []
    for idx in range(len(boundaries) - 1):
        seg_len = boundaries[idx + 1] - boundaries[idx]
        gen = synth.Sine(classification_function=functions[idx % len(functions)], balance_classes=True, seed=seed + idx)
        for x, y in gen.take(seg_len):
            X_list.append(list(x.values()))
            y_list.append(int(y))
    return np.asarray(X_list, dtype=float), np.asarray(y_list, dtype=int)

# DATASET 5: ElecReal2
def load_elecreal2(root_dir=ROOT):
    """Load ElecReal2 (elec2) from local repo if available, otherwise from River."""
    # Check common baseline/data paths first
    candidates = list(root_dir.rglob("*elec*2*.csv")) + list(root_dir.rglob("*elec*2*.arff"))
    if candidates:
        path = candidates[0]
        print(f"Loading local ElecReal2 file: {path}")
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            X = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
            y_raw = df.iloc[:, -1]
            y = pd.factorize(y_raw)[0].astype(int)
            return X, y

    print("Loading ElecReal2 via river.datasets.Elec2()...")
    X_list, y_list = [], []
    for x, y in datasets.Elec2():
        # Convert categorical 'day' feature if present to numeric
        row = [float(v) if isinstance(v, (int, float, np.number)) else float(hash(v) % 7) for v in x.values()]
        X_list.append(row)
        y_list.append(int(y))
    return np.asarray(X_list, dtype=float), np.asarray(y_list, dtype=int)