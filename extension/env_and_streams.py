import os
import sys
import types
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def setup_baseline_environment(notebook_path: Path):
    """
    Stubs the unpublished module, configures sys.path, 
    and sets the results working directory.
    """
    ROOT = notebook_path.resolve().parent
    BASELINE = ROOT / "baseline"
    OUT = ROOT / "results" / "baseline"
    OUT.mkdir(parents=True, exist_ok=True)

    # Placeholder for the unpublished module
    stub = types.ModuleType("enfs_uni0_evolving")
    class ENFSUni0Evolving:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError("enfs_uni0_evolving is not in the public baseline")
    
    stub.ENFSUni0Evolving = ENFSUni0Evolving
    sys.modules["enfs_uni0_evolving"] = stub

    if str(BASELINE) not in sys.path:
        sys.path.insert(0, str(BASELINE))
    os.chdir(OUT)
    
    return ROOT, OUT

def load_and_inspect_streams(sota_module, ablation_module, experiment_mode="complete"):
    """
    Loads all datasets across baseline modules and returns an inventory DataFrame.
    """
    stream_arrays = {}
    stream_rows = []
    
    all_dataset_names = dict.fromkeys([*sota_module.DATASETS_ALL, *ablation_module.DATASETS_ALL])
    
    for name in all_dataset_names:
        module = sota_module if name in sota_module.DATASETS_ALL else ablation_module
        X_raw, y, feature_names = module.load_stream_to_numpy(
            module.DATASETS_ALL[name], 
            n_max=module.get_n_max_for_dataset(name, experiment_mode)
        )
        scaled = module.min_max_scale(X_raw)
        X = scaled[0] if module is sota_module else scaled
        stream_arrays[name] = (X_raw, X, y, feature_names, module)
        
        classes, _ = np.unique(y, return_counts=True)
        stream_rows.append({
            "dataset": name,
            "shape": str(X_raw.shape),
            "N": len(y),
            "n_features": X_raw.shape[1],
            "n_classes": len(classes),
            "min_scaled": X.min(),
            "max_scaled": X.max()
        })
        
    return stream_arrays, pd.DataFrame(stream_rows)

def plot_rolling_classes(name, stream_tuple, output_dir, rolling_window=200):
    """
    Plots rolling class proportions for a single stream.
    """
    _, _, y, _, module = stream_tuple
    fig, ax = plt.subplots(figsize=(9, 3))
    for cls in np.unique(y):
        proportions = pd.Series((y == cls).astype(float)).rolling(rolling_window, min_periods=1).mean()
        ax.plot(np.arange(len(y)), proportions, label=f"class {cls}")
    
    module._draw_drift_markers(ax, name)
    ax.set(title=name, xlabel="Time step (zero-based)", ylabel="Rolling class proportion", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    
    path = output_dir / f"{name}_rolling_classes.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path