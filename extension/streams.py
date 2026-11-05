import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time


def load_and_inspect_streams(sota_module, ablation_module, experiment_mode="complete"):
    """
    Loads all datasets across baseline modules and returns an inventory DataFrame.
    """
    stream_arrays = {}
    stream_rows, class_rows, feature_rows = [], [], []
    
    all_dataset_names = dict.fromkeys([*sota_module.DATASETS_ALL, *ablation_module.DATASETS_ALL])
    
    for name in all_dataset_names:
        module = sota_module if name in sota_module.DATASETS_ALL else ablation_module
        start = time.perf_counter()
        X_raw, y, feature_names = module.load_stream_to_numpy(
            module.DATASETS_ALL[name], 
            n_max=module.get_n_max_for_dataset(name, experiment_mode)
        )
        scaled = module.min_max_scale(X_raw)
        X = scaled[0] if module is sota_module else scaled
        stream_arrays[name] = (X_raw, X, y, feature_names, module)
        
        classes, counts = np.unique(y, return_counts=True)
        stream_rows.append({
            "dataset": name,
            "shape": str(X_raw.shape),
            "N": len(y),
            "n_features": X_raw.shape[1],
            "n_classes": len(classes),
            "nan_raw": int(np.isnan(X_raw).sum()),
            "nan_scaled": int(np.isnan(X).sum()),
            "min_raw": X_raw.min(),
            "max_raw": X_raw.max(),
            "min_scaled": X.min(),
            "max_scaled": X.max(),
            "load_and_scale_time_s": time.perf_counter() - start,
        })

        class_rows.extend([{
            "dataset": name,
            "class": int(c),
            "count": int(k),
            "proportion": float(k/len(y))
        } for c, k in zip(classes, counts)])

        feature_rows.extend([{
            "dataset": name,
            "feature": f,
            "min_raw": X_raw[:, i].min(),
            "max_raw": X_raw[:, i].max(),
            "min_scaled": X[:, i].min(),
            "max_scaled": X[:, i].max(),
        } for i, f in enumerate(feature_names)])

        stream_table = pd.DataFrame(stream_rows)
        class_table = pd.DataFrame(class_rows)
        feature_table = pd.DataFrame(feature_rows)
        
    return stream_arrays, stream_table, class_table, feature_table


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
