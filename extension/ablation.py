from pathlib import Path
import os
import sys
import types
ROOT = Path.cwd().resolve().parent
BASELINE = ROOT/"baseline"
OUT = ROOT/"results"/"baseline"
OUT.mkdir(parents=True, exist_ok=True)

# Placeholder for the unpublished module
stub = types.ModuleType("enfs_uni0_evolving")

class ENFSUni0Evolving:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("enfs_uni0_evolving is not in the public baseline")

stub.ENFSUni0Evolving = ENFSUni0Evolving
sys.modules["enfs_uni0_evolving"] = stub
sys.path.insert(0, str(BASELINE))
os.chdir(OUT)

import exp_sota_comparison as sota
import exp_ablation as ablation
EXPERIMENT_MODE = "complete"
sota.EXPERIMENT_MODE = EXPERIMENT_MODE
ablation.EXPERIMENT_MODE = EXPERIMENT_MODE
from exp_ablation import (apply_ablation_patches, enforce_no_w)
from dataclasses import asdict

import numpy as np
import time
from tqdm.auto import tqdm
print("Mode:", EXPERIMENT_MODE, "Root:", ROOT)

def run_one_ablation(ds_name, model_name, model_cls, ab, X, y):
    n_samples, n_features = X.shape
    n_classes = int(len(np.unique(y)))
    label = f"{model_name}-{ab.name}"
    summary_rows, curves_for_plot = [], {}
    apply_ablation_patches(ab)

    # Instantiate with tuned defaults
    if model_name == "ENF_Unim_Safe":
        model = model_cls(
            n_features=n_features,
            n_classes=n_classes,
            max_rules=5,
            safe_threshold=0.07,
            min_firing_for_update=0.05,
            tau_merge=0.62,
            drift_sensitivity=0.35,
        )
    else:
        model = model_cls(
            n_features=n_features,
            n_classes=n_classes,
            max_rules=5,
            C=0.25,
            use_PA_I=True,
            margin_threshold=0.8,
            decay_rate=1e-2,
            tau_merge=0.68,
        )

    # Custom prequential loop to allow NO_W enforcement without altering your main evaluator
    n = len(y)
    correct = np.zeros(n, float)
    acc = np.zeros(n, float)

    t0 = time.time()
    for t in tqdm(range(n), desc=f"{label} ({ds_name})", leave=False):
        x_t = X[t : t + 1]
        yt = int(y[t])

        if t == 0:
            y_hat = 0
        else:
            try:
                yhat_raw = np.asarray(model.predict(x_t)).ravel()
                y_hat = int(yhat_raw[0]) if yhat_raw.size else 0
            except Exception:
                y_hat = 0

        correct[t] = 1.0 if y_hat == yt else 0.0
        acc[t] = correct[: t + 1].mean()

        model.partial_fit(x_t, np.array([yt]))
        if ab.force_no_w:
            enforce_no_w(model)

    exec_time = time.time() - t0

    n_rules_final = len(getattr(model, "rules", []))
    curves_for_plot[label] = acc

    summary_rows.append(
        dict(
            mode=EXPERIMENT_MODE,
            dataset=ds_name,
            model=model_name,
            ablation=ab.name,
            N=n_samples,
            acc_final=float(acc[-1]),
            acc_mean=float(acc.mean()),
            n_rules_final=int(n_rules_final),
            time_s=float(exec_time),
        )
    )

    print(
        f"     [RESULT] Acc_final={acc[-1]:.4f} | Acc_mean={acc.mean():.4f} | Rules_final={n_rules_final} | Time={exec_time:.1f}s"
    )
    return summary_rows[-1], acc, model