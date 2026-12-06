import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def model_list(sota_module):
    """
    Same model order as exp_sota_comparison.main(); the UnimNeuron variants are appended only if importable.
    """
    models = ["ePL", "ePL_plus", "exTS", "Simpl_eTS", "eMG"]
    if sota_module.HAS_UNIM_SAFE:
        models.append("ENF_Unim_Safe")
    if sota_module.HAS_UNIM_PA:
        models.append("ENF_Unim_PA")
    return models


def make_sota_model(sota_module, model_name, n_features, n_classes):
    """
    Same constructor kwargs and evaluator as main() for one model name. Returns (model, eval_fn).
    """
    s = sota_module

    def efs_eval(m, X_, y_, desc):
        return s.prequential_efs(m, X_, y_, warmup=s.WARMUP, batch_evolve=s.BATCH_EVOLVE, desc=desc)

    if model_name == "ENF_Unim_Safe" and s.HAS_UNIM_SAFE:
        model = s.EvolvingNeuroFuzzyUnimSafe(
            n_features=n_features, n_classes=n_classes, max_rules=5,
            safe_threshold=0.07, min_firing_for_update=0.05,
            tau_merge=0.62, drift_sensitivity=0.35)
        return model, s.prequential_nf_generic
    if model_name == "ENF_Unim_PA" and s.HAS_UNIM_PA:
        model = s.EvolvingNeuroFuzzyUnimPA(
            n_features=n_features, n_classes=n_classes, max_rules=5,
            C=0.25, use_PA_I=True, margin_threshold=0.8,
            decay_rate=1e-2, tau_merge=0.68)
        return model, s.prequential_nf_generic
    if model_name == "ePL":
        return s.ePL(), efs_eval
    wrapped = {"ePL_plus": s.ePL_plus, "exTS": s.exTS, "Simpl_eTS": s.Simpl_eTS, "eMG": s.eMG}
    if model_name in wrapped:
        return s.SafeEFSWrapper(wrapped[model_name](), name=model_name), efs_eval
    raise ValueError(f"Model unavailable: {model_name}")


def load_scaled_stream(sota_module, ds_name, mode):
    """
    Baseline loading and min-max scaling for one dataset at the mode's stream limit.
    """
    n_max = sota_module.get_n_max_for_dataset(ds_name, mode)
    X_raw, y, feature_names = sota_module.load_stream_to_numpy(sota_module.DATASETS_ALL[ds_name], n_max=n_max)
    X, _, _ = sota_module.min_max_scale(X_raw)
    return X, y, feature_names


def run_one_sota(sota_module, ds_name, model_name, X, y, feature_names, outdir_ds, mode):
    """
    One (dataset, model) run exactly as the inner loop of main(): evaluate, summarise, print, export rules.
    Returns (summary_entry, res, model).
    """
    n_samples, n_features = X.shape
    n_classes = len(np.unique(y))
    model, eval_fn = make_sota_model(sota_module, model_name, n_features, n_classes)

    t0 = time.time()
    res = eval_fn(model, X, y, desc=f"{model_name} ({ds_name}, mode={mode})")
    exec_time = time.time() - t0

    acc = res["accuracy"]
    n_rules_final = res.get("n_rules_final", -1)
    pred_fallbacks = res.get("pred_fallbacks", 0)
    P_instabilities = res.get("P_instabilities", 0)
    final_acc = float(acc[-1])
    mean_acc = float(acc.mean())

    res["time_s"] = exec_time
    res["N"] = n_samples
    entry = dict(
        acc_final=final_acc,
        acc_mean=mean_acc,
        n_rules_final=float(n_rules_final),
        time_s=float(exec_time),
        pred_fallbacks=int(pred_fallbacks),
        P_instabilities=int(P_instabilities),
        N=int(n_samples),
    )

    print(
        f"[RESULT] mode={mode:8s} | dataset={ds_name:18s} | "
        f"model={model_name:15s} | N={n_samples:5d} | "
        f"Acc_final={final_acc:.4f} | Acc_mean={mean_acc:.4f} | "
        f"Rules_final={n_rules_final} | Time={exec_time:.1f}s | "
        f"Pred_fallbacks={pred_fallbacks} | P_instabilities={P_instabilities}"
    )

    sota_module.export_rules_latex(
        model=model,
        model_name=model_name,
        dataset_outdir=str(outdir_ds),
        feature_names=feature_names,
        max_rules_to_write=5,
        top_features_per_rule=6,
        latex_env="enumerate",
    )
    return entry, res, model


def run_sota_loop(sota_module, models, mode, results_dir):
    """
    Full main() loop: every dataset and model, both original plots per dataset, and the complete-row
    accuracy matrix used for Friedman / post-hoc. Returns (summary, acc_means_for_stats, all_results).
    """
    results_dir = Path(results_dir)
    summary, acc_means_for_stats, all_results = {}, [], {}
    for ds_name in sota_module.DATASETS_ALL:
        print(f"\n=== DATASET: {ds_name} ===")
        X, y, feature_names = load_scaled_stream(sota_module, ds_name, mode)
        outdir_ds = results_dir/ds_name
        outdir_ds.mkdir(parents=True, exist_ok=True)

        results_for_ds = {}
        for model_name in models:
            print(f"  -> Model: {model_name}")
            entry, res, _ = run_one_sota(sota_module, ds_name, model_name, X, y, feature_names, outdir_ds, mode)
            summary[(mode, ds_name, model_name)] = entry
            results_for_ds[model_name] = res

        sota_module.plot_all_models_accuracy(ds_name, results_for_ds, str(outdir_ds))
        sota_module.plot_all_models_rules(ds_name, results_for_ds, str(outdir_ds))
        all_results[ds_name] = results_for_ds

        if all(m in results_for_ds for m in models) and len(models) >= 2:
            acc_means_for_stats.append([float(results_for_ds[m]["accuracy"].mean()) for m in models])
    return summary, acc_means_for_stats, all_results


def summary_to_frame(summary):
    return pd.DataFrame([dict(mode=mode, dataset=ds, model=m, **entry) for (mode, ds, m), entry in summary.items()])


def write_summary_and_stats(sota_module, summary, acc_means_for_stats, models, results_dir):
    """
    Original LaTeX summary and Friedman / post-hoc tables, plus a full-precision CSV (notebook-only extra).
    """
    results_dir = Path(results_dir)
    sota_module.build_latex_table(summary, str(results_dir/"exp_stream_summary.tex"))
    if len(acc_means_for_stats) >= 2 and len(models) >= 2:
        sota_module.build_stats_tables(acc_mean_matrix=np.array(acc_means_for_stats, dtype=float),
                                       model_names=models, outdir=str(results_dir))
    else:
        print("[WARN] Not enough complete rows to run Friedman/posthoc.")
    summary_df = summary_to_frame(summary)
    summary_df.to_csv(results_dir/"exp_stream_summary.csv", index=False)
    return summary_df


def parse_summary_tex(text):
    """
    Reads the rows of an exp_stream_summary.tex written by build_latex_table back into a DataFrame.
    """
    rows = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.rstrip().rstrip("\\").split("&")]
        if len(cells) != 10 or not re.fullmatch(r"\d+", cells[3]):
            continue
        mode, ds, m = cells[:3]
        rows.append(dict(mode=mode, dataset=ds, model=m, N=int(cells[3]), acc_final=float(cells[4]),
                         acc_mean=float(cells[5]), n_rules_final=int(cells[6]), time_s=float(cells[7]),
                         pred_fallbacks=int(cells[8]), P_instabilities=int(cells[9])))
    return pd.DataFrame(rows)


def compare_with_reference(summary_df, reference_df):
    """
    Joins this run with a reference table on (mode, dataset, model). Accuracies are compared at the
    3 decimals the LaTeX table keeps; time_s is shown side by side but not compared.
    """
    merged = summary_df.merge(reference_df, on=["mode", "dataset", "model"], how="outer",
                              suffixes=("", "_ref"), indicator=True)
    for col in ["acc_final", "acc_mean"]:
        as_written = merged[col].map(lambda v: float(f"{v:.3f}") if pd.notna(v) else v)
        merged[f"{col}_match"] = as_written == merged[f"{col}_ref"]
    for col in ["N", "n_rules_final", "pred_fallbacks", "P_instabilities"]:
        merged[f"{col}_match"] = merged[col] == merged[f"{col}_ref"]
    merged["all_match"] = merged.filter(like="_match").all(axis=1) & (merged["_merge"] == "both")
    return merged


def rank_table(summary_df, models):
    """
    Rank of each model per dataset by acc_mean (1 = best, ties averaged), the quantity Friedman ranks.
    """
    acc = summary_df.pivot(index="dataset", columns="model", values="acc_mean")[models]
    ranks = acc.rank(axis=1, ascending=False, method="average")
    ranks.loc["mean_rank"] = ranks.mean()
    return ranks


def cost_table(summary_df, models):
    """
    Per-model mean over datasets of acc_mean, final rule count and runtime.
    """
    return (summary_df.groupby("model")[["acc_mean", "n_rules_final", "time_s"]]
            .mean().loc[models].rename(columns=lambda c: f"mean_{c}"))


def plot_cost(costs, output_dir):
    """
    Mean accuracy against mean runtime (log scale) and mean final rule count, one point per model.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, col, label in [(axes[0], "mean_time_s", "Mean runtime per stream [s] (log)"),
                           (axes[1], "mean_n_rules_final", "Mean final number of rules")]:
        ax.scatter(costs[col], costs["mean_acc_mean"])
        for name, row in costs.iterrows():
            ax.annotate(name, (row[col], row["mean_acc_mean"]), fontsize=8, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel(label)
        ax.grid(alpha=0.3)
    axes[0].set_xscale("log")
    axes[0].set_ylabel("Mean prequential accuracy")
    fig.tight_layout()
    path = Path(output_dir)/"sota_accuracy_vs_cost.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def window_accuracy(results_for_ds, y, window, warmup):
    """
    Accuracy over the last `window` predictions for every model. eFS models predict class 0 during their
    batch warm-up, so those first `warmup` steps are left out (NaN) for them.
    """
    curves = {}
    for name, res in results_for_ds.items():
        correct = pd.Series((np.asarray(res["y_pred"]) == np.asarray(y)).astype(float))
        if not name.startswith("ENF_"):
            correct.iloc[:warmup] = np.nan
        curves[name] = correct.rolling(window, min_periods=window).mean().to_numpy()
    return curves


def plot_window_accuracy(ds_name, curves, window, sota_module, output_dir):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for name, curve in curves.items():
        ax.plot(curve, label=name, linewidth=1, linestyle="-" if name.startswith("ENF_") else "--")
    sota_module._draw_drift_markers(ax, ds_name)
    ax.set_xlabel("Time step")
    ax.set_ylabel(f"Last-{window} accuracy")
    ax.set_title(ds_name)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=4, loc="lower right")
    fig.tight_layout()
    path = Path(output_dir)/f"{ds_name}_last{window}_accuracy_all_models.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path