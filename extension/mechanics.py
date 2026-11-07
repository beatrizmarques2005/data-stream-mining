import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from tqdm.auto import tqdm


def predict_like_baseline(model, x_t, t):
    """
    Same prediction rule as prequential_nf_generic: class 0 at t=0, fallback to 0 if predict fails.
    """
    if t == 0:
        return 0, False
    try:
        raw = np.asarray(model.predict(x_t)).ravel()
        if raw.size == 0 or not np.isfinite(raw[0]):
            raise FloatingPointError
        return int(raw[0]), False
    except Exception:
        return 0, True


def learn_and_log(model, x_t, yt):
    """
    Calls the original partial_fit once and records the structural action on the rule base.
    """
    before = list(model.rules)
    before_support = [r.support for r in before]

    start = time.perf_counter()
    model.partial_fit(x_t, np.array([yt]))
    update_s = time.perf_counter() - start

    after = list(model.rules)
    kept = [any(b is r for r in after) for b in before]
    new_rules = [r for r in after if not any(r is b for b in before)]
    absorbed = [b for b, s, k in zip(before, before_support, kept) if k and b.support != s]

    if absorbed:
        action = "update_existing"
    elif new_rules:
        action = "create_kept"
    else:
        action = "create_discarded"

    return {
        "action": action,
        "removed_existing": int(sum(not k for k in kept)),
        "n_rules": len(after),
        "update_s": update_s,
    }


def run_manual_events(models, X, y, n_events=20):
    """
    Predict -> evaluate -> update for the first n_events, one row per model and event.
    """
    rows = []
    for model_name, model in models.items():
        correct = []
        for t in range(min(n_events, len(y))):
            x_t, yt = X[t:t+1], int(y[t])
            y_hat, fallback = predict_like_baseline(model, x_t, t)
            correct.append(float(y_hat == yt))
            log = learn_and_log(model, x_t, yt)
            rows.append({
                "model": model_name,
                "t": t,
                "prediction": y_hat,
                "label": yt,
                "correct": correct[-1],
                "accuracy": np.mean(correct),
                "action": log["action"],
                "removed_existing": log["removed_existing"],
                "n_rules": log["n_rules"],
                "fallback": fallback,
            })
    return pd.DataFrame(rows)


def trace_observation(model, x, feature_names, sota_module, enf_module):
    """
    Follows one observation through the rules without updating the model:
    membership -> contribution h -> regime -> activation -> class output.
    """
    rule_rows = []
    for i, r in enumerate(model.rules):
        a = enf_module.gaussian_membership(x, r.center, r.sigma)
        h = r.w * a + (1 - r.w) * model.e
        regime, rho = sota_module._unim_regime_and_rho(h, model.e)
        rule_rows.append({
            "rule": i,
            "support": r.support,
            "sigma": r.sigma,
            "mean_membership_a": a.mean(),
            "regime": regime,
            "rho": rho,
            "activation": enf_module.unim_aggregate(h, model.e),
        })
    rules = pd.DataFrame(rule_rows)
    total = rules["activation"].sum()
    rules["normalised_activation"] = rules["activation"] / total if total > 0 else rules["activation"]

    top = int(rules["activation"].idxmax())
    r = model.rules[top]
    a = enf_module.gaussian_membership(x, r.center, r.sigma)
    features = pd.DataFrame({
        "feature": feature_names,
        "x": x,
        "center": r.center,
        "membership_a": a,
        "weight_w": r.w,
        "contribution_h": r.w * a + (1 - r.w) * model.e,
    })

    weights = rules["normalised_activation"].to_numpy()
    class_cols = [f"class_{c}" for c in range(model.n_classes)]
    rule_index = [f"rule_{i}" for i in range(len(model.rules))]
    if hasattr(model, "W"):
        phi = np.r_[1.0, weights]
        contributions = pd.DataFrame(phi[:, None] * model.W, columns=class_cols, index=["bias"] + rule_index)
    else:
        contributions = pd.DataFrame([w_r * rule.class_probs() for w_r, rule in zip(weights, model.rules)],
                                     columns=class_cols, index=rule_index)

    output = contributions.sum(axis=0)
    assert int(np.argmax(output.to_numpy())) == int(model.predict(x[None, :])[0]), "trace differs from predict()"

    return {"rules": rules, "top_rule": top, "features": features, "contributions": contributions, "output": output}


def online_majority_predictions(y, n_classes):
    """
    Online Majority (Week 4) under the baseline convention: class 0 at t=0, then the most frequent class so far.
    """
    counts = np.zeros(n_classes, dtype=int)
    y_pred = np.zeros(len(y), dtype=int)
    for t, yt in enumerate(y):
        y_pred[t] = int(np.argmax(counts)) if t > 0 else 0
        counts[int(yt)] += 1
    return y_pred


def accuracy_curves(predictions, y, window):
    """
    Cumulative and last-window accuracy for each model.
    """
    curves = {}
    for name, y_pred in predictions.items():
        correct = pd.Series((y_pred == y).astype(float))
        curves[name] = pd.DataFrame({
            "cumulative_accuracy": correct.expanding().mean(),
            "window_accuracy": correct.rolling(window, min_periods=1).mean(),
        })
    return curves


def plot_accuracy_curves(name, curves, window, sota_module, output_dir):
    """
    Plots cumulative vs last-window accuracy for all models.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, metric, title in zip(axes, ["cumulative_accuracy", "window_accuracy"],
                                 ["Cumulative accuracy", f"Last-{window} accuracy"]):
        for model_name, df in curves.items():
            ax.plot(df.index, df[metric], label=model_name,
                    linestyle="--" if model_name == "Online_Majority" else "-")
        sota_module._draw_drift_markers(ax, name)
        ax.set(title=f"{title} — {name}", xlabel="Time step", ylim=(0, 1.02))
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    fig.tight_layout()

    path = output_dir / f"{name}_cumulative_vs_window_accuracy.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def confusion_matrix(y_true, y_pred, n_classes):
    """
    Rows: true class, columns: predicted class.
    """
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1
    return cm


def per_class_scores(cm):
    """
    Precision, recall and F1 per class (Week 4 definitions: a class never predicted gets precision 0).
    """
    rows = []
    for c in range(cm.shape[0]):
        tp, predicted, actual = cm[c, c], cm[:, c].sum(), cm[c, :].sum()
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({"class": c, "precision": precision, "recall": recall, "f1": f1, "support": int(actual)})
    return pd.DataFrame(rows).set_index("class")


def performance_summary(predictions, y, n_classes, curves, window):
    """
    Confusion matrices, per-class scores and one summary row per model.
    """
    matrices, scores, rows = {}, {}, []
    for name, y_pred in predictions.items():
        cm = confusion_matrix(y, y_pred, n_classes)
        matrices[name] = cm
        scores[name] = per_class_scores(cm)
        rows.append({
            "model": name,
            "accuracy": np.trace(cm) / cm.sum(),
            "macro_f1": scores[name]["f1"].mean(),
            f"final_last_{window}_accuracy": curves[name]["window_accuracy"].iloc[-1],
            f"min_last_{window}_accuracy": curves[name]["window_accuracy"].iloc[window - 1:].min(),
        })
    return matrices, scores, pd.DataFrame(rows).set_index("model")


def plot_confusion_matrices(name, matrices, output_dir):
    """
    One confusion matrix per model.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.2 * len(matrices), 3.8))
    for ax, (model_name, cm) in zip(np.atleast_1d(axes), matrices.items()):
        n = cm.shape[0]
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set(xlabel="Predicted class", ylabel="True class", title=model_name)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.suptitle(name)
    fig.tight_layout()

    path = output_dir / f"{name}_confusion_matrices.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def replay_with_event_log(models, X, y, reference_results):
    """
    Replays the stream on fresh models, logging every structural action and timing only the
    original predict / partial_fit calls. Checks parity with the original evaluator.
    """
    event_logs, cost_rows = {}, []
    for model_name, model in models.items():
        rows, y_pred, predict_s = [], np.zeros(len(y), dtype=int), 0.0
        for t in tqdm(range(len(y)), desc=f"Event log {model_name}", leave=False):
            x_t, yt = X[t:t+1], int(y[t])
            start = time.perf_counter()
            y_pred[t], _ = predict_like_baseline(model, x_t, t)
            predict_s += time.perf_counter() - start
            rows.append({"t": t, **learn_and_log(model, x_t, yt)})
        log_df = pd.DataFrame(rows)
        event_logs[model_name] = log_df

        assert np.array_equal(y_pred, reference_results[model_name]["y_pred"]), "replay predictions differ"
        assert np.array_equal(log_df["n_rules"].to_numpy(), reference_results[model_name]["n_rules_time"]), "replay rule counts differ"

        cost_rows.append({
            "model": model_name,
            "prediction_ms/event": 1e3 * predict_s / len(y),
            "update_ms/event": 1e3 * log_df["update_s"].sum() / len(y),
        })
    return event_logs, pd.DataFrame(cost_rows).set_index("model")


def structural_event_counts(event_logs):
    """
    Number of updates per structural action, plus deletions of existing rules.
    """
    counts = pd.DataFrame({name: log["action"].value_counts() for name, log in event_logs.items()}).fillna(0).astype(int).T
    counts["removed_existing"] = [int(log["removed_existing"].sum()) for log in event_logs.values()]
    return counts


def plot_structural_events(name, event_logs, sota_module, output_dir):
    """
    Cumulative structural events over time (update_existing not plotted).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(event_logs), figsize=(6.5 * len(event_logs), 3.8))
    for ax, (model_name, log) in zip(np.atleast_1d(axes), event_logs.items()):
        for action in ["create_kept", "create_discarded"]:
            ax.plot(log["t"], (log["action"] == action).cumsum(), label=action)
        ax.plot(log["t"], log["removed_existing"].cumsum(), label="removed_existing")
        sota_module._draw_drift_markers(ax, name)
        ax.set(title=model_name, xlabel="Time step", ylabel="Cumulative count")
        ax.legend()
    fig.suptitle(name)
    fig.tight_layout()

    path = output_dir / f"{name}_structural_events.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def build_error_signal(results, y):
    """
    Label, prediction and error indicator (1 = wrong) per model and time step.
    """
    signal = pd.DataFrame({"t": np.arange(len(y)), "label": y})
    for name, res in results.items():
        signal[f"{name}_prediction"] = res["y_pred"]
        signal[f"{name}_error"] = (res["y_pred"] != y).astype(int)
    return signal
