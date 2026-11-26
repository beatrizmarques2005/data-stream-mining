"""T12 helpers: drift streams, detectors and metrics (latency, False alarm rate, recovery speed)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from river import tree
from river.datasets import synth
from river.drift import ADWIN
from river.drift.binary import DDM, EDDM

CONFIG = {
    "n_samples": 12000,
    "seeds": [42, 43, 44, 45, 46],
    "tolerance": 500,
    "recovery_window": 100,
    "recovery_ratio": 0.95,
    "detectors": {
        "DDM": {"warm_start": 30, "warning_threshold": 2.0, "drift_threshold": 3.0},
        "EDDM": {"warm_start": 30, "alpha": 0.95, "beta": 0.9},
        "ADWIN": {"delta": 0.002},
    },
}
DRIFTS = [3000, 6000, 9000]
HYPERPLANE_DRIFT = 6000
HYPERPLANE_WIDTH = 2000


def _take(gen, n):
    X, y = [], []
    for x, label in gen.take(n):
        X.append(list(x.values()))
        y.append(int(label))
    return np.asarray(X, float), np.asarray(y, int)


def _segments(make, n, drifts, seed):
    bounds = [0, *drifts, n]
    parts = [_take(make(i, seed + i), bounds[i + 1] - bounds[i]) for i in range(len(bounds) - 1)]
    return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def build_stream(name, n=12000, seed=42):
    """Returns X, y and the ground-truth drift positions."""
    if name == "SEA":
        X, y = _segments(lambda i, s: synth.SEA(variant=i % 4, noise=0.1, seed=s), n, DRIFTS, seed)
        return X, y, list(DRIFTS)
    if name == "Sine":
        X, y = _segments(lambda i, s: synth.Sine(classification_function=i % 2, balance_classes=True, seed=s), n, DRIFTS, seed)
        return X, y, list(DRIFTS)
    if name == "Hyperplane":
        from river.datasets.synth import ConceptDriftStream
        kw = dict(n_features=6, noise_percentage=0.05, mag_change=0.0)
        gen = ConceptDriftStream(synth.Hyperplane(seed=seed, **kw), synth.Hyperplane(seed=seed + 100, **kw),
                                 seed=seed, position=HYPERPLANE_DRIFT, width=HYPERPLANE_WIDTH)
        X, y = _take(gen, n)
        return X, y, [HYPERPLANE_DRIFT]
    raise ValueError(name)


def make_detector(name, params):
    return {"DDM": DDM, "EDDM": EDDM, "ADWIN": ADWIN}[name](**params)


def prequential_with_detector(X, y, detector=None, model_factory=tree.HoeffdingTreeClassifier):
    """Test-then-train loop. On a drift alarm the model is reset. Returns (error signal, alarm positions).
    detector=None gives the passive baseline."""
    model, err, alarms = model_factory(), np.zeros(len(y), int), []
    for t in range(len(y)):
        x = dict(enumerate(X[t]))
        err[t] = int(model.predict_one(x) != y[t])
        model.learn_one(x, int(y[t]))
        if detector is not None:
            detector.update(float(err[t]) if isinstance(detector, ADWIN) else bool(err[t]))
            if detector.drift_detected:
                alarms.append(t)
                model = model_factory()
    return err, alarms


def detection_metrics(alarms, drifts, n, tol):
    """Latency (first alarm in [d, d+tol]), False alarms, missed drifts, False alarms / 1000 samples."""
    alarms, delays, used = np.asarray(alarms, int), [], set()
    for d in drifts:
        hit = alarms[(alarms >= d) & (alarms <= d + tol)]
        if len(hit):
            delays.append(int(hit[0] - d))
            used.add(int(hit[0]))
    spurious = [a for a in alarms if int(a) not in used]
    return {
        "latency": float(np.mean(delays)) if delays else np.nan,
        "detected": len(delays),
        "missed": len(drifts) - len(delays),
        "false_alarms": len(spurious),
        "false_alarm_rate": 1000 * len(spurious) / n,
    }


def recovery_speed(err, drifts, window=100, ratio=0.95):
    """Mean samples after a drift until rolling accuracy is back to ratio * pre-drift accuracy."""
    acc = 1 - pd.Series(err).rolling(window, min_periods=window).mean().to_numpy()
    ends, out = [*drifts[1:], len(err)], []
    for d, end in zip(drifts, ends):
        target = ratio * acc[d - 1]
        ok = np.where(acc[d + window:end] >= target)[0]
        out.append(int(ok[0] + window) if len(ok) else end - d)
    return float(np.mean(out))


def run_experiment(streams=("SEA", "Hyperplane", "Sine"), config=CONFIG):
    """All streams x seeds x detectors. Returns a long DataFrame of metrics."""
    rows, n = [], config["n_samples"]
    for s in streams:
        for seed in config["seeds"]:
            X, y, drifts = build_stream(s, n, seed)
            for det, params in config["detectors"].items():
                err, alarms = prequential_with_detector(X, y, make_detector(det, params))
                m = detection_metrics(alarms, drifts, n, config["tolerance"])
                m["accuracy"] = 1 - err.mean()
                m["recovery_speed"] = recovery_speed(err, drifts, config["recovery_window"], config["recovery_ratio"])
                rows.append({"stream": s, "seed": seed, "detector": det, **m})
    return pd.DataFrame(rows)


def summarise(results):
    """Mean +- std per stream and detector."""
    cols = ["latency", "false_alarm_rate", "recovery_speed", "missed", "accuracy"]
    g = results.groupby(["stream", "detector"])[cols].agg(["mean", "std"]).round(1)
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g


def plot_detections(err, drifts, alarms_by_det, window=200, title=""):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(1 - pd.Series(err).rolling(window, min_periods=1).mean(), color="k", lw=1)
    for d in drifts:
        ax.axvline(d, color="red", ls="--", lw=1)
    for i, (name, alarms) in enumerate(alarms_by_det.items()):
        ax.scatter(alarms, [0.02 + 0.03 * i] * len(alarms), s=12, label=name)
    ax.set(title=title, xlabel="Time step", ylabel=f"Accuracy (last {window})", ylim=(0, 1.02))
    ax.legend(ncol=3, loc="lower right")
    fig.tight_layout()
    return fig
