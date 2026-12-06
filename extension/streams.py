"""Streams of the experiment. Builders return (X, y); concept k uses a generator seeded with seed + k."""
import numpy as np
from river import datasets
from river.datasets import synth


def _take(gen, n):
    X, y = [], []
    for x, label in gen.take(n):
        X.append(list(x.values()))
        y.append(int(label))
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def _segments(n_samples, drift_points):
    boundaries = [0] + list(drift_points) + [n_samples]
    return [boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)]


def build_abrupt_sea(n_samples=12000, drift_points=(3000, 6000, 9000), seed=42, noise=0.1):
    """SEA, concept 0 -> 1 -> 2 -> 3 switching at each drift point."""
    parts = [_take(synth.SEA(variant=k % 4, noise=noise, seed=seed + k), n)
             for k, n in enumerate(_segments(n_samples, drift_points))]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def build_gradual_sea(n_samples=12000, drift_points=(3000, 6000, 9000), width=1000, seed=42, noise=0.1):
    """SEA where drift point p is passed with probability 1 / (1 + exp(-4 (t - p) / width))."""
    t = np.arange(n_samples)
    parts = [_take(synth.SEA(variant=k % 4, noise=noise, seed=seed + k), n_samples)
             for k in range(len(drift_points) + 1)]
    p_next = np.stack([1 / (1 + np.exp(-4 * (t - p) / width)) for p in drift_points])
    concept = (np.random.default_rng(seed).random(n_samples) < p_next).sum(0)
    X = np.stack([p[0] for p in parts])[concept, t]
    y = np.stack([p[1] for p in parts])[concept, t]
    return X, y


def build_hyperplane(n_samples=12000, seed=42):
    """Rotating Hyperplane (continuous change, no drift point)."""
    gen = synth.Hyperplane(seed=seed, n_features=6, n_drift_features=4, mag_change=0.001,
                           noise_percentage=0.05, sigma=0.1)
    return _take(gen, n_samples)


def build_recurring_sine(n_samples=12000, drift_points=(3000, 6000, 9000), seed=42):
    """Sine, classification function F0 -> F1 -> F0 -> F1."""
    parts = [_take(synth.Sine(classification_function=k % 2, balance_classes=True, seed=seed + k), n)
             for k, n in enumerate(_segments(n_samples, drift_points))]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


ELEC2_SAMPLES = 45312


def load_elec2():
    """Elec2 from river (all 8 features, label 1 = UP), in time order. See data/README.md."""
    try:
        rows = list(datasets.Elec2())
    except Exception as exc:
        raise RuntimeError(
            "Could not load Elec2 through river. The first run downloads it "
            "(https://maxhalford.github.io/files/datasets/electricity.zip) into ~/river_data/Elec2, "
            "so it needs internet access."
        ) from exc
    X = np.asarray([[float(v) for v in x.values()] for x, _ in rows], dtype=float)
    y = np.asarray([int(label) for _, label in rows], dtype=int)
    if len(y) != ELEC2_SAMPLES or not np.isfinite(X).all():
        raise ValueError(f"Unexpected Elec2 file: {len(y)} rows (expected {ELEC2_SAMPLES}) or non-numeric values")
    return X, y
