"""DDM, EDDM and ADWIN on the UnimNeuron 0/1 error stream: alarms, scoring and reset runs."""
import time

import numpy as np
from river.drift import ADWIN
from river.drift.binary import DDM, EDDM

DETECTOR_CLASSES = {"DDM": DDM, "EDDM": EDDM, "ADWIN": ADWIN}


def make_detector(name, params):
    return DETECTOR_CLASSES[name](**params)


def error_rose(detector, before):
    """True if the detector's error estimate rose with the last update (always True when `before` is None)."""
    return before is None or detector.estimation > before


def run_detector(detector, err, burn_in, increase_only=False):
    """Warnings (entries into the warning zone) and alarms at or after `burn_in`.

    With `increase_only` (for ADWIN, which reacts to changes in both directions), an alarm is kept only
    if the error estimate rose, as in MOA's Hoeffding Adaptive Tree.
    """
    drifts, warnings, in_warning = [], [], False
    t0 = time.perf_counter()
    for i, e in enumerate(err):
        before = detector.estimation if increase_only else None
        detector.update(int(e))
        warn = getattr(detector, "warning_detected", False)
        if warn and not in_warning and i >= burn_in:
            warnings.append(i)
        in_warning = warn
        if detector.drift_detected and i >= burn_in and error_rose(detector, before):
            drifts.append(i)
    return {"drifts": drifts, "warnings": warnings, "time_s": time.perf_counter() - t0}


def evaluate(alarms, drifts, width, tol):
    """Match alarms to drifts. Window of drift d: [d - width//2, d + width//2 + tol].

    The first alarm in an unmatched window is a TP (delay from the window start); any other alarm is
    a false alarm. Returns (one row per alarm, number of missed drifts).
    """
    windows = [(d - width // 2, d + width // 2 + tol) for d in drifts]
    taken, rows = set(), []
    for a in alarms:
        j = next((j for j, (lo, hi) in enumerate(windows) if lo <= a <= hi and j not in taken), None)
        if j is None:
            rows.append({"idx": a, "drift": None, "delay": None, "tp": False})
        else:
            taken.add(j)
            rows.append({"idx": a, "drift": drifts[j], "delay": a - windows[j][0], "tp": True})
    return rows, len(drifts) - len(taken)


def detection_scores(rows, missed, n_drifts, n_eval):
    """Precision, recall, F1, mean delay and false alarms per 1000 samples."""
    tp = sum(r["tp"] for r in rows)
    fp = len(rows) - tp
    precision = tp / len(rows) if rows else np.nan
    recall = tp / n_drifts
    return {
        "tp": tp, "fp": fp, "missed": missed, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if tp else 0.0,
        "mean_delay": np.mean([r["delay"] for r in rows if r["tp"]]) if tp else np.nan,
        "fp_per_1000": 1000 * fp / n_eval,
    }


def window_acc(err, drifts, width, tol):
    """Accuracy inside the detection windows (NaN without known drifts)."""
    if not drifts:
        return np.nan
    seg = np.concatenate([err[max(d - width // 2, 0): d + width // 2 + tol] for d in drifts])
    return 1 - seg.mean()


def run_prequential(make_model, X, y, make_detector=None, burn_in=0, increase_only=False):
    """Prequential run (same loop as the baseline's prequential_nf_generic) with a structural log.

    With `make_detector`, model and detector restart at the next sample after every alarm raised at
    least `burn_in` samples after the model's start (with `increase_only`, only alarms on a rising
    error estimate, see `run_detector`). Per sample it logs: births (new rules kept),
    rejected (a rule was created and dropped at once: no birth and no support change) and mean rule age.
    """
    n = len(y)
    err, n_rules, births, rejected = (np.zeros(n, int) for _ in range(4))
    mean_age = np.zeros(n)
    resets, fallbacks = [], 0
    model, det, t0 = make_model(), (make_detector() if make_detector else None), 0
    born = {}  # id(rule) -> (rule, birth time); keeping the rule stops its id being reused
    for t in range(n):
        x_t = X[t:t + 1]
        y_hat = 0
        if t > t0:
            try:
                raw = np.asarray(model.predict(x_t)).ravel()
                if raw.size == 0 or not np.isfinite(raw[0]):
                    raise FloatingPointError
                y_hat = int(raw[0])
            except Exception:
                fallbacks += 1
        err[t] = int(y_hat != y[t])
        supports = [(r, r.support) for r in model.rules]
        model.partial_fit(x_t, np.array([int(y[t])]))

        alive = {id(r): r for r in model.rules}
        born = {k: v for k, v in born.items() if k in alive}
        new = [k for k in alive if k not in born]
        born.update({k: (alive[k], t) for k in new})
        births[t], n_rules[t] = len(new), len(alive)
        rejected[t] = int(not new and supports != [] and all(r.support == s for r, s in supports if id(r) in alive))
        mean_age[t] = np.mean([t - b for _, b in born.values()]) if born else 0.0

        if det is not None:
            before = det.estimation if increase_only else None
            det.update(int(err[t]))
            if det.drift_detected and t - t0 >= burn_in and error_rose(det, before) and t + 1 < n:
                resets.append(t + 1)
                model, det, t0, born = make_model(), make_detector(), t + 1, {}
    return {"err": err, "n_rules": n_rules, "births": births, "rejected": rejected, "mean_age": mean_age,
            "resets": resets, "fallbacks": fallbacks}


def events_around(events, points, window):
    """Sum of a per-sample count in the `window` samples before and after (from) each point."""
    before = sum(events[max(p - window, 0):p].sum() for p in points)
    after = sum(events[p:p + window].sum() for p in points)
    return before, after
