import numpy as np
import pytest

import ENF_UnimNeuron_PA as pa_mod
import ENF_UnimNeuron_Safe as safe_mod
import exp_sota_comparison as sota
from extension.drift import (events_around, detection_scores, evaluate, make_detector, run_detector,
                             run_prequential, window_acc)
from extension.streams import build_abrupt_sea

MODELS = {
    "Safe": lambda d, c: safe_mod.EvolvingNeuroFuzzyUnimSafe(
        n_features=d, n_classes=c, max_rules=5, safe_threshold=0.07, min_firing_for_update=0.05,
        tau_merge=0.62, drift_sensitivity=0.35),
    "PA": lambda d, c: pa_mod.EvolvingNeuroFuzzyUnimPA(
        n_features=d, n_classes=c, max_rules=5, C=0.25, use_PA_I=True, margin_threshold=0.8,
        decay_rate=1e-2, tau_merge=0.68),
}


@pytest.fixture(scope="module")
def stream():
    X, y = build_abrupt_sea(1500, (500, 1000), 42)
    X, _, _ = sota.min_max_scale(X)
    return X, y


# evaluate / scores

def test_evaluate_abrupt_matching():
    rows, missed = evaluate([100, 1050, 1200, 1700, 2600], drifts=[1000, 2000], width=0, tol=500)
    assert [r["tp"] for r in rows] == [False, True, False, False, False]
    assert rows[1]["delay"] == 50 and rows[1]["drift"] == 1000
    assert missed == 1                      # 2600 is outside [2000, 2500]


def test_evaluate_second_alarm_for_same_drift_is_false():
    rows, missed = evaluate([1010, 1020], drifts=[1000], width=0, tol=500)
    assert [r["tp"] for r in rows] == [True, False] and missed == 0


def test_evaluate_gradual_window_starts_at_transition():
    # width 1000 -> window [500, 2000]; delay counted from 500
    rows, _ = evaluate([600], drifts=[1000], width=1000, tol=500)
    assert rows[0]["tp"] and rows[0]["delay"] == 100
    rows, _ = evaluate([2001], drifts=[1000], width=1000, tol=500)
    assert not rows[0]["tp"]


def test_detection_scores():
    rows, missed = evaluate([1050, 1200], drifts=[1000, 2000], width=0, tol=500)
    s = detection_scores(rows, missed, n_drifts=2, n_eval=1000)
    assert (s["tp"], s["fp"], s["missed"]) == (1, 1, 1)
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["f1"] == pytest.approx(0.5)
    assert s["mean_delay"] == 50 and s["fp_per_1000"] == 1.0
    empty = detection_scores([], 2, n_drifts=2, n_eval=1000)
    assert np.isnan(empty["precision"]) and empty["f1"] == 0.0 and np.isnan(empty["mean_delay"])


def test_window_acc():
    err = np.zeros(100, int)
    err[50:55] = 1
    assert window_acc(err, [50], width=0, tol=10) == pytest.approx(0.5)
    assert np.isnan(window_acc(err, [], width=0, tol=10))


def test_events_around():
    births = np.zeros(100, int)
    births[[10, 45, 50, 59, 60]] = 1
    assert events_around(births, [50], window=10) == (1, 2)


# detectors

def test_run_detector_respects_burn_in_and_finds_a_clear_change():
    err = np.r_[np.zeros(1000, int), np.ones(500, int)]
    res = run_detector(make_detector("ADWIN", {"delta": 0.002}), err, burn_in=200)
    assert res["drifts"] and all(1000 <= d < 1100 for d in res["drifts"][:1])
    noisy = np.r_[np.ones(100, int), np.zeros(900, int)]
    assert all(d >= 500 for d in run_detector(make_detector("DDM", {}), noisy, burn_in=500)["drifts"])


def test_increase_only_keeps_alarms_on_a_rising_error_only():
    up = np.r_[np.zeros(1000, int), np.ones(500, int)]
    down = np.r_[np.ones(1000, int), np.zeros(500, int)]
    adwin = lambda: make_detector("ADWIN", {"delta": 0.002})
    assert run_detector(adwin(), down, burn_in=200)["drifts"]                       # ADWIN also reacts to a drop
    assert run_detector(adwin(), down, burn_in=200, increase_only=True)["drifts"] == []
    assert run_detector(adwin(), up, burn_in=200, increase_only=True)["drifts"] == run_detector(adwin(), up, burn_in=200)["drifts"]


# prequential runs

@pytest.mark.parametrize("name", ["Safe", "PA"])
def test_passive_run_matches_baseline_loop(stream, name):
    X, y = stream
    base = sota.prequential_nf_generic(MODELS[name](X.shape[1], 2), X, y, desc="test")
    ours = run_prequential(lambda: MODELS[name](X.shape[1], 2), X, y)
    assert np.array_equal(ours["err"], (base["y_pred"] != y).astype(int))
    assert np.array_equal(ours["n_rules"], base["n_rules_time"])
    assert ours["resets"] == [] and ours["fallbacks"] == 0


def test_rule_births_are_consistent(stream):
    X, y = stream
    run = run_prequential(lambda: MODELS["Safe"](X.shape[1], 2), X, y)
    assert run["births"][0] == 1                     # the first sample creates the first rule
    assert run["births"].sum() >= run["n_rules"][-1]
    assert (run["mean_age"] <= np.arange(len(y))).all()
    # every update after the first either adapts/merges into a rule, keeps a new one, or rejects one
    assert not (run["births"].astype(bool) & run["rejected"].astype(bool)).any()
    assert run["rejected"][0] == 0 and run["rejected"].sum() > 0


class _NeverFires:
    drift_detected = False
    def update(self, x):
        pass


class _FiresAt:
    """Fires once, at the given number of updates."""
    def __init__(self, at):
        self.at, self.n, self.drift_detected = at, 0, False
    def update(self, x):
        self.n += 1
        self.drift_detected = self.n == self.at


def test_run_without_alarms_equals_passive_run(stream):
    X, y = stream
    passive = run_prequential(lambda: MODELS["PA"](X.shape[1], 2), X, y)
    silent = run_prequential(lambda: MODELS["PA"](X.shape[1], 2), X, y, make_detector=_NeverFires, burn_in=100)
    assert np.array_equal(passive["err"], silent["err"]) and silent["resets"] == []


def test_reset_restarts_model_after_burn_in(stream):
    X, y = stream
    # an alarm before burn_in is ignored; one after it resets the model (and the detector) at the next sample
    early = run_prequential(lambda: MODELS["Safe"](X.shape[1], 2), X, y, make_detector=lambda: _FiresAt(50), burn_in=100)
    assert early["resets"] == []
    late = run_prequential(lambda: MODELS["Safe"](X.shape[1], 2), X, y, make_detector=lambda: _FiresAt(700), burn_in=100)
    assert late["resets"] == [700, 1400]     # the fresh detector fires again 700 updates later
    assert late["n_rules"][700] == 1 and late["births"][700] == 1   # fresh model: one rule after its first sample
    assert late["err"][700] == int(y[700] != 0)                      # first sample of a fresh model predicts 0


class _FiresOnADrop(_FiresAt):
    """Fires once, while its error estimate drops."""
    estimation = 0.5
    def update(self, x):
        super().update(x)
        self.estimation = 0.1 if self.drift_detected else 0.5


def test_reset_with_increase_only_ignores_an_alarm_on_a_drop(stream):
    X, y = stream
    run = lambda **kw: run_prequential(lambda: MODELS["Safe"](X.shape[1], 2), X, y,
                                       make_detector=lambda: _FiresOnADrop(700), burn_in=100, **kw)
    assert run()["resets"] == [700, 1400]
    assert run(increase_only=True)["resets"] == []
