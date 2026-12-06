import numpy as np

from extension.streams import build_abrupt_sea, build_gradual_sea, build_hyperplane, build_recurring_sine

DP = (300, 600, 900)


def test_builders_are_deterministic_and_seed_dependent():
    for build in (lambda s: build_abrupt_sea(1200, DP, s), lambda s: build_gradual_sea(1200, DP, 100, s),
                  lambda s: build_hyperplane(1200, s), lambda s: build_recurring_sine(1200, DP, s)):
        X1, y1 = build(42)
        X2, y2 = build(42)
        X3, _ = build(52)
        assert X1.shape[0] == y1.shape[0] == 1200
        assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
        assert not np.array_equal(X1, X3)


def test_abrupt_sea_switches_concept_at_drift_points():
    # SEA: y = 1 if x1 + x2 > threshold, and the threshold changes with the variant (8, 9, 7, 9.5)
    X, y = build_abrupt_sea(1200, DP, 42, noise=0.0)
    thresholds = [8, 9, 7, 9.5]
    bounds = [0, *DP, 1200]
    for k in range(4):
        seg = slice(bounds[k], bounds[k + 1])
        assert np.array_equal(y[seg], (X[seg, 0] + X[seg, 1] > thresholds[k]).astype(int))


def test_gradual_sea_mixes_concepts_only_around_drift_points():
    n, width = 12000, 1000
    X, y = build_gradual_sea(n, (3000, 6000, 9000), width, 42, noise=0.0)
    first = (X[:, 0] + X[:, 1] > 8).astype(int)        # variant 0
    second = (X[:, 0] + X[:, 1] > 9).astype(int)       # variant 1
    differ = first != second                           # samples where the two concepts disagree

    def share_second(lo, hi):
        d = differ[lo:hi]
        return (y[lo:hi][d] == second[lo:hi][d]).mean()

    assert share_second(0, 1500) < 0.01                # well before the transition: concept 0
    assert 0.3 < share_second(2900, 3100) < 0.7        # at the drift point: about half and half
    assert share_second(4000, 5000) > 0.95             # after it: concept 1 (concept 2 starts later)


def test_recurring_sine_alternates_two_functions():
    X, y = build_recurring_sine(1200, DP, 42)
    # river Sine, function 0: y = 1 if x1 < sin(x2); function 1 is the reversed rule
    f0 = (X[:, 0] < np.sin(X[:, 1])).astype(int)
    assert (y[:300] == f0[:300]).mean() == 1.0
    assert (y[300:600] == f0[300:600]).mean() == 0.0
    assert (y[600:900] == f0[600:900]).mean() == 1.0
