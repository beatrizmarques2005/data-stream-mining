import numpy as np
import pandas as pd
import pytest

from extension.stats import block_matrix, compare_detectors, friedman, mean_ranks

DET = ["DDM", "EDDM", "ADWIN"]


def _frame(values):
    """values: list of (block, {detector: value})."""
    return pd.DataFrame([{"block": b, "seed": None, "detector": d, "f1": v}
                         for b, row in values for d, v in row.items()])


def test_mean_ranks_and_ties():
    m = pd.DataFrame([[0.9, 0.1, 0.5], [0.5, 0.5, 0.0]], columns=DET)
    r = mean_ranks(m, higher_is_better=True)
    assert r["DDM"] == pytest.approx((1 + 1.5) / 2)
    assert r["EDDM"] == pytest.approx((3 + 1.5) / 2)
    assert r["ADWIN"] == pytest.approx((2 + 3) / 2)
    assert mean_ranks(m, higher_is_better=False)["ADWIN"] == pytest.approx((2 + 1) / 2)


def test_friedman_detects_a_consistent_order():
    rng = np.random.default_rng(0)
    m = pd.DataFrame([[0.9 + rng.normal(0, .01), 0.5, 0.1] for _ in range(12)], columns=DET)
    res = friedman(m, higher_is_better=True)
    assert res["p_value"] < 0.001 and res["kendall_w"] == pytest.approx(1.0)
    assert res["rank_DDM"] == 1 and res["rank_ADWIN"] == 3


def test_friedman_all_ties_is_undefined():
    m = pd.DataFrame([[0.0, 0.0, 0.0]] * 5, columns=DET)
    res = friedman(m, higher_is_better=True)
    assert np.isnan(res["p_value"]) and res["n_tied_blocks"] == 5


def test_block_matrix_keeps_blocks_without_seed_and_drops_incomplete():
    df = _frame([("a", {"DDM": 1, "EDDM": 0, "ADWIN": 0.5}), ("b", {"DDM": 1, "EDDM": np.nan, "ADWIN": 0})])
    m = block_matrix(df, "f1", ["block", "seed"], DET)
    assert list(m.index.get_level_values("block")) == ["a"]


def test_compare_detectors_output():
    df = _frame([(i, {"DDM": 0.9, "EDDM": 0.1, "ADWIN": 0.5}) for i in range(8)])
    table, posthoc = compare_detectors(df, {"f1": True}, {"all": (df, ["block"])}, DET)
    assert table.loc[0, "significant"] and ("all", "f1") in posthoc
    assert posthoc[("all", "f1")].shape == (3, 3)
