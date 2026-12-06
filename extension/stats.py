"""Friedman test (Kendall's W as effect size) and Nemenyi post-hoc over blocks of detector runs."""
import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats


def block_matrix(df, metric, blocks, detectors):
    """Blocks x detectors table of one metric. Blocks where any detector has no value are dropped."""
    # keys as text so a missing seed (Elec2) is not dropped
    df = df.assign(**{b: df[b].astype(str) for b in blocks})
    m = df.pivot_table(index=list(blocks), columns="detector", values=metric, aggfunc="first", dropna=False)
    return m.reindex(columns=detectors).dropna()


def mean_ranks(matrix, higher_is_better):
    """Mean rank of each detector over the blocks (1 = best, average ranks for ties)."""
    values = -matrix.to_numpy() if higher_is_better else matrix.to_numpy()
    ranks = np.apply_along_axis(stats.rankdata, 1, values)
    return pd.Series(ranks.mean(axis=0), index=matrix.columns)


def friedman(matrix, higher_is_better):
    """Friedman test over the blocks of `matrix`, with Kendall's W and the mean ranks."""
    n, k = matrix.shape
    out = {"n_blocks": n, "n_tied_blocks": int((matrix.nunique(axis=1) == 1).sum())}
    out.update({f"rank_{d}": r for d, r in mean_ranks(matrix, higher_is_better).items()})
    if n < 2 or out["n_tied_blocks"] == n:
        return {**out, "chi2": np.nan, "p_value": np.nan, "kendall_w": np.nan}
    chi2, p = stats.friedmanchisquare(*matrix.to_numpy().T)
    return {**out, "chi2": chi2, "p_value": p, "kendall_w": chi2 / (n * (k - 1))}


def nemenyi(matrix):
    """Pairwise Nemenyi p-values (detectors x detectors)."""
    return sp.posthoc_nemenyi_friedman(matrix.to_numpy()).set_axis(matrix.columns, axis=0).set_axis(matrix.columns, axis=1)


def compare_detectors(df, tests, scopes, detectors, alpha=0.05):
    """Friedman (+ Nemenyi) per scope and metric. tests: {metric: higher_is_better}; scopes: {name: (df, blocks)}."""
    rows, posthoc = [], {}
    for scope, (sub, blocks) in scopes.items():
        for metric, higher in tests.items():
            matrix = block_matrix(sub, metric, blocks, detectors)
            res = friedman(matrix, higher)
            res["significant"] = bool(res["p_value"] < alpha) if not np.isnan(res["p_value"]) else False
            rows.append({"scope": scope, "metric": metric, "better": "higher" if higher else "lower", **res})
            if not np.isnan(res["p_value"]):
                posthoc[(scope, metric)] = nemenyi(matrix)
    return pd.DataFrame(rows), posthoc


def plot_cd_diagram(matrix, higher_is_better, ax, title=""):
    """Critical-difference diagram of the mean ranks."""
    sp.critical_difference_diagram(mean_ranks(matrix, higher_is_better), nemenyi(matrix), ax=ax)
    ax.set_title(title)
