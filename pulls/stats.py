"""Small statistical helpers used in the notebook."""

import numpy as np
import pandas as pd


def pull_fit(x_from, x_to):
    """Fit x_to = (1 - pull) * x_from + pull * attractor. Returns (pull, attractor), both on the log2 scale."""
    slope, intercept = np.polyfit(x_from, x_to, 1)
    pull = 1 - slope
    return pull, intercept / pull


def cluster_bootstrap(df, cluster, fn, n=500, seed=2026):
    """Re-run fn on n resamples of whole clusters (remixers, songs). Returns an array of results."""
    rng = np.random.default_rng(seed)
    groups = list(df.groupby(cluster).indices.values())
    out = []
    for _ in range(n):
        pick = rng.integers(len(groups), size=len(groups))
        out.append(fn(df.iloc[np.concatenate([groups[i] for i in pick])]))
    return np.array(out)


def ci(samples, level=95):
    lo, hi = np.percentile(samples, [(100 - level) / 2, (100 + level) / 2], axis=0)
    return lo, hi


def binned(x, y, edges, min_n=20):
    """Median of y (with count) in bins of x."""
    b = pd.cut(x, edges)
    g = pd.DataFrame({"b": b, "x": x, "y": y}).groupby("b", observed=True)
    out = g.agg(n=("y", "size"), x=("x", "median"), y=("y", "median"))
    return out[out["n"] >= min_n]

