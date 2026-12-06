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



def price_split(z, w, change, n_boot=500, seed=2026):
    """Price equation for a population average: selection Cov(w, z) / mean(w) and transformation E(w dz) / mean(w).

    z: trait of every potential source; w: its number of copies; change: summed change (copy minus source)
    over its copies. Returns a (3,) array (selection, transformation, total) and (2, 3) bootstrap 95% bounds,
    resampling sources.
    """
    z, w, change = (np.asarray(a, dtype=float) for a in (z, w, change))

    def terms(i):
        selection = (w[i] * z[i]).sum() / w[i].sum() - z[i].mean()
        transformation = change[i].sum() / w[i].sum()
        return np.array([selection, transformation, selection + transformation])

    rng = np.random.default_rng(seed)
    boot = np.array([terms(rng.integers(len(z), size=len(z))) for _ in range(n_boot)])
    return terms(np.arange(len(z))), np.percentile(boot, [2.5, 97.5], axis=0)
