"""Agent-based model of tempo along the observed ccMixter remix trees.

Every remix in the pairs table is re-simulated; the trees (who remixed what, and in which order) and the tempos
of the tracks at the top of each tree stay as observed. Each remixer u has a usual tempo mu_u and a fidelity phi_u.
At each remix step, from the source's log2 tempo x:
- with probability omega: double or halve x, in the direction of mu_u;
- otherwise, with probability phi_u: keep x;
- otherwise rebuild it: x' = (1 - pull) x + pull mu_u + noise, noise ~ N(0, rebuild_sd^2).
Usual tempos are drawn around a population attractor m with spread mu_sd; fidelities from a Beta distribution with
mean phi_mean and concentration kappa (low kappa: remixers differ a lot).
"""

import numpy as np

from .ccmixter import BPM_RANGE, KEEP_TOL, OCTAVE_TOL

PARAMS = {
    # name: (lower, upper, label)
    "m": (np.log2(85), np.log2(130), "population attractor (log2 BPM)"),
    "mu_sd": (0.02, 0.5, "spread of usual tempos between remixers"),
    "phi_mean": (0.2, 0.8, "average fidelity"),
    "log10_kappa": (0.0, 2.0, "log10 concentration of fidelities"),
    "pull": (0.0, 1.0, "pull when rebuilding"),
    "rebuild_sd": (0.02, 0.5, "noise when rebuilding"),
    "omega": (0.0, 0.12, "rate of doubling or halving"),
}
LO, HI = np.log2(BPM_RANGE[0]), np.log2(BPM_RANGE[1])


class Trees:
    """The fixed structure the simulator runs on, built from the pairs table."""

    def __init__(self, pairs):
        p = pairs.reset_index(drop=True)
        self.n = len(p)
        pos = {r: i for i, r in enumerate(p["remix"])}
        self.parent = np.array([pos.get(s, -1) for s in p["source"]])
        self.loops_cut = self._cut_loops()
        self.root_x = np.where(self.parent < 0, p["x_source"].to_numpy(), np.nan)
        self.x_obs = p["x_remix"].to_numpy()
        self.user = p["user"].astype("category").cat.codes.to_numpy()
        self.n_users = self.user.max() + 1
        level = np.ones(self.n, int)
        for _ in range(20):
            new = np.where(self.parent >= 0, level[np.maximum(self.parent, 0)] + 1, 1)
            if np.array_equal(new, level):
                break
            level = new
        self.levels = [np.flatnonzero(level == k) for k in range(1, level.max() + 1)]
        root, steps = np.arange(self.n), np.ones(self.n, int)
        cur = self.parent.copy()
        while (cur >= 0).any():
            m = cur >= 0
            root[m] = cur[m]
            steps[m] += 1
            cur[m] = self.parent[cur[m]]
        self.root, self.steps = root, steps
        self.root_value = np.where(self.parent[root] < 0, p["x_source"].to_numpy()[root], np.nan)
        self.n_by_user = np.bincount(self.user, minlength=self.n_users)

    def _cut_loops(self):
        """A few uploads list each other as sources. Treat the lowest-numbered member of each loop as a tree top."""
        cut = 0
        for i in range(self.n):
            seen, j = set(), i
            while j >= 0 and j not in seen:
                seen.add(j)
                j = self.parent[j]
            if j >= 0:
                loop, k = [j], self.parent[j]
                while k != j:
                    loop.append(k)
                    k = self.parent[k]
                self.parent[min(loop)] = -1
                cut += 1
        return cut

    def source_values(self, x):
        return np.where(self.parent >= 0, x[np.maximum(self.parent, 0)], self.root_x)


def sample_prior(n, rng):
    return {k: rng.uniform(lo, hi, n) for k, (lo, hi, _) in PARAMS.items()}


def simulate(theta, trees, rng):
    """One simulated dataset: log2 tempo of every remix, given one parameter set (dict of floats)."""
    kappa = 10 ** theta["log10_kappa"]
    mu = theta["m"] + theta["mu_sd"] * rng.standard_normal(trees.n_users)
    phi = rng.beta(theta["phi_mean"] * kappa, (1 - theta["phi_mean"]) * kappa, trees.n_users)
    x = np.full(trees.n, np.nan)
    for idx in trees.levels:
        src = np.where(trees.parent[idx] >= 0, x[np.maximum(trees.parent[idx], 0)], trees.root_x[idx])
        u = trees.user[idx]
        r = rng.random(len(idx))
        octave = r < theta["omega"]
        keep = ~octave & (rng.random(len(idx)) < phi[u])
        rebuilt = (1 - theta["pull"]) * src + theta["pull"] * mu[u] + theta["rebuild_sd"] * rng.standard_normal(len(idx))
        flipped = src + np.where(mu[u] > src, 1.0, -1.0)
        x[idx] = np.clip(np.select([octave, keep], [flipped, src], rebuilt), LO, HI)
    return x


def summaries(x, trees):
    """Summary statistics of one dataset (observed or simulated), as a 1-D array."""
    xs = trees.source_values(x)
    d = x - xs
    keep = np.abs(d) < KEEP_TOL
    octave = np.abs(np.abs(d) - 1) < OCTAVE_TOL
    ch = ~keep & ~octave
    out = [keep.mean(), octave.mean()]

    b, a = np.polyfit(xs[ch], x[ch], 1)
    out += [b, x[ch].mean(), np.std(x[ch] - (a + b * xs[ch]))]
    for lo, hi in ((40, 80), (80, 100), (100, 125), (125, 250)):
        m = ch & (xs >= np.log2(lo)) & (xs < np.log2(hi))
        out.append(np.median(d[m]) if m.sum() > 5 else 0.0)

    u, n_u = trees.user, trees.n_by_user
    s_u = np.bincount(u, weights=x, minlength=trees.n_users)
    has = n_u[u] >= 4
    prior = np.where(has, (s_u[u] - x) / np.maximum(n_u[u] - 1, 1), np.nan)
    m = ch & has
    X = np.column_stack([np.ones(m.sum()), xs[m], prior[m]])
    out += list(np.linalg.lstsq(X, x[m], rcond=None)[0][1:])

    kc = keep | ch
    n_kc = np.bincount(u[kc], minlength=trees.n_users)
    k_u = np.bincount(u[kc], weights=keep[kc].astype(float), minlength=trees.n_users)
    big = n_kc >= 10
    rate = k_u[big] / n_kc[big]
    out += [rate.std()]

    five = n_u >= 5
    mean_u = s_u / np.maximum(n_u, 1)
    var_u = np.bincount(u, weights=x ** 2, minlength=trees.n_users) / np.maximum(n_u, 1) - mean_u ** 2
    out += [np.sqrt(np.mean(var_u[five])), mean_u[five].std()]

    for k in (1, 2, 3, 4):
        m = (trees.steps == k) & np.isfinite(trees.root_value)
        out.append(np.mean(np.abs(x[m] - trees.root_value[m]) < KEEP_TOL))
    for k in (1, 2, 3):
        m = (trees.steps == k) & np.isfinite(trees.root_value)
        out.append(np.corrcoef(trees.root_value[m], x[m])[0, 1])

    out += [x.std(), np.median(x)]

    has_par = trees.parent >= 0
    par_keep = keep[np.maximum(trees.parent, 0)] & has_par
    par_change = ch[np.maximum(trees.parent, 0)] & has_par
    out.append(keep[par_keep & kc].mean() - keep[par_change & kc].mean())
    return np.array(out, dtype=float)


SUMMARY_NAMES = [
    "share kept", "share doubled or halved", "slope on source (changed)", "mean tempo (changed)", "residual SD (changed)",
    "median change, source < 80", "median change, 80-100", "median change, 100-125", "median change, > 125",
    "weight on source (H3 fit)", "weight on usual tempo (H3 fit)", "SD of keep rate across remixers",
    "within-remixer SD", "between-remixer SD", "at root tempo, 1 step", "at root tempo, 2 steps",
    "at root tempo, 3 steps", "at root tempo, 4 steps", "corr. with root, 1 step", "corr. with root, 2 steps",
    "corr. with root, 3 steps", "SD of all remix tempos", "median remix tempo", "keeping runs in lineages",
]


FIT_SUMMARIES = [i for i, name in enumerate(SUMMARY_NAMES) if name != "keeping runs in lineages"]


def simulate_from(theta, trees, rng):
    """Simulate one dataset per parameter set in theta (dict of equal-length arrays); return their summaries."""
    rng = np.random.default_rng(rng)
    n = len(next(iter(theta.values())))
    S = np.empty((n, len(SUMMARY_NAMES)))
    for i in range(n):
        S[i] = summaries(simulate({k: v[i] for k, v in theta.items()}, trees, rng), trees)
    return S


def simulate_many(n, trees, seed):
    """Draw n parameter sets from the prior and simulate one dataset for each. Returns (theta dict, summaries)."""
    rng = np.random.default_rng(seed)
    theta = sample_prior(n, rng)
    return theta, simulate_from(theta, trees, rng)
