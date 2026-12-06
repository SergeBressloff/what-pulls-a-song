"""Neural posterior estimation for the remix ABM with BayesFlow (hand-picked summaries, coupling flow)."""

import logging
import os
import warnings

os.environ.setdefault("KERAS_BACKEND", "jax")
warnings.filterwarnings("ignore", message="IProgress not found")

from pathlib import Path

for name in ("jax", "absl"):
    logging.getLogger(name).setLevel(logging.WARNING)
logging.disable(logging.INFO)
import bayesflow as bf
import keras
import numpy as np

logging.disable(logging.NOTSET)
logging.getLogger("bayesflow").setLevel(logging.WARNING)

from . import abm

ROOT = Path(__file__).resolve().parent.parent
ABM_DIR = ROOT / "data" / "abm"
MODEL = ABM_DIR / "estimator.keras"


def load_sims(name):
    z = np.load(ABM_DIR / f"sims_{name}.npz")
    keep = np.isfinite(z["S"]).all(axis=1)
    out = {k: z[k][keep, None] for k in abm.PARAMS}
    out["summaries"] = z["S"][keep][:, abm.FIT_SUMMARIES]
    out["all_summaries"] = z["S"][keep]
    return out


def make_sims(trees, sizes=(("test", 1000, 3), ("train", 40000, 1))):
    ABM_DIR.mkdir(parents=True, exist_ok=True)
    for name, n, seed in sizes:
        if not (ABM_DIR / f"sims_{name}.npz").exists():
            theta, S = abm.simulate_many(n, trees, seed)
            np.savez_compressed(ABM_DIR / f"sims_{name}.npz", S=S.astype(np.float32),
                                **{k: v.astype(np.float32) for k, v in theta.items()})


def workflow():
    adapter = bf.Adapter()
    for k, (lo, hi, _) in abm.PARAMS.items():
        adapter = adapter.constrain(k, lower=lo, upper=hi)
    adapter = (adapter.concatenate(list(abm.PARAMS), into="inference_variables")
               .rename("summaries", "inference_conditions"))
    return bf.BasicWorkflow(adapter=adapter, inference_network=bf.networks.CouplingFlow(),
                            standardize=["inference_variables", "inference_conditions"])


def train(epochs=100, batch_size=256, seed=2026):
    """Train on the training simulations (the last 2,000 held out for validation) and save the trained estimator."""
    keras.utils.set_random_seed(seed)
    sims = load_sims("train")
    n_val = 2000
    split = lambda d, sl: {k: v[sl] for k, v in d.items() if k != "all_summaries"}
    wf = workflow()
    history = wf.fit_offline(split(sims, slice(None, -n_val)), epochs=epochs, batch_size=batch_size,
                             validation_data=split(sims, slice(-n_val, None)), verbose=0)
    wf.estimator.save(MODEL)
    return wf, history.history


def load_workflow():
    wf = workflow()
    wf.load_estimator(MODEL)
    return wf


def posterior(wf, summaries, n=2000, seed=1):
    """Posterior draws for one or more summary vectors (rows). Returns a dict name -> array (datasets, draws)."""
    S = np.atleast_2d(summaries)[:, abm.FIT_SUMMARIES].astype(np.float32)
    draws = wf.sample(num_samples=n, conditions={"summaries": S}, seed=seed)
    return {k: np.asarray(draws[k])[..., 0] for k in abm.PARAMS}
