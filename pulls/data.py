"""Build the clean tables from raw data once, then load them from data/clean/."""

from pathlib import Path

import pandas as pd

from . import ccmixter, covers

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
TABLES = {
    "uploads": ("ccmixter_uploads.csv.gz", ["date"]),
    "pairs": ("ccmixter_pairs.csv.gz", ["date"]),
    "chains": ("ccmixter_chains.csv.gz", []),
    "remix_log": ("ccmixter_cleaning_log.csv", []),
    "covers": ("cover_pairs.csv.gz", []),
    "datacos": ("datacos_pairs.csv", []),
    "population": ("msd_population.csv.gz", []),
    "cover_log": ("covers_cleaning_log.csv", []),
}


def build(raw=RAW, clean=CLEAN, fetch=False):
    """Rebuild every clean table. With fetch=True, download raw files that are missing first."""
    raw, clean = Path(raw), Path(clean)
    if fetch:
        if not any((raw / "ccmixter").glob("page_*.jsonl")):
            ccmixter.crawl(raw / "ccmixter")
        covers.download(raw)
    clean.mkdir(parents=True, exist_ok=True)
    for old in clean.iterdir():
        old.unlink()
    out = dict(zip(["uploads", "pairs", "chains", "remix_log"], ccmixter.build(raw / "ccmixter")))
    out.update(zip(["covers", "datacos", "population", "cover_log"], covers.build(raw)))
    for key, (name, _) in TABLES.items():
        gz = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
        out[key].to_csv(clean / name, index=False, compression=gz)
    return out


def load(clean=CLEAN, rebuild=False):
    """Load the clean tables, building them from data/raw/ first if any is missing or rebuild=True."""
    clean = Path(clean)
    if rebuild or not all((clean / name).exists() for name, _ in TABLES.values()):
        return build(clean=clean)
    return {key: pd.read_csv(clean / name, parse_dates=dates) for key, (name, dates) in TABLES.items()}
