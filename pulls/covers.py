"""Cover versions and song length: Million Song Dataset + SecondHandSongs, MSD duplicates, Da-TACOS.

Cleaning rules (frozen 2026-12-05):
- A track is usable if it has a release year and lasts more than 30 s.
- Titles marked live, remix or medley (also "mix", "rmx", "re-mix") are flagged.
- MSD covers: within each SecondHandSongs clique, the original is the earliest dated usable version, and it
  must be the only version from that year. Cliques whose original has a flagged title are dropped.
  Every later usable version with an unflagged title is paired with the original, except versions by the
  original's own artist (re-recordings).
- Era analyses use covers released 1955-2010, in the eras defined in ERAS.
- Duplicates (version-noise baseline): MSD groups with the same artist and title; the first two usable,
  unflagged tracks of each group.
- Da-TACOS check: the original is the one performance by the work's own artist; length is the median
  MusicBrainz length of that performance; the cover must not predate the original.
"""

import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

MIN_SEC = 30
ERAS = [(1955, 1966), (1967, 1979), (1980, 1991), (1992, 2001), (2002, 2010)]
FLAG = re.compile(r"\b(?:live|medley|re-?mix(?:ed)?|rmx|mix)\b", re.I)
SOURCES = {
    "msd/msd_summary_file.h5": "http://millionsongdataset.com/sites/default/files/AdditionalFiles/msd_summary_file.h5",
    "msd/msd_duplicates.txt": "http://millionsongdataset.com/sites/default/files/AdditionalFiles/msd_duplicates.txt",
    "msd/shs_dataset_train.txt": "https://raw.githubusercontent.com/tbertinmahieux/MSongsDB/master/Tasks_Demos/CoverSongs/shs_dataset_train.txt",
    "msd/shs_dataset_test.txt": "https://raw.githubusercontent.com/tbertinmahieux/MSongsDB/master/Tasks_Demos/CoverSongs/shs_dataset_test.txt",
    "datacos/da-tacos_metadata.zip": "https://zenodo.org/api/records/4717628/files/da-tacos_metadata.zip/content",
}


def download(raw_dir):
    """Fetch the raw files that are not in the repository (MSD research licence, Da-TACOS CC BY-NC-SA)."""
    import zipfile
    raw_dir = Path(raw_dir)
    for rel, url in SOURCES.items():
        out = raw_dir / rel
        if out.exists() or (rel.endswith(".zip") and (raw_dir / "datacos" / "da-tacos_coveranalysis_subset_metadata.json").exists()):
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, out)
        if rel.endswith(".zip"):
            with zipfile.ZipFile(out) as z:
                name = [n for n in z.namelist() if n.endswith("coveranalysis_subset_metadata.json")][0]
                (out.parent / Path(name).name).write_bytes(z.read(name))


def era_of(year):
    year = np.asarray(year)
    out = np.full(year.shape, None, dtype=object)
    for lo, hi in ERAS:
        out[(year >= lo) & (year <= hi)] = f"{lo}-{hi}"
    return out


def norm_artist(s):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"^the\s+", "", str(s).lower().strip()))


def load_msd(raw_dir):
    with h5py.File(Path(raw_dir) / "msd" / "msd_summary_file.h5", "r") as f:
        a = f["analysis/songs"][:]
        m = f["metadata/songs"][:]
        y = f["musicbrainz/songs"]["year"][:]
    return pd.DataFrame({
        "track": [t.decode() for t in a["track_id"]],
        "artist": [t.decode(errors="ignore") for t in m["artist_name"]],
        "title": [t.decode(errors="ignore") for t in m["title"]],
        "year": y.astype(int),
        "sec": a["duration"].astype(float),
    }).set_index("track")


def load_cliques(raw_dir):
    cliques = defaultdict(list)
    for split in ("train", "test"):
        cur = None
        for line in (Path(raw_dir) / "msd" / f"shs_dataset_{split}.txt").read_text(errors="ignore").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if line.startswith("%"):
                cur = f"{split}:{line[1:].split(',')[0]}"
                continue
            cliques[cur].append(line.split("<SEP>")[0])
    return cliques


def load_duplicate_groups(raw_dir):
    groups, cur = [], None
    for line in (Path(raw_dir) / "msd" / "msd_duplicates.txt").read_text(errors="ignore").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith("%"):
            cur = []
            groups.append(cur)
        else:
            cur.append(line.strip())
    return groups


def build(raw_dir):
    """Return (cover_pairs, duplicate_pairs, datacos_pairs, population, log)."""
    msd = load_msd(raw_dir)
    msd["usable"] = (msd["year"] > 0) & (msd["sec"] > MIN_SEC)
    msd["flagged"] = msd["title"].str.contains(FLAG)
    log = [("MSD tracks", len(msd)), ("  with a year and longer than 30 s", int(msd["usable"].sum()))]

    cliques = load_cliques(raw_dir)
    log.append(("SecondHandSongs cliques (works)", len(cliques)))
    log.append(("  tracks listed", sum(len(v) for v in cliques.values())))
    rows, why = [], defaultdict(int)
    in_shs = set()
    for cid, tracks in cliques.items():
        tracks = [t for t in tracks if t in msd.index]
        in_shs.update(tracks)
        v = msd.loc[tracks]
        v = v[v["usable"]].sort_values("year")
        if len(v) < 2:
            why["fewer than 2 usable versions"] += 1
            continue
        if v["year"].iloc[0] == v["year"].iloc[1]:
            why["earliest year shared by 2+ versions"] += 1
            continue
        o = v.iloc[0]
        if o["flagged"]:
            why["original title flagged"] += 1
            continue
        why["kept"] += 1
        for t, c in v.iloc[1:].iterrows():
            if c["flagged"]:
                why["pair: cover title flagged"] += 1
            elif norm_artist(c["artist"]) == norm_artist(o["artist"]):
                why["pair: same artist as original"] += 1
            else:
                rows.append((cid, o.name, t, o["artist"], c["artist"], o["title"], c["title"], o["year"], c["year"],
                             o["sec"], c["sec"], len(cliques[cid])))
    log += [(f"  works: {k}", n) for k, n in why.items() if not k.startswith("pair")]
    log += [(f"  {k} (dropped)", n) for k, n in why.items() if k.startswith("pair")]
    pairs = pd.DataFrame(rows, columns=["work", "track_o", "track_c", "artist_o", "artist_c", "title_o", "title_c",
                                       "year_o", "year_c", "sec_o", "sec_c", "versions_listed"])
    pairs["x_o"], pairs["x_c"] = np.log2(pairs["sec_o"]), np.log2(pairs["sec_c"])
    pairs["era_c"] = era_of(pairs["year_c"])
    log.append(("cover pairs (original -> later version)", len(pairs)))
    log.append(("  with the cover released 1955-2010 (era analyses)", int(pairs["era_c"].notna().sum())))

    drows = []
    for k, g in enumerate(load_duplicate_groups(raw_dir)):
        g = [t for t in g if t in msd.index and msd.at[t, "sec"] > MIN_SEC and not msd.at[t, "flagged"]]
        if len(g) >= 2:
            a, b = msd.loc[g[0]], msd.loc[g[1]]
            drows.append((k, g[0], g[1], a["artist"], a["title"], a["year"], b["year"], a["sec"], b["sec"]))
    dup = pd.DataFrame(drows, columns=["group", "track_a", "track_b", "artist", "title", "year_a", "year_b", "sec_a", "sec_b"])
    dup["x_a"], dup["x_b"] = np.log2(dup["sec_a"]), np.log2(dup["sec_b"])
    log.append(("duplicate pairs (same artist and title)", len(dup)))

    dc = _datacos(raw_dir)
    log.append(("Da-TACOS pairs (true original, MusicBrainz lengths)", len(dc)))

    pop = msd[msd["usable"]][["year", "sec"]].copy()
    pop["x"] = np.log2(pop["sec"])
    pop["in_shs"] = pop.index.isin(in_shs)
    pop["is_original"] = pop.index.isin(set(pairs["track_o"]))
    pop["n_covers"] = pairs.groupby("track_o").size().reindex(pop.index).fillna(0).astype(int)
    return pairs, dup, dc, pop.reset_index(), pd.DataFrame(log, columns=["step", "count"])


def _datacos(raw_dir):
    meta = json.loads((Path(raw_dir) / "datacos" / "da-tacos_coveranalysis_subset_metadata.json").read_text())

    def length(q):
        ms = [float(v["length"]) / 1000 for v in (q.get("mb_performances") or {}).values() if v.get("length")]
        return float(np.median(ms)) if ms else np.nan

    def year(q):
        s = str(q.get("release_year", ""))
        return int(s) if s.isdigit() else np.nan

    rows = []
    for work, perfs in meta.items():
        ps = list(perfs.values())
        o = [q for q in ps if norm_artist(q["perf_artist"]) == norm_artist(q["work_artist"])]
        if len(o) != 1 or len(ps) != 2:
            continue
        o, c = o[0], [q for q in ps if q is not o[0]][0]
        lo, lc, yo, yc = length(o), length(c), year(o), year(c)
        if not (lo > MIN_SEC and lc > MIN_SEC and np.isfinite(yc)):
            continue
        if FLAG.search(o["perf_title"]) or FLAG.search(c["perf_title"]):
            continue
        if np.isfinite(yo) and yc < yo:
            continue
        rows.append((work, o["perf_artist"], c["perf_artist"], o["perf_title"], yo, yc, lo, lc))
    dc = pd.DataFrame(rows, columns=["work", "artist_o", "artist_c", "title", "year_o", "year_c", "sec_o", "sec_c"])
    dc["x_o"], dc["x_c"] = np.log2(dc["sec_o"]), np.log2(dc["sec_c"])
    return dc
