"""Cover versions and song length: Million Song Dataset + SecondHandSongs, MSD duplicates, Da-TACOS.

Cleaning rules:
- A version counts if it has a release year and lasts at least 30 s.
- A song's original is its earliest version. If two versions share the earliest year, the song is skipped.
- A cover is any later version by another artist.
- Duplicates (measurement-noise baseline): the first two versions of each same-artist, same-title MSD group.
- Da-TACOS check: the original is the performance by the song's own artist; the cover must not predate it.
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


def same_artist(a, b):
    norm = lambda s: re.sub(r"[^a-z0-9]", "", re.sub(r"^the\s+", "", str(s).lower().strip()))
    return norm(a) == norm(b)


def load_msd(raw_dir):
    with h5py.File(Path(raw_dir) / "msd" / "msd_summary_file.h5", "r") as f:
        a = f["analysis/songs"][:]
        m = f["metadata/songs"][:]
        y = f["musicbrainz/songs"]["year"][:]
    msd = pd.DataFrame({
        "track": [t.decode() for t in a["track_id"]],
        "artist": [t.decode(errors="ignore") for t in m["artist_name"]],
        "title": [t.decode(errors="ignore") for t in m["title"]],
        "year": y.astype(int),
        "sec": a["duration"].astype(float),
    }).set_index("track")
    msd["counts"] = (msd["year"] > 0) & (msd["sec"] >= MIN_SEC)
    return msd


def load_songs(raw_dir):
    """SecondHandSongs lists for the MSD: song id -> its versions (MSD track ids)."""
    songs = defaultdict(list)
    for split in ("train", "test"):
        cur = None
        for line in (Path(raw_dir) / "msd" / f"shs_dataset_{split}.txt").read_text(errors="ignore").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if line.startswith("%"):
                cur = f"{split}:{line[1:].split(',')[0]}"
                continue
            songs[cur].append(line.split("<SEP>")[0])
    return songs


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
    """Return the cover pairs, duplicate pairs, Da-TACOS pairs, the MSD population and a cleaning log."""
    msd = load_msd(raw_dir)
    songs = load_songs(raw_dir)
    rows, tied, too_few = [], 0, 0
    for song, tracks in songs.items():
        v = msd.loc[[t for t in tracks if t in msd.index]]
        v = v[v["counts"]].sort_values("year")
        if len(v) < 2:
            too_few += 1
            continue
        if v["year"].iloc[0] == v["year"].iloc[1]:
            tied += 1
            continue
        o = v.iloc[0]
        for t, c in v.iloc[1:].iterrows():
            if not same_artist(c["artist"], o["artist"]):
                rows.append((song, o.name, t, o["artist"], c["artist"], o["title"], o["year"], c["year"],
                             o["sec"], c["sec"], len(tracks)))
    pairs = pd.DataFrame(rows, columns=["song", "track_o", "track_c", "artist_o", "artist_c", "title",
                                       "year_o", "year_c", "sec_o", "sec_c", "versions_listed"])
    pairs["x_o"], pairs["x_c"] = np.log2(pairs["sec_o"]), np.log2(pairs["sec_c"])
    pairs["decade_c"] = pairs["year_c"] // 10 * 10

    drows = []
    for k, g in enumerate(load_duplicate_groups(raw_dir)):
        g = [t for t in g if t in msd.index and msd.at[t, "sec"] >= MIN_SEC]
        if len(g) >= 2:
            a, b = msd.loc[g[0]], msd.loc[g[1]]
            drows.append((k, g[0], g[1], a["artist"], a["title"], a["sec"], b["sec"]))
    dup = pd.DataFrame(drows, columns=["group", "track_a", "track_b", "artist", "title", "sec_a", "sec_b"])
    dup["x_a"], dup["x_b"] = np.log2(dup["sec_a"]), np.log2(dup["sec_b"])

    dc = _datacos(raw_dir)

    pop = msd[msd["counts"]][["year", "sec"]].copy()
    pop["x"] = np.log2(pop["sec"])
    pop["n_covers"] = pairs.groupby("track_o").size().reindex(pop.index).fillna(0).astype(int)
    pop["is_original"] = pop.index.isin(set(pairs["track_o"]))

    log = pd.DataFrame([
        ("songs with cover lists (SecondHandSongs)", len(songs)),
        ("  skipped: fewer than 2 versions with a year in the MSD", too_few),
        ("  skipped: two versions share the earliest year", tied),
        ("  kept", pairs["song"].nunique()),
        ("original-cover pairs", len(pairs)),
        ("duplicate pairs (same artist and title)", len(dup)),
        ("Da-TACOS pairs (check)", len(dc)),
    ], columns=["step", "count"])
    return pairs, dup, dc, pop.reset_index(), log


def _datacos(raw_dir):
    meta = json.loads((Path(raw_dir) / "datacos" / "da-tacos_coveranalysis_subset_metadata.json").read_text())

    def length(q):
        ms = [float(v["length"]) / 1000 for v in (q.get("mb_performances") or {}).values() if v.get("length")]
        return float(np.median(ms)) if ms else np.nan

    def year(q):
        s = str(q.get("release_year", ""))
        return int(s) if s.isdigit() else np.nan

    rows = []
    for song, perfs in meta.items():
        ps = list(perfs.values())
        o = [q for q in ps if same_artist(q["perf_artist"], q["work_artist"])]
        if len(o) != 1 or len(ps) != 2:
            continue
        o, c = o[0], [q for q in ps if q is not o[0]][0]
        lo, lc, yo, yc = length(o), length(c), year(o), year(c)
        if not (lo >= MIN_SEC and lc >= MIN_SEC and np.isfinite(yc)) or (np.isfinite(yo) and yc < yo):
            continue
        rows.append((song, o["perf_artist"], c["perf_artist"], o["perf_title"], yo, yc, lo, lc))
    dc = pd.DataFrame(rows, columns=["song", "artist_o", "artist_c", "title", "year_o", "year_c", "sec_o", "sec_c"])
    dc["x_o"], dc["x_c"] = np.log2(dc["sec_o"]), np.log2(dc["sec_c"])
    return dc
