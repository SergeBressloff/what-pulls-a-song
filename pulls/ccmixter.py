"""ccMixter remix lineages: download, cleaning and the tables used in the notebook.

Cleaning rules (frozen 2026-12-05):
- Upload kind from tags: 'remix', else 'acappella', else 'sample' (sample or stem), else 'other'.
- BPM: a plain number typed by the uploader; anything else, and values outside 40-250, count as missing.
- Parent links are dropped when the parent is not in the data (deleted upload) or was uploaded after
  the child (same timestamp: higher id counts as later). The remaining graph is acyclic.
- Model parent of a remix: among parents with a valid BPM, the first remix, else the first a cappella,
  else the first other upload.
- Single-parent remix: exactly one parent listed, a source count of 1 (or none recorded), and that parent
  kept by the rule above. The main pair analyses use single-parent remixes; all remixes with a model
  parent are the sensitivity set.
- Chains follow model parents upward until a parent has no model parent; the top is the chain's root.
  Few chains of 3+ steps are single-parent at every step, so chain analyses use model parents and
  the all-single-parent chains are a check.
- Self-remixes (same user as the parent) stay in the graph but are flagged and left out of pair analyses.
- Step classes, on d = log2(remix BPM / parent BPM): keep if |d| < 0.015 (within about 1%),
  octave if ||d| - 1| < 0.03 (doubled or halved), change otherwise.
- Remixer prior: median log2 BPM of the remixer's other remixes with a valid BPM (leave-one-out),
  defined when there are at least 3 of them.
"""

import http.client
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

API = "http://ccmixter.org/api/query"
PAGE = 200
BPM_RANGE = (40, 250)
KEEP_TOL = 0.015
OCTAVE_TOL = 0.03
MIN_PRIOR_N = 3
GENRES = ["hip_hop", "electronic", "downtempo", "ambient", "chill", "trip_hop", "rock", "pop", "dubstep", "house",
          "experimental", "funk", "jazz", "reggae", "dnb", "drum_and_bass", "techno", "trance", "folk", "acoustic",
          "rnb", "soul", "lounge", "breakbeat", "dance", "instrumental", "world", "classical", "cinematic"]


def _get(params, tries=4):
    http.client._MAXLINE = 50_000_000
    http.client._MAXHEADERS = 100_000
    for k in range(tries):
        try:
            req = urllib.request.Request(f"{API}?{params}", headers={"User-Agent": "research-script"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read().decode("utf-8", errors="replace")
            try:
                return json.loads(body)
            except json.JSONDecodeError:
                fixed = re.sub(r'(:\s*)(-?0\d+(?:\.\d+)?|\d[\w.]*[a-zA-Z_][\w.]*)(\s*[,}\]])', r'\1"\2"\3', body)
                return json.loads(fixed, strict=False)
        except Exception as e:
            print("retry", k, params, type(e).__name__, flush=True)
            time.sleep(3 * (k + 1))
    return None


def _slim(u):
    ex = u.get("upload_extra") or {}
    audio = [f for f in (u.get("files") or []) if (f.get("file_format_info") or {}).get("media-type") == "audio"]
    return {
        "id": u["upload_id"], "name": u.get("upload_name"), "user": u.get("user_name"),
        "date": u.get("upload_date_format"), "bpm": ex.get("bpm"), "usertags": ex.get("usertags"),
        "ccud": ex.get("ccud"), "systags": ex.get("systags"),
        "length": (audio[0].get("file_format_info") or {}).get("ps") if audio else None,
        "parents": [p.get("upload_id") for p in (u.get("remix_parents") or [])],
        "num_sources": u.get("upload_num_sources"), "num_scores": u.get("upload_num_scores"),
        "license": u.get("license_name"),
    }


def crawl(out_dir):
    """Download every upload's metadata, 200 per request, into page_*.jsonl files (resumable)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = int(_get("f=count")[0])
    for off in range(0, total + PAGE, PAGE):
        f = out_dir / f"page_{off:06d}.jsonl"
        if f.exists():
            continue
        rows = _get(f"f=json&dataview=upload_list_wide&sort=id&ord=asc&limit={PAGE}&offset={off}")
        if rows is None:
            print("failed page", off, flush=True)
            continue
        f.write_text("".join(json.dumps(_slim(u)) + "\n" for u in rows))
        time.sleep(0.5)


def _tags(u):
    return {t for t in ",".join(str(x or "") for x in (u["usertags"], u["ccud"])).split(",") if t}


def _kind(tags):
    if "remix" in tags:
        return "remix"
    if "acappella" in tags:
        return "acappella"
    if "sample" in tags or "stem" in tags:
        return "sample"
    return "other"


def _bpm(v):
    s = str(v if v is not None else "").strip()
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        return np.nan
    x = float(s)
    return x if BPM_RANGE[0] <= x <= BPM_RANGE[1] else np.nan


def _seconds(ps):
    if not ps or ":" not in str(ps):
        return np.nan
    parts = str(ps).split(":")
    if not all(p.isdigit() for p in parts):
        return np.nan
    return float(sum(int(p) * 60 ** i for i, p in enumerate(reversed(parts))))


def load_raw(raw_dir):
    rows = []
    for f in sorted(Path(raw_dir).glob("page_*.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines()]
    return rows


def build(raw_dir):
    """Return (uploads, edges, pairs, chains, log) as DataFrames plus a list of cleaning counts."""
    raw = load_raw(raw_dir)
    log = [("uploads downloaded", len(raw))]
    up = pd.DataFrame({
        "id": [u["id"] for u in raw],
        "user": [u["user"] for u in raw],
        "date": pd.to_datetime([u["date"] for u in raw], format="%a, %b %d, %Y @ %I:%M %p", errors="coerce"),
        "kind": [_kind(_tags(u)) for u in raw],
        "bpm_entered": [u["bpm"] not in (None, 0, "0", "") for u in raw],
        "bpm": [_bpm(u["bpm"]) for u in raw],
        "sec": [_seconds(u["length"]) for u in raw],
        "genres": [";".join(sorted(g for g in _tags(u) if g in GENRES)) for u in raw],
        "n_listed": [len(u["parents"]) for u in raw],
        "num_sources": [pd.to_numeric(u["num_sources"], errors="coerce") for u in raw],
    }).drop_duplicates("id").set_index("id")
    log += [(f"  {k}", int(v)) for k, v in up["kind"].value_counts().items()]
    rem = up["kind"] == "remix"
    log.append(("remixes with a BPM entered", int((rem & up["bpm_entered"]).sum())))
    log.append(("remixes with a valid BPM (numeric, 40-250)", int((rem & up["bpm"].notna()).sum())))

    links = pd.DataFrame([(p, u["id"], k) for u in raw for k, p in enumerate(u["parents"])],
                         columns=["parent", "child", "order"])
    links = links[pd.to_numeric(links["parent"], errors="coerce").notna()].astype({"parent": int})
    links = links.drop_duplicates(["parent", "child"])
    log.append(("parent links listed", len(links)))
    known = links["parent"].isin(up.index)
    log.append(("  dropped: parent not in the data (deleted)", int((~known).sum())))
    links = links[known]
    pd_, cd_ = up.loc[links["parent"], "date"].to_numpy(), up.loc[links["child"], "date"].to_numpy()
    later = (pd_ > cd_) | ((pd_ == cd_) & (links["parent"].to_numpy() > links["child"].to_numpy()))
    log.append(("  dropped: parent uploaded after the child", int(later.sum())))
    edges = links[~later].copy()
    edges["self"] = up.loc[edges["parent"], "user"].to_numpy() == up.loc[edges["child"], "user"].to_numpy()
    log.append(("parent links kept", len(edges)))

    kids = edges.groupby("parent").size()
    up["n_children"] = kids.reindex(up.index).fillna(0).astype(int)
    par = edges.sort_values(["child", "order"]).groupby("child")["parent"].apply(list)
    up["generation"] = _generations(up, par)

    ok = up["bpm"].notna()
    model = {}
    for c, ps in par.items():
        cand = [p for p in ps if ok[p]]
        if not cand:
            continue
        k = up.loc[cand, "kind"].to_numpy()
        pick = [p for p, kk in zip(cand, k) if kk == "remix"] or [p for p, kk in zip(cand, k) if kk == "acappella"] or cand
        model[c] = pick[0]
    up["model_parent"] = pd.Series(model, dtype="Int64").reindex(up.index)
    n_kept = par.reindex(up.index).apply(lambda v: len(v) if isinstance(v, list) else 0)
    up["single_parent"] = (up["n_listed"] == 1) & (n_kept == 1) & (up["num_sources"].isna() | (up["num_sources"] <= 1))

    pairs = _pairs(up, edges)
    log.append(("remixes with a valid BPM and a model parent with a valid BPM", len(pairs)))
    log.append(("  of which self-remixes (left out of pair analyses)", int(pairs["self"].sum())))
    log.append(("  of which single-parent, not self (main pair set)", int((pairs["single_parent"] & ~pairs["self"]).sum())))
    log.append(("  of which with a remixer prior (3+ other remixes)", int(pairs["prior"].notna().sum())))
    chains = _chains(up)
    log.append(("remixes in chains of 2+ steps", int((chains["steps"] >= 2).sum())))
    return up.reset_index(), edges.reset_index(drop=True), pairs, chains, pd.DataFrame(log, columns=["step", "count"])


def _generations(up, par):
    gen = {}
    for i in up.reset_index().sort_values(["date", "id"])["id"]:
        ps = par.get(i, [])
        gen[i] = 1 + max(gen[p] for p in ps) if ps else 0
    return pd.Series(gen).reindex(up.index)


def _pairs(up, edges):
    r = up[(up["kind"] == "remix") & up["bpm"].notna() & up["model_parent"].notna()]
    p = up.loc[r["model_parent"].astype(int)]
    out = pd.DataFrame({
        "remix": r.index, "parent": p.index, "user": r["user"].to_numpy(), "parent_user": p["user"].to_numpy(),
        "date": r["date"].to_numpy(), "parent_kind": p["kind"].to_numpy(), "single_parent": r["single_parent"].to_numpy(),
        "generation": r["generation"].to_numpy(), "genres": r["genres"].to_numpy(),
        "bpm_parent": p["bpm"].to_numpy(), "bpm_remix": r["bpm"].to_numpy(),
    })
    out["self"] = out["user"] == out["parent_user"]
    out["x_parent"] = np.log2(out["bpm_parent"])
    out["x_remix"] = np.log2(out["bpm_remix"])
    out["d"] = out["x_remix"] - out["x_parent"]
    out["step"] = np.select([out["d"].abs() < KEEP_TOL, (out["d"].abs() - 1).abs() < OCTAVE_TOL],
                            ["keep", "octave"], "change")
    prior, n = _loo_prior(up)
    out["prior"] = out["remix"].map(prior)
    out["prior_n"] = out["remix"].map(n).astype(int)
    return out


def _loo_prior(up):
    r = up[(up["kind"] == "remix") & up["bpm"].notna()]
    x = np.log2(r["bpm"])
    prior, n = {}, {}
    for idx in r.groupby("user").groups.values():
        v = x.loc[idx].to_numpy()
        for j, i in enumerate(idx):
            n[i] = len(v) - 1
            prior[i] = np.median(np.delete(v, j)) if len(v) - 1 >= MIN_PRIOR_N else np.nan
    return pd.Series(prior), pd.Series(n)


def _chains(up):
    mp = up["model_parent"].dropna().astype(int).to_dict()
    single = up["single_parent"].to_dict()
    rows = []
    for i in up.index[(up["kind"] == "remix") & up["bpm"].notna()]:
        line, all_single = [i], True
        while line[-1] in mp and mp[line[-1]] not in line:
            all_single &= bool(single[line[-1]])
            line.append(mp[line[-1]])
        if len(line) >= 2:
            rows.append((i, line[-1], len(line) - 1, all_single))
    ch = pd.DataFrame(rows, columns=["remix", "root", "steps", "all_single"])
    ch["x_root"] = np.log2(up.loc[ch["root"], "bpm"].to_numpy())
    ch["x_remix"] = np.log2(up.loc[ch["remix"], "bpm"].to_numpy())
    ch["kept_root"] = (ch["x_remix"] - ch["x_root"]).abs() < KEEP_TOL
    return ch
