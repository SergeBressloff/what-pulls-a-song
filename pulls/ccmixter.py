"""ccMixter remixes: download, cleaning and the tables used in the notebook.

Cleaning rules:
- Tempo is the BPM typed by the uploader. Anything that is not a number between 40 and 250 is missing.
- A remix's source: if it lists several, the first that is itself a remix (so chains can be traced),
  else the first a cappella, else the first listed. Only sources with a tempo count; sources deleted
  from the site are ignored.
- Step classes on d = log2(remix BPM / source BPM): 'keep' if the tempo is the same allowing for
  rounding (|d| < 0.015, about 1%), 'octave' if exactly doubled or halved (||d| - 1| < 0.03),
  'change' otherwise.
"""

import http.client
import json
import re
import time
import urllib.request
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


def load_raw(raw_dir):
    rows = []
    for f in sorted(Path(raw_dir).glob("page_*.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines()]
    return rows


def build(raw_dir):
    """Return the uploads, pairs and chains tables and a cleaning log."""
    raw = load_raw(raw_dir)
    up = pd.DataFrame({
        "id": [u["id"] for u in raw],
        "user": [u["user"] for u in raw],
        "date": pd.to_datetime([u["date"] for u in raw], format="%a, %b %d, %Y @ %I:%M %p", errors="coerce"),
        "kind": [_kind(_tags(u)) for u in raw],
        "bpm": [_bpm(u["bpm"]) for u in raw],
        "genres": [";".join(sorted(g for g in _tags(u) if g in GENRES)) for u in raw],
        "sources": [[p for p in u["parents"] if isinstance(p, int)] for u in raw],
    }).drop_duplicates("id").set_index("id")
    up["sources"] = [[p for p in ps if p in up.index] for ps in up["sources"]]
    up["n_sources"] = up["sources"].str.len()
    up["source"] = [_pick_source(ps, up) for ps in up["sources"]]
    up["generation"] = _generations(up["sources"].to_dict())
    up["n_remixes"] = pd.Series([p for ps in up["sources"] for p in ps]).value_counts().reindex(up.index).fillna(0).astype(int)

    pairs = _pairs(up)
    chains = _chains(up)
    rem = up["kind"] == "remix"
    log = pd.DataFrame([
        ("uploads", len(up)),
        ("  remixes", int(rem.sum())),
        ("  a cappellas", int((up["kind"] == "acappella").sum())),
        ("  samples and other", int(up["kind"].isin(["sample", "other"]).sum())),
        ("remixes with a tempo (a number between 40 and 250 BPM)", int((rem & up["bpm"].notna()).sum())),
        ("remix-source pairs, both with a tempo", len(pairs)),
        ("  same tempo (keep)", int((pairs["step"] == "keep").sum())),
        ("  double or half (set aside)", int((pairs["step"] == "octave").sum())),
        ("  changed tempo", int((pairs["step"] == "change").sum())),
        ("remixes 2 or more steps down a chain", int((chains["steps"] >= 2).sum())),
    ], columns=["step", "count"])
    up = up.drop(columns="sources").reset_index()
    return up, pairs, chains, log


def _pick_source(ps, up):
    ps = [p for p in ps if pd.notna(up.at[p, "bpm"])]
    for kind in ("remix", "acappella"):
        hit = [p for p in ps if up.at[p, "kind"] == kind]
        if hit:
            return hit[0]
    return ps[0] if ps else pd.NA


def _generations(sources):
    gen = {}
    for start in sources:
        stack = [start]
        while stack:
            i = stack[-1]
            todo = [p for p in sources.get(i, []) if p not in gen and p not in stack]
            if todo:
                stack += todo
                continue
            gen[i] = 1 + max((gen.get(p, 0) for p in sources.get(i, [])), default=-1)
            stack.pop()
    return pd.Series(gen)


def _pairs(up):
    r = up[(up["kind"] == "remix") & up["bpm"].notna() & up["source"].notna()]
    s = up.loc[r["source"].astype(int)]
    out = pd.DataFrame({
        "remix": r.index, "source": s.index, "user": r["user"].to_numpy(), "date": r["date"].to_numpy(),
        "source_kind": s["kind"].to_numpy(), "n_sources": r["n_sources"].to_numpy(),
        "generation": r["generation"].to_numpy(), "genres": r["genres"].to_numpy(),
        "bpm_source": s["bpm"].to_numpy(), "bpm_remix": r["bpm"].to_numpy(),
    })
    out["x_source"] = np.log2(out["bpm_source"])
    out["x_remix"] = np.log2(out["bpm_remix"])
    out["d"] = out["x_remix"] - out["x_source"]
    out["step"] = np.select([out["d"].abs() < KEEP_TOL, (out["d"].abs() - 1).abs() < OCTAVE_TOL],
                            ["keep", "octave"], "change")
    prior, n = usual_tempo(up)
    out["usual_tempo"] = out["remix"].map(prior)
    out["usual_tempo_n"] = out["remix"].map(n).astype(int)
    return out


def usual_tempo(up):
    """A remixer's usual tempo for each remix: median log2 BPM of their other remixes (at least 3)."""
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
    """For each remix with a tempo, follow sources upward to the root of its chain."""
    src = up["source"].dropna().astype(int).to_dict()
    rows = []
    for i in up.index[(up["kind"] == "remix") & up["bpm"].notna()]:
        line = [i]
        while line[-1] in src and src[line[-1]] not in line:
            line.append(src[line[-1]])
        if len(line) >= 2:
            rows.append((i, line[-1], len(line) - 1))
    ch = pd.DataFrame(rows, columns=["remix", "root", "steps"])
    ch["x_root"] = np.log2(up.loc[ch["root"], "bpm"].to_numpy())
    ch["x_remix"] = np.log2(up.loc[ch["remix"], "bpm"].to_numpy())
    ch["kept_root"] = (ch["x_remix"] - ch["x_root"]).abs() < KEEP_TOL
    return ch
