"""Rebuild data/clean/ from data/raw/.

    uv run python build_data.py           # raw files already in data/raw/
    uv run python build_data.py --fetch   # download missing raw files first (ccMixter crawl takes ~5 min)
"""

import sys

from pulls import data

if __name__ == "__main__":
    out = data.build(fetch="--fetch" in sys.argv)
    print(out["remix_log"].to_string(index=False))
    print(out["cover_log"].to_string(index=False))
