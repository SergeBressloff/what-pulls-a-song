# What pulls a song?

Cultural attraction in remix chains (ccMixter, tempo) and cover versions (Million Song Dataset, song length). Final project for *Cultural Evolution* (A. Koshevoy), PSL AI & Society, autumn 2026.

## Run it
```bash
uv sync
uv run jupyter lab notebook.ipynb
```
The notebook loads the clean tables in `data/clean/`. To rebuild them from the raw data:
```bash
uv run python build_data.py           # raw files already in data/raw/
uv run python build_data.py --fetch   # download missing raw files first
```

## Layout
- `notebook.ipynb`: the project (research question, analysis, conclusions, use of AI).
- `pulls/`: code used by the notebook.
	- `ccmixter.py`: crawler and cleaning rules for the remix data.
	- `covers.py`: download and cleaning rules for the cover data.
	- `data.py`: builds and loads the clean tables.
	- `stats.py`: small statistical helpers (pull fit, cluster bootstrap, binned medians).
	- `abm.py`: agent-based model of tempo on the observed remix trees, and its summary statistics.
	- `inference.py`: BayesFlow training and posterior sampling for the ABM.
	- `style.py`: figure style.
- `data/raw/ccmixter/`: the ccMixter API crawl of 11 November 2026 (51,809 uploads).
- `data/raw/msd/`, `data/raw/datacos/`: not in the repository (MSD research licence; Da-TACOS CC BY-NC-SA). `build_data.py --fetch` downloads them.
- `data/clean/`: derived tables and cleaning logs.
- `data/abm/`: the ABM's 41,000 simulations and the trained BayesFlow network; delete them to redo both (about six minutes).
- `figs/`: figures saved by the notebook.

## Data sources
- ccMixter Query API, `ccmixter.org/api/query`. Uploads are under Creative Commons licences.
- Bertin-Mahieux et al. (2011), Million Song Dataset summary file and SecondHandSongs cover lists.
- Yesiler et al. (2019), Da-TACOS cover-analysis metadata, Zenodo record 4717628.
