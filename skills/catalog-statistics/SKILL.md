---
name: catalog-statistics
description: >-
  Frequency-magnitude statistics for an earthquake catalog: magnitude of completeness
  Mc (maximum-curvature), Gutenberg-Richter b-value by Aki-Utsu maximum-likelihood
  (NOT least-squares) with Shi-Bolt uncertainty, a-value, and the incremental+cumulative
  FMD. Use whenever the user wants a b-value, Mc, completeness assessment, or a
  frequency-magnitude plot for a catalog — including induced-seismicity monitoring
  where b-value and Mc are the headline metrics. Self-contained (numpy/pandas only).
license: MIT
category: geoscience
---

# catalog-statistics

Computes the headline frequency-magnitude metrics for a catalog. Reads a CSV (a
`mag` column) or a connector search result (`{"events":[{"mag":…}]}` from
`comcat`/`fdsnws`), so it chains directly off the data connectors.

## Method (and why)

- **Mc — maximum curvature (MAXC) + 0.2.** Peak of the incremental FMD, plus the
  empirical Woessner–Wiemer correction. `mc_methods.py` adds two more estimators
  (b-value stability, goodness-of-fit) so Mc can be cross-checked.
- **b-value — Aki-Utsu MLE**, `b = log10(e) / (mean(M|M≥Mc) − (Mc − dM/2))`. We do
  **not** fit a least-squares slope to the cumulative FMD: it is biased, and fitting
  it is a common review error.
- **Uncertainty — Shi & Bolt (1982)**, `σ_b = 2.30·b²·√(Σ(M−M̄)²/(N(N−1)))`.
- **a-value** from `log10 N(≥Mc) + b·Mc`.
- **Selection rule: M ≥ Mc − dM/2** (and, for b-positive, difference ≥ δMc − dM/2).
  This is deliberate. Magnitudes are assumed rounded to `dM`, so the bin centred on Mc
  holds events from Mc − dM/2 up, and the formula's `Mc − dM/2` correction matches
  that. If the magnitudes are **not** on the `dM` grid (ComCat gives 0.01 steps, the
  default `dM` is 0.1) events up to dM/2 below Mc are included and b is biased; the
  output then carries a `warning`. Set `--dm` to the catalog's real resolution, or
  round the magnitudes first. A `warning` also appears when the catalog mixes
  magnitude types.

## Usage

```bash
python scripts/catalog_stats.py --catalog catalog.json --dm 0.1
python scripts/catalog_stats.py --catalog catalog.csv --mc 1.8   # force Mc
python scripts/catalog_stats.py --mags "1.2,1.3,1.5,2.0,2.1"     # quick check
python scripts/mc_methods.py --catalog catalog.json --dm 0.1      # MAXC / MBS / GFT
python scripts/b_positive.py --catalog catalog.csv --dm 0.1       # needs a time column
```

`--catalog` takes a connector result (`{"events":[…]}`), a bare JSON list of events,
or a CSV. A magnitude list may start with a negative value (`--mags "-1.0,0.5,…"`).
`b_positive.py` needs times (JSON `time` field or CSV time column) and sorts by parsed
UTC time; with `--mags` the list must already be time ordered.

Output JSON of `catalog_stats.py`: `{n_total, mag_min, mag_max, mc, mc_method, b,
b_uncertainty, a, n, mean_mag, dm, method, n_warning, warning (only when set), fmd:[…]}`.
`mc_method` is `user-supplied` whenever `--mc` is given, and `MAXC+0.2` otherwise.

## Verified

Tests: `python -m pytest tests/test_catalog_statistics.py` (offline). Simulations
behind the numbers below: `python tests/sim_catalog_statistics.py` (seeded).

- Synthetic binned Gutenberg-Richter, N = 20,000, Mc 1.0, dM 0.1, seed 1: true b = 1.0
  gives Aki-Utsu 0.998 ± 0.007; true b = 0.8 gives 0.7997 ± 0.0056.
- **Real ComCat catalog, one explicit query**, run 2026-12-15 with the `comcat`
  connector: `starttime=2019-07-04T00:00:00 endtime=2019-07-14T00:00:00
  latitude=35.77 longitude=-117.599 maxradius_km=60`, no magnitude limit → 17,589
  events (17,220 `ml`, 234 `mlr`, 117 `mw`, 17 `mh`, 1 without a magnitude, so 17,588
  used). ComCat is revised over time, so a later run can differ; the 2026-11-03 run
  of the same query returned 17,550 events and b = 0.6615 at `--dm 0.1`.
  - All events, default `--dm 0.1`: Mc 1.6 (MAXC+0.2), b = 0.6625 ± 0.0063, N = 8,728.
    The tool warns here: 90% of the magnitudes are not multiples of 0.1, and the
    types are mixed.
  - All events, `--dm 0.01`: Mc 1.57, b = 0.6691 ± 0.0064, N = 8,614. With
    `--mc 1.7`: b = 0.6943 ± 0.0074, N = 7,288.
  - `ml` events only, `--dm 0.01`: Mc 1.57, b = 0.7503 ± 0.0067, N = 8,263.
  - b-positive, same query, `--dm 0.01`: 0.8966 ± 0.0091 (all types), 0.9378 ± 0.0091
    (`ml` only), 1.0057 ± 0.0108 (`ml` ≥ 1.0 only, N = 14,801), 1.1118 ± 0.0152
    (`ml` ≥ 1.5 only, N = 9,087). **b-positive changes with the magnitude cutoff and
    the magnitude type**: quote it together with that selection.
  - Different selections give different b (ordinary 0.66 to 0.75, b-positive 0.90 to
    1.11 above). None of them is "the" Ridgecrest b.

## Reviewer gotchas this skill respects

- **MLE, not least-squares** for b.
- **Fit only M ≥ Mc − dM/2**; `dM` binning consistent between Mc and b (see above).
- **Report σ_b** (Shi-Bolt) and **N**; warns when `N < 50` (unstable b).
- **Mc is fragile:** short-term aftershock incompleteness (STAI) right after a
  mainshock raises the true Mc and biases b low — MAXC will underestimate Mc there.
  Always check Mc stability before trusting an aftershock b-value.
- **MBS and GFT can give unusable Mc on strongly non-GR aftershock data.** On the
  Ridgecrest query above (all types, `--dm 0.1`) raw MAXC gives 1.4, MBS 3.4 and GFT
  3.4, 20 bins apart; with `ml` only at `--dm 0.01` they give 1.37, 3.35 and 1.50
  (2026-12-17, after the bin-edge fix below).
  `mc_methods.py` warns when the spread exceeds 5 bins. Do not average them.
- **Bins are assigned by rounding M/dM half up**, not by `np.histogram` on float edges.
  With 0.01-step magnitudes about 10% sit exactly on a 0.1 edge, and before 2026-12-17
  their bin depended on the NumPy version (Ridgecrest, `--dm 0.1`: Mc 1.6 and b 0.6625
  with NumPy 2, Mc 1.3 and b 0.5985 with NumPy 1.x). Half up matches the M ≥ Mc − dM/2
  selection. If you see Mc 1.3 / b 0.60 on that query, the scripts are older than this fix.
- **b-positive is not robust to every change of detection threshold.** It copes with
  a threshold that drifts slowly. If the threshold changes between *adjacent* events
  it is biased low with a small reported σ (simulation in `scripts/README.md`).
- **Single magnitude type only** — do not mix ML/Md/Mw in one FMD.

## Also in `scripts/`

- `mc_methods.py`: MAXC, MBS (b-value stability), GFT (goodness-of-fit) and a
  Lilliefors test of the exponential (GR) hypothesis; `estimate_mc_all` compares them.
- `b_positive.py`: b-positive (Van der Elst 2021).
- Not implemented: spatial/temporal b-value maps, Omori-Utsu, ETAS.
