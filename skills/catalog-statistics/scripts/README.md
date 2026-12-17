# catalog-statistics/scripts

- `catalog_stats.py` — MAXC+0.2 Mc, Aki-Utsu b with Shi-Bolt σ, a-value, FMD.
- `mc_methods.py` — three Mc estimators and a GR goodness-of-fit test.
- `b_positive.py` — the b-positive estimator.
- `_catalog_io.py` — shared loading and input checks (not run directly).

numpy and pandas only. Tests: `python -m pytest tests/test_catalog_statistics.py`
(offline). Every number below that is not from a real catalog comes from
`python tests/sim_catalog_statistics.py` (seeded; the figures were produced by running it).

## Inputs (all three scripts)

- `--catalog file.json`: a connector result `{"events": […]}` or a bare JSON list of events.
- `--catalog file.csv`: one row per event, a magnitude column (`mag`, `magnitude`, …).
  `b_positive.py` also needs a time column (`time`, `origintime`, …) and stops with an
  error message if there is none. A `magtype`/`magType` column is used for the
  mixed-types warning, and an `id`/`eventid` column to order events with equal times.
- Times are read **only by `b_positive.py`**. `catalog_stats.py` and `mc_methods.py` never
  look at them, so a time column of epoch milliseconds or of time of day does not stop them.
- `--mags "1.2,0.8,…"`: a quick list. The first value may be negative. For
  `b_positive.py` the list must be **time ordered** (oldest first); it is used exactly as
  given and never sorted.

## Selection rule and warnings

Events with **M ≥ Mc − dm/2** are used for b (and for the Mc sweeps in `mc_methods.py`);
b-positive keeps differences **δ ≥ δMc − dm/2**. This is deliberate. The scripts assume
magnitudes rounded to `dm`, so the bin centred on Mc contains events from Mc − dm/2 up,
and the Aki-Utsu term `Mc − dm/2` matches. A value exactly at Mc − dm/2 is left out
(1e-9 guard), so on-grid input behaves as M ≥ Mc.

When the magnitudes are **not** on the `dm` grid, the half-bin allowance lets in events
below Mc and b is biased. That is the case for ComCat (0.01 steps) with the default
`dm` of 0.1. The numbers are not changed, but the output gets a `warning` when more than
5% of magnitudes are off the grid. A `warning` is also added when a catalog mixes
magnitude types (needs a `magtype` field or column). Fix: pass `--dm 0.01`, or round
the magnitudes first.

The opposite case also gets a `warning`: if the magnitudes all sit on a grid **coarser**
than `dm` (checked for 2 to 10 times `dm`; needs at least 20 values and 3 distinct
ones), `dm` is finer than the data and b is biased as well. The numbers are not changed;
the warning names the step to use as `--dm`. All scripts that use the grid check
(`catalog_stats.py`, `mc_methods.py`, `b_positive.py`) give both warnings.

## `mc_methods.py` — three Mc estimators + a GR goodness-of-fit test

| function | method | reference |
|---|---|---|
| `mc_maxc(mags, dm, correction)` | **MAXC** — maximum curvature, peak of the incremental FMD (+0.2 by default) | Wiemer & Wyss 2000; Woessner & Wiemer 2005 |
| `mc_mbs(mags, dm)` | **MBS** — b-value stability; first cutoff where b flattens to within Shi-Bolt δb | Cao & Gao 2002; Woessner & Wiemer 2005 |
| `mc_gft(mags, dm)` | **GFT** — goodness-of-fit; lowest cutoff where a GR model reproduces ≥90/95% of the cumulative FMD; falls back to MAXC+0.2 if neither is reached | Wiemer & Wyss 2000 |
| `lilliefors_exponential(values, dm=None, seed=0)` | Lilliefors-style KS test that magnitudes above Mc are exponential; with `dm`, a median over seeded within-bin spreads | Lilliefors 1969 |
| `gr_exponential_test(mags, mc, dm)` | the same test on the events used at cutoff Mc | — |
| `estimate_mc_all(mags, dm)` | runs the three and compares them | — |

```bash
python scripts/mc_methods.py --catalog cat.json --dm 0.1
python scripts/mc_methods.py --mags "1.0,1.1,1.2,..." --dm 0.1 --lilliefors-mc 1.0
```

### Agreement check in `estimate_mc_all`

The comparison uses raw MAXC (without +0.2), MBS and GFT. A method with no result is
left out, and a GFT that fell back to MAXC+0.2 is **not** counted (it is not an
independent estimate). `agree_within_bin` is true only with **at least two** such
estimates within one bin. The output reports `n_independent_estimates`,
`independent_estimates`, `gft_fell_back` and `spread_bins`, and a `warning` when GFT
fell back, when fewer than two estimates exist, or when the spread exceeds 5 bins.

### Lilliefors test and `dm`

Without `dm` the values are treated as continuous: KS distance to the exponential with
rate 1/mean, compared with the asymptotic Lilliefors constants 1.094/√n (5%) and
1.308/√n (1%).

Magnitudes rounded to `dm` are discrete, and the plain test then rejects the
exponential almost always (1.000 in the table below). With `dm` given:

1. **Bins.** A value `x = M − Mc` is the bin index `k = x/dm`. The continuous magnitude
   is measured from the *lower edge* of the lowest bin (the `Mc − dm/2` of the Aki-Utsu
   correction), so index `k` is the bin `[k·dm, (k+1)·dm)`, i.e. magnitudes
   `Mc − dm/2 + k·dm` up to `Mc + dm/2 + k·dm`.
2. **Rate.** `λ = ln(1 + dm/mean)/dm`, with `mean` the mean of the binned excess `k·dm`
   measured from the lowest bin. This is the maximum-likelihood rate of the geometric
   distribution that GR gives for bin counts. It is reported as `lambda`.
3. **Spread.** Each value is drawn again inside its own bin from the exponential with
   rate `λ` *truncated to the bin* (inverse CDF). A flat (uniform) spread is wrong: the
   true spread has more weight in the lower half of the bin, and a uniform one made the
   test over-reject at large N.
4. **One verdict.** The KS distance (to the exponential with rate 1/mean of the spread
   values) is computed for **21 seeded spreads** and `D` is their **median**, so one
   random spread does not decide the result.
5. **Critical values.** The median of D has a narrower distribution than one D, so the
   Lilliefors constants do not apply. The constants used are `c/√n` with `c = 1.05` (5%)
   and `c = 1.23` (1%) (`SPREAD_C05`, `SPREAD_C01` in `mc_methods.py`), the pooled 95% and
   99% quantiles of `√n·D` on simulated binned GR data (dm = 0.1, b = 0.7, 1.0, 1.5,
   N = 1,000 to 50,000, 1,000 trials per cell: 1.045 and 1.227;
   `tests/sim_catalog_statistics.py calibrate`).

Seed dependence on one dataset (b = 1, N = 20,000, dm = 0.1, 100 seeds, `√n·D` against a
5% critical value of 1.05; `... seeds`): a single spread has sd 0.102 and ranges from
0.575 to 1.314, which crosses the critical value; the median of 21 has sd 0.026 and
ranges from 0.703 to 0.828.

If the values are not on the `dm` grid (e.g. `--lilliefors-mc 1.25` with magnitudes in
steps of 0.1, or ComCat's 0.01 steps with `dm = 0.1`), or lie on a coarser grid than
`dm`, **no test is run**: `D` is `null` and `note` says why. All-zero values also return
a `note`.

False-rejection rate at the 5% level on simulated Gutenberg-Richter data binned to
`dm = 0.1`, `dm` given (1,500 trials per cell, standard error about 0.6 points, seeds
different from the calibration; `tests/sim_catalog_statistics.py lilliefors`):

| true b | N = 1,000 | N = 5,000 | N = 20,000 | N = 50,000 |
|---|---|---|---|---|
| 0.7 | 0.053 | 0.057 | 0.055 | 0.052 |
| 1.0 | 0.065 | 0.048 | 0.050 | 0.056 |
| 1.5 | 0.039 | 0.042 | 0.039 | 0.045 |

All 12 cells are between 3.9% and 6.5%. The constants were set at dm = 0.1 only; with
b = 1 and N = 5,000 / 20,000, other bin widths give 0.060 / 0.061 (dm = 0.05) and 0.059 /
0.053 (dm = 0.01), and the plain test on continuous data gives 0.048 / 0.055. The plain
test on data binned to 0.1 without `dm` rejects every time (1.000 at N = 5,000 and 20,000).
The rate is close to 5% but not exact: the cells scatter between 3.9% and 6.5%, so a
borderline result (D within a few percent of the critical value) should not be read as
a sharp yes or no. Small samples (N below 1,000) were not simulated for the `dm` option.

Power at the 5% level (dm = 0.1, 1,500 trials; `... power`):

| alternative to GR | N = 1,000 | N = 5,000 | N = 20,000 |
|---|---|---|---|
| half of the events with b = 0.7, half with b = 1.5 | 0.845 | 1.000 | 1.000 |
| low end rolled off (detection 1 − exp(−(k+1)/3) in bin k) | 1.000 | 1.000 | 1.000 |

### Gotchas

- Every internal b-value is Aki-Utsu **MLE**, never least-squares.
- **MBS runs high on very large catalogs**: with many events δb shrinks, so the
  stability criterion is only satisfied at a high cutoff.
- **MBS and GFT can give unusable Mc on strongly non-GR aftershock data.** On the
  2019 Ridgecrest query below (2026-12-15 catalog, scripts after the 2026-12-17 bin-edge
  fix), with all magnitude types at `--dm 0.1`, raw MAXC is 1.4, MBS 3.4 and GFT 3.4
  (20 bins apart); with `ml` only at `--dm 0.01` they are 1.37, 3.35 and 1.50. (Before
  the fix, on the 2026-11-03 catalog: GFT 3.6; `ml`: 1.29, 3.35 and 1.56.) On clean synthetic GR data (N = 3,000, true Mc 1.0) all three give 1.0.
  The Lilliefors test rejects GR above Mc on that catalog as well (e.g. D = 0.0565 against
  a 5% critical value of 0.0110 for `ml` at `--dm 0.01`, N = 9,182, above Mc 1.49), which is the
  expected sign of a catalog that is not one clean GR line.

## `b_positive.py` — the b-positive estimator (Van der Elst 2021)

Ordinary b is biased **low** when Mc drifts in time (short-term aftershock
incompleteness, STAI). b-positive uses only the **positive differences** between
successive time-ordered magnitudes, which stay exponential with the true slope b when
the threshold drifts.

    b+ = log10(e) / ( mean(δ | δ ≥ δMc) − (δMc − Δm/2) ) ,   δ_i = m_{i+1} − m_i

```bash
python scripts/b_positive.py --mags "1.2,0.8,1.5,..." --dm 0.1   # TIME ORDERED, never sorted
python scripts/b_positive.py --catalog cat.json --dm 0.1         # sorted by parsed UTC time
python scripts/b_positive.py --catalog cat.csv  --dm 0.1         # CSV needs a time column
```

Returns `{b, b_uncertainty (Shi-Bolt), n_pos, n_total, dmc, dm, mean_diff, method,
note, warning (only when set)}`.

**Time and order.** The catalog is sorted by time before differencing; events without a
time are dropped with a warning.
- ISO-8601 text is parsed to UTC (a zone-less time is taken as UTC).
- Numeric times (decimal years such as 2019.5123, epoch seconds or milliseconds, also
  numbers stored as text) are only ordered, as numbers, and never converted to dates.
- Numbers and text mixed in one file is an error. A time of day alone (`03:19:53`) is an
  error too: it cannot be ordered.
- **Events with equal times are ordered by event id** (`id` in JSON, `id`/`eventid` in
  CSV), so the result does not depend on whether the file lists them newest or oldest
  first. Without ids they keep file order and the output says so. The output also says
  how many events share a time. When all times are equal there is no time order; the
  file order is used and the output warns that the result depends on it.

### Where b-positive works and where it fails

Simulated (N = 20,000 events, true b = 1, dm = 0.1; each event drawn above its own
threshold):

- Clean GR, Mc 1.0: Aki-Utsu 0.998 ± 0.007 and b-positive 1.0063 ± 0.0106 (true b = 1);
  true b = 0.8 gives 0.7997 ± 0.0056 and 0.8042 ± 0.0083.
- Threshold decaying with event number (Mc_i = 1.0 + exp(−i/3000), rounded to 0.1),
  5 seeds: ordinary b (Mc = 1.0, all events) averages 0.747; b-positive averages 0.997.
- Threshold in blocks of 500 events alternating 1.0 / 1.5: b-positive 0.9685, 0.991,
  1.0063 (3 seeds).
- **Threshold alternating between adjacent events fails.** 1.0 / 1.5 on alternate
  events: b-positive 0.6982, 0.7049, 0.7243 (3 seeds), σ reported ≈ 0.005. 1.0 / 1.2: 0.9303,
  0.9394, 0.9623. A difference between a low-threshold and a high-threshold event
  carries the threshold step, so positive differences are too large and b comes out
  low while the reported σ stays small. This was simulated only; whether a real catalog
  behaves like this was not tested here.
  `tests/test_catalog_statistics.py::test_doc_bpositive_biased_low_when_mc_alternates_between_adjacent_events`
  checks it.

## Example: 2019 Ridgecrest (real data, one explicit query)

Rerun on 2026-12-15 (same query, through the `comcat` connector) → 17,589 events:
`ml` 17,220, `mlr` 234, `mw` 117, `mh` 17, one without a magnitude (17,588 used).

| selection | `--dm` | Mc | ordinary b | b-positive |
|---|---|---|---|---|
| all types | 0.1 | 1.6 (MAXC+0.2) | 0.6625 ± 0.0063 (N = 8,728) | 0.9053 ± 0.0096 |
| all types | 0.01 | 1.57 | 0.6691 ± 0.0064 (N = 8,614) | 0.8966 ± 0.0091 |
| all types | 0.01 | 1.7 (forced) | 0.6943 ± 0.0074 (N = 7,288) | – |
| `ml` only | 0.01 | 1.57 | 0.7503 ± 0.0067 (N = 8,263) | 0.9378 ± 0.0091 |
| `ml` ≥ 1.0 | 0.01 | – | – | 1.0057 ± 0.0108 (N = 14,801) |
| `ml` ≥ 1.5 | 0.01 | – | – | 1.1118 ± 0.0152 (N = 9,087) |

The earlier run below (2026-11-03) is kept for comparison; the numbers in the rest of
this section, and the MBS/GFT/Lilliefors values above, are from that run.

Run on 2026-11-03 (UTC) through the `comcat` connector. ComCat is revised over time, so
a later run can give different counts and values.

    comcat_search(starttime="2019-07-04T00:00:00", endtime="2019-07-14T00:00:00",
                  latitude=35.77, longitude=-117.599, maxradius_km=60, limit=20000)

→ 17,550 events: `ml` 17,181, `mlr` 234, `mw` 117, `mh` 17, one without a type.
Magnitudes are in 0.01 steps (about 10% fall on a 0.1 grid).

| selection | `--dm` | Mc | ordinary b | b-positive |
|---|---|---|---|---|
| all types | 0.1 | 1.6 (MAXC+0.2) | 0.6615 ± 0.0063 (N = 8,710) | 0.9047 ± 0.0096 |
| all types | 0.01 | 1.7 | 0.6934 ± 0.0074 (N = 7,276) | 0.8964 ± 0.0091 |
| `ml` only | 0.01 | 1.49 | 0.7282 ± 0.0062 (N = 9,182) | 0.9376 ± 0.0091 |
| `ml` ≥ 1.0 | 0.01 | – | – | 1.0051 ± 0.0108 (N = 14,765) |
| `ml` ≥ 1.5 | 0.01 | – | – | 1.1108 ± 0.0152 (N = 9,067) |

b-positive for the `ml` rows uses the default δMc = dm; with δMc = 0.1 it is 0.9715 ±
0.0103 (`ml` only) and 1.1411 ± 0.0175 (`ml` ≥ 1.5). The `all types, dm 0.1` rows carry
the off-grid and mixed-type warnings. Four pairs of events in the query share their time
(three pairs after the `ml` ≥ 1.5 cut); they are ordered by event id. Before this
rule the connector result (newest first) gave 0.8965 and the same query as a USGS CSV with
`orderby=time-asc` gave 0.8963 for "all types, 0.01"; both now give 0.8964. The b-values depend on the selection and are not
one clean number; b-positive also rises with the cutoff here. The cause was not
investigated.
Reproduce: save the search to JSON (`save_to`), then
`python scripts/catalog_stats.py --catalog ridgecrest.json --dm 0.1`, and likewise
`mc_methods.py` and `b_positive.py`; for the `ml` rows filter `magtype == "ml"` first.
