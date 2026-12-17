#!/usr/bin/env python3
"""
mc_methods.py — magnitude-of-completeness (Mc) estimators for an earthquake catalog.

An ADDITION to catalog-statistics (the base skill ships MAXC+0.2 in
catalog_stats.py). This module gathers the three standard Mc estimators so a
result can be cross-checked — a single Mc is fragile, and agreement between
independent methods is the reviewer-agent's sanity check.

Methods (numpy; file loading uses pandas):

  1. MAXC  — maximum curvature (Wiemer & Wyss 2000). Mc = magnitude bin with the
             most events (peak of the incremental FMD). Fast but biased low; the
             usual empirical +0.2 correction (Woessner & Wiemer 2005) is offered.

  2. MBS   — b-value stability (Cao & Gao 2002; Woessner & Wiemer 2005). Sweep the
             cutoff Mco upward; b(Mco) is unstable while the sample is incomplete
             and flattens once Mc is reached. Mc = lowest Mco where the b-value
             averaged over the next 0.5 mag agrees with b(Mco) to within its
             Shi-Bolt uncertainty δb.

  3. GFT   — goodness-of-fit test (Wiemer & Wyss 2000). For each Mco fit a GR model
             (Aki-Utsu MLE) and measure the % of the observed cumulative FMD the
             model reproduces, R = 100·(1 − Σ|obs−pred| / Σobs). Mc = lowest Mco
             with R ≥ 90% (95% first if attainable). Falls back to MAXC if neither
             confidence level is reached.

Also provides `lilliefors_exponential` — a Lilliefors-style goodness-of-fit test of
the exponential (Gutenberg-Richter) hypothesis for magnitudes above a candidate Mc.
Continuous values are compared with the asymptotic Lilliefors critical values
(Lilliefors 1969); binned values (dm given) use a median over seeded within-bin spreads
with simulated critical values. Treat the result as approximate.

House rules: MLE not least-squares for every b-value used internally; single
magnitude type only; magnitudes are assumed already binned to `dm`.

Selection rule: events with M >= Mco - dm/2 are kept for a cutoff Mco. For magnitudes
on the dm grid this is the same as M >= Mco; it is written with the half bin so a
cutoff that sits at a bin centre keeps that whole bin (the Aki-Utsu binning correction
uses the same Mco - dm/2). If magnitudes are NOT on the dm grid (ComCat reports 0.01
steps, the default dm is 0.1) events up to dm/2 below the cutoff are included and the
b-values are biased; the output then carries a `warning`.

Usage:
    python mc_methods.py --catalog cat.json --dm 0.1
    python mc_methods.py --mags "1.0,1.1,1.2,..." --dm 0.1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

# Find the shared loader however this file is loaded (run, imported or loaded by path).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _catalog_io import (coarser_grid_step, fix_negative_option, grid_warning,
                         join_warnings, load_events, magtype_warning, off_grid_fraction,
                         parse_mags)

LOG10E = math.log10(math.e)  # 0.4342944819...


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _clean(mags):
    m = np.asarray(mags, float)
    return m[np.isfinite(m)]


def fmd(mags, dm=0.1):
    """Incremental + cumulative frequency-magnitude distribution.

    Returns (centers, incremental, cumulative) with bin centers aligned to dm.
    cumulative[k] = N(M >= centers[k]).
    """
    m = _clean(mags)
    if m.size == 0:
        return np.array([]), np.array([]), np.array([])
    # Bin index by rounding M/dM (half up). Computed from the rounded ratio, not from
    # np.histogram on float edges: with ComCat's 0.01 steps about 10% of magnitudes sit
    # exactly on a 0.1 bin edge, and which side np.histogram puts them on changed between
    # NumPy 1.x and 2.x (Ridgecrest: MAXC 1.1 vs 1.4). Half up matches the M >= Mc - dM/2
    # selection used for the b-value.
    k = np.floor(np.round(m / dm, 6) + 0.5).astype(np.int64)
    k0 = int(k.min())
    inc = np.bincount(k - k0)
    centers = np.round(np.arange(k0, k0 + inc.size) * dm, 4)
    cum = np.cumsum(inc[::-1])[::-1]
    return centers, inc, cum


def b_aki_utsu(mags, mc, dm=0.1):
    """Aki-Utsu MLE b-value on M >= Mc - dm/2, with Shi-Bolt sigma. Returns (b, sigma_b, N).

    The half-bin allowance is deliberate for magnitudes binned to dm (see module doc)."""
    m = _clean(mags)
    m = m[m >= mc - dm / 2 + 1e-9]
    n = int(m.size)
    if n < 2:
        return math.nan, math.nan, n
    mean_m = float(m.mean())
    denom = mean_m - (mc - dm / 2)
    if denom <= 0:
        return math.nan, math.nan, n
    b = LOG10E / denom
    var = float(np.sum((m - mean_m) ** 2) / (n * (n - 1)))
    sigma_b = 2.30 * b * b * math.sqrt(var)
    return b, sigma_b, n


# --------------------------------------------------------------------------- #
# 1. maximum curvature
# --------------------------------------------------------------------------- #
def mc_maxc(mags, dm=0.1, correction=0.2):
    """Mc by maximum curvature. `correction` is the empirical add-on (0.2 default).

    Returns dict {mc, mc_raw, method}.
    """
    centers, inc, _ = fmd(mags, dm)
    if centers.size == 0:
        return {"mc": None, "mc_raw": None, "method": "MAXC"}
    mc_raw = float(centers[int(np.argmax(inc))])
    return {"mc": round(mc_raw + correction, 4), "mc_raw": round(mc_raw, 4),
            "method": f"MAXC+{correction}" if correction else "MAXC"}


# --------------------------------------------------------------------------- #
# 2. b-value stability (MBS)
# --------------------------------------------------------------------------- #
def mc_mbs(mags, dm=0.1, avg_window=0.5):
    """Mc by b-value stability (Cao & Gao 2002 / Woessner & Wiemer 2005).

    For each candidate cutoff Mco, compare b(Mco) with the average of b over the
    next `avg_window` magnitude units; Mc is the first Mco where the two agree to
    within the Shi-Bolt uncertainty δb(Mco).

    Returns dict {mc, method, b_at_mc, sweep:[{mco,b,b_avg,db}]}.
    """
    centers, inc, _ = fmd(mags, dm)
    if centers.size == 0:
        return {"mc": None, "method": "MBS"}
    k = max(1, int(round(avg_window / dm)))
    bs, sig = [], []
    for mco in centers:
        b, s, n = b_aki_utsu(mags, float(mco), dm)
        bs.append(b)
        sig.append(s)
    bs = np.array(bs)
    sig = np.array(sig)

    sweep = []
    mc = None
    for i, mco in enumerate(centers):
        if not np.isfinite(bs[i]) or i + k >= len(centers):
            continue
        window = bs[i:i + k + 1]
        if not np.all(np.isfinite(window)):
            continue
        b_avg = float(np.mean(window))
        db = float(sig[i])
        sweep.append({"mco": round(float(mco), 4), "b": round(float(bs[i]), 4),
                      "b_avg": round(b_avg, 4), "db": round(db, 4)})
        if mc is None and np.isfinite(db) and abs(b_avg - bs[i]) <= db:
            mc = float(mco)
    return {"mc": round(mc, 4) if mc is not None else None,
            "method": "MBS (b-value stability)",
            "b_at_mc": round(float(bs[list(centers).index(mc)]), 4) if mc is not None else None,
            "sweep": sweep}


# --------------------------------------------------------------------------- #
# 3. goodness-of-fit test (GFT)
# --------------------------------------------------------------------------- #
def mc_gft(mags, dm=0.1, levels=(95.0, 90.0)):
    """Mc by the goodness-of-fit test (Wiemer & Wyss 2000).

    For each candidate Mco: fit GR (Aki-Utsu b, a), predict the cumulative FMD, and
    compute R = 100·(1 − Σ|obs−pred|/Σobs) over bins >= Mco. Mc is the lowest Mco
    reaching the first confidence level in `levels` (95% then 90%). If neither is
    reached, fall back to MAXC and flag it.

    Returns dict {mc, confidence, method, R_at_mc, fallback}.
    """
    centers, inc, cum = fmd(mags, dm)
    if centers.size == 0:
        return {"mc": None, "method": "GFT"}
    R = np.full(centers.size, np.nan)
    for i, mco in enumerate(centers):
        b, _, n = b_aki_utsu(mags, float(mco), dm)
        if not np.isfinite(b) or n < 2:
            continue
        a = math.log10(n) + b * float(mco)          # so pred(Mco) = n
        sub = centers[i:]
        obs = cum[i:]
        pred = 10.0 ** (a - b * sub)
        denom = obs.sum()
        if denom <= 0:
            continue
        R[i] = 100.0 * (1.0 - np.abs(obs - pred).sum() / denom)

    for lvl in levels:
        idx = np.where(R >= lvl)[0]
        if idx.size:
            i = int(idx[0])
            return {"mc": round(float(centers[i]), 4), "confidence": lvl,
                    "R_at_mc": round(float(R[i]), 2),
                    "method": "GFT (goodness-of-fit)", "fallback": False}
    # neither confidence reached → fall back to MAXC
    fb = mc_maxc(mags, dm)
    return {"mc": fb["mc"], "confidence": None,
            "R_at_mc": round(float(np.nanmax(R)), 2) if np.any(np.isfinite(R)) else None,
            "method": "GFT (goodness-of-fit) — fell back to MAXC", "fallback": True}


# --------------------------------------------------------------------------- #
# Lilliefors exponentiality test (GR hypothesis check above Mc)
# --------------------------------------------------------------------------- #
N_SPREADS = 21            # seeded within-bin spreads whose median D decides the verdict
# Critical constants c in D_crit = c / sqrt(n) for the median-of-spreads statistic,
# calibrated by simulation on binned GR data (tests/sim_catalog_statistics.py calibrate).
SPREAD_C05 = 1.05
SPREAD_C01 = 1.23


def _ks_exponential(x):
    """KS distance between the sample and the exponential fitted to it (rate 1/mean)."""
    n = x.size
    xs = np.sort(x)
    cdf = -np.expm1(-xs / float(x.mean()))
    return float(max(np.max(np.arange(1, n + 1) / n - cdf), np.max(cdf - np.arange(n) / n)))


def _spread_in_bins(k, dm, lam, rng):
    """One draw of the continuous values: bin edge k*dm plus an offset in [0, dm) from the
    exponential of rate lam truncated to the bin (inverse CDF)."""
    scale = -math.expm1(-lam * dm)                      # P(0 <= T < dm) for the rate lam
    return k * dm - np.log1p(-rng.random(k.size) * scale) / lam


def spread_median_D(k, dm, seed=0, spreads=N_SPREADS):
    """Median KS distance over `spreads` seeded within-bin spreads of the bin indices k.

    The continuous value is measured from the LOWER EDGE of the lowest bin (the Mc - dm/2
    of the Aki-Utsu correction), so index k means the bin [k dm, (k+1) dm). Inside its bin
    each value is drawn from the exponential truncated to the bin, with the rate fitted to
    the binned data, lambda = ln(1 + dm/mean)/dm, where mean = dm * mean(k) is the mean of
    the binned excess measured from the lowest bin (the maximum-likelihood rate of the
    geometric distribution the bin counts follow). Returns (median D, lambda, all D).
    """
    k = np.asarray(k, float)
    mean = dm * float(k.mean())
    lam = math.log1p(dm / mean) / dm
    rng = np.random.default_rng(seed)
    ds = [_ks_exponential(_spread_in_bins(k, dm, lam, rng)) for _ in range(spreads)]
    return float(np.median(ds)), lam, ds


def lilliefors_exponential(values, dm=None, seed=0):
    """Lilliefors-style KS test of exponentiality with an estimated rate.

    `values` should be (M - Mc) for events above a candidate Mc; under GR these are
    exponential with rate lambda = b ln(10). Without dm the values are treated as
    continuous: lambda = 1/mean(values), D is the KS distance to the fitted exponential,
    compared with the asymptotic Lilliefors critical values 1.094/sqrt(n) (5%) and
    1.308/sqrt(n) (1%) (Lilliefors 1969).

    dm: magnitude bin width. Binned values are discrete and the plain test rejects binned
    Gutenberg-Richter data almost always, so with dm given each value is first spread
    inside its bin by a truncated exponential (see spread_median_D), the KS distance is
    computed, and this is repeated for 21 seeded spreads; D is the MEDIAN of those, so
    one random spread does not decide the verdict. The median has a narrower null
    distribution than a single D, so its critical values are not the Lilliefors ones:
    they were set by simulation (c = SPREAD_C05, SPREAD_C01 over sqrt(n)); how close the
    false-rejection rate gets to 5% is in scripts/README.md. The values must be multiples
    of dm (that is, M and Mc on the dm grid); otherwise no test is run and a note says so.

    Returns dict {D, n, lambda, crit_05, crit_01, reject_05, note}. p is NOT computed.
    D None with a note instead of a result when there are too few values, when all values
    are 0, or when the values are not on the dm grid.
    """
    x = _clean(values)
    x = x[x >= -1e-9]
    x = np.maximum(x, 0.0)
    n = int(x.size)
    if n < 4:
        return {"D": None, "n": n, "note": "too few values"}
    if dm is not None:
        tol = min(1e-6, dm / 1000)
        off = off_grid_fraction(x, dm, tol)
        if off > 0.05:
            return {"D": None, "n": n,
                    "note": f"no test run: {100 * off:.0f}% of the values (M - Mc) are not "
                            f"multiples of dm={dm}, so the magnitudes or Mc are off the "
                            f"dm grid (e.g. Mc=1.25 with magnitudes in steps of 0.1). "
                            f"Use the catalog's real resolution as dm and an Mc on that "
                            f"grid"}
        step = coarser_grid_step(x, dm, tol)
        if step is not None:
            return {"D": None, "n": n,
                    "note": f"no test run: the values lie on a grid of {step:g}, coarser "
                            f"than dm={dm}; use dm={step:g}"}
        k = np.round(x / dm)
        if float(k.mean()) <= 0.0:
            return {"D": None, "n": n, "note": "all values are in the lowest bin (zero "
                    "mean): no rate to estimate; nothing above the cutoff to test"}
        D, lam, ds = spread_median_D(k, dm, seed)
        c05, c01 = SPREAD_C05, SPREAD_C01
        note = (f"median of D over {N_SPREADS} seeded truncated-exponential spreads inside "
                f"the dm={dm} bins (seed {seed}; D ranged {min(ds):.4f} to {max(ds):.4f}); "
                f"critical values calibrated by simulation, not exact; see scripts/README.md "
                f"for the measured false-rejection rates")
    else:
        if float(x.mean()) <= 0.0:
            return {"D": None, "n": n, "note": "all values are 0 (zero mean): no rate to "
                    "estimate; nothing above the cutoff to test"}
        lam = 1.0 / float(x.mean())
        D = _ks_exponential(x)
        c05, c01 = 1.094, 1.308           # asymptotic Lilliefors constants (large n)
        note = "asymptotic Lilliefors critical values; approximate"
    return {"D": round(D, 4), "n": n, "lambda": round(lam, 4),
            "crit_05": round(c05 / math.sqrt(n), 4), "crit_01": round(c01 / math.sqrt(n), 4),
            "reject_05": bool(D > c05 / math.sqrt(n)), "note": note}


def gr_exponential_test(mags, mc, dm=0.1, seed=0):
    """Lilliefors test of the GR hypothesis for the events used at cutoff Mc.

    Selects M >= Mc - dm/2 (same rule as the b-value) and tests (M - Mc) as described
    in lilliefors_exponential. Magnitudes and Mc must be on the dm grid, or the result
    is a note and no verdict."""
    m = _clean(mags)
    m = m[m >= mc - dm / 2 + 1e-9]
    return lilliefors_exponential(m - mc, dm=dm, seed=seed)


# --------------------------------------------------------------------------- #
# convenience: all methods at once
# --------------------------------------------------------------------------- #
def estimate_mc_all(mags, dm=0.1, magtypes=None):
    """Run MAXC, MBS and GFT and report agreement (spread in bins).

    Only estimates on the same raw basis count: raw MAXC (no +0.2), MBS, and GFT when
    it reached a confidence level. A GFT that fell back to MAXC+0.2 is not an
    independent estimate and is left out of the comparison. `agree_within_bin` needs
    at least two such estimates; `n_independent_estimates` says how many there were.
    `warning` is present when there is something to flag.
    """
    maxc = mc_maxc(mags, dm)
    mbs = mc_mbs(mags, dm)
    gft = mc_gft(mags, dm)
    gft_fell_back = bool(gft.get("fallback"))
    used = {}
    if maxc["mc_raw"] is not None:
        used["maxc_raw"] = maxc["mc_raw"]
    if mbs["mc"] is not None:
        used["mbs"] = mbs["mc"]
    if gft["mc"] is not None and not gft_fell_back:
        used["gft"] = gft["mc"]
    n_ind = len(used)
    spread_bins = (round((max(used.values()) - min(used.values())) / dm, 2)
                   if n_ind >= 2 else None)
    notes = []
    if gft_fell_back:
        notes.append("GFT reached neither 95% nor 90% and fell back to MAXC+0.2; it is "
                     "left out of the agreement check")
    if n_ind < 2:
        notes.append(f"only {n_ind} independent Mc estimate(s): agreement cannot be "
                     f"judged")
    if spread_bins is not None and spread_bins > 5:
        notes.append(f"the methods differ by {spread_bins} bins ({spread_bins * dm:.2f} "
                     f"magnitude units): at least one Mc is unusable (MBS and GFT can "
                     f"fail on strongly non-GR aftershock data); do not average them")
    warning = join_warnings(*notes, grid_warning(_clean(mags), dm),
                            magtype_warning(magtypes))
    out = {
        "dm": dm,
        "maxc": maxc,
        "mbs": {k: v for k, v in mbs.items() if k != "sweep"},
        "gft": gft,
        "raw_estimates": {"maxc_raw": maxc["mc_raw"], "mbs": mbs["mc"],
                          "gft": gft["mc"]},
        "independent_estimates": used,
        "n_independent_estimates": n_ind,
        "gft_fell_back": gft_fell_back,
        "spread_bins": spread_bins,
        "agree_within_bin": bool(n_ind >= 2 and spread_bins is not None
                                 and spread_bins <= 1.0),
    }
    if warning:
        out["warning"] = warning
    return out


def _load_mags(args):
    """Return (mags, magtypes_or_None) from --mags or --catalog (JSON list/object or CSV)."""
    if args.mags:
        return parse_mags(args.mags), None
    if not args.catalog:
        raise SystemExit("provide --catalog or --mags")
    events, _ = load_events(args.catalog)
    types = [e["magtype"] for e in events]
    return [e["mag"] for e in events], (types if any(t is not None for t in types) else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", help="CSV (mag column) or JSON connector result")
    ap.add_argument("--mags", help="comma-separated magnitudes (quick check)")
    ap.add_argument("--dm", type=float, default=0.1, help="magnitude bin width (default 0.1)")
    ap.add_argument("--lilliefors-mc", type=float, default=None,
                    help="also run the GR (exponential) test above this Mc")
    args = ap.parse_args(fix_negative_option(sys.argv[1:] if argv is None else argv))
    mags, magtypes = _load_mags(args)
    res = estimate_mc_all(mags, dm=args.dm, magtypes=magtypes)
    if args.lilliefors_mc is not None:
        res["lilliefors"] = gr_exponential_test(mags, args.lilliefors_mc, dm=args.dm)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
