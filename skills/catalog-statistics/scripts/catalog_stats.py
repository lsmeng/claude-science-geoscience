#!/usr/bin/env python3
"""
catalog_stats.py — frequency-magnitude statistics for an earthquake catalog.

Self-contained (numpy + pandas only, NO seismostats dependency) implementation of
the headline monitoring metrics:

  - Magnitude of completeness Mc   (maximum-curvature, MAXC, with the usual +0.2)
  - b-value                        (Aki-Utsu maximum-likelihood — NOT least squares)
  - b-value uncertainty            (Shi & Bolt 1982)
  - a-value                        (from the fit)
  - the frequency-magnitude distribution (incremental + cumulative)

Why MLE and not a least-squares slope: fitting a line to the cumulative FMD is
biased and the reviewer skill flags it. Aki-Utsu MLE is the correct estimator:

    b   = log10(e) / ( mean(M | M>=Mc) - (Mc - dM/2) )
    σ_b = 2.30 * b^2 * sqrt( Σ (M - mean)^2 / (N (N-1)) )        (Shi & Bolt)

Input: a catalog with magnitudes. Accepts
  --catalog file.csv   (a column named mag/magnitude/Magnitude)
  --catalog file.json  (a comcat/fdsns connector search result: {"events":[{"mag":..}]})
  --mags "1.2,3.4,..." (comma list, for quick checks)

Usage:
  python catalog_stats.py --catalog cat.json --dm 0.1
  python catalog_stats.py --catalog cat.csv --mc 1.8      # force Mc instead of MAXC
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
from _catalog_io import (fix_negative_option, grid_warning, join_warnings, load_events,
                         magtype_warning, parse_mags)

LOG10E = math.log10(math.e)  # 0.4342944819...


def frequency_magnitude_distribution(mags, dm=0.1):
    """Return (bin_centers, incremental_counts, cumulative_counts) for the FMD."""
    mags = np.asarray(mags, float)
    mags = mags[np.isfinite(mags)]
    if mags.size == 0:
        return np.array([]), np.array([]), np.array([])
    # Bin index by rounding M/dM (half up). Computed from the rounded ratio, not from
    # np.histogram on float edges: with ComCat's 0.01 steps about 10% of magnitudes sit
    # exactly on a 0.1 bin edge, and which side np.histogram puts them on changed between
    # NumPy 1.x and 2.x (Ridgecrest: MAXC 1.1 vs 1.4). Half up matches the M >= Mc - dM/2
    # selection used for the b-value.
    k = np.floor(np.round(mags / dm, 6) + 0.5).astype(np.int64)
    k0 = int(k.min())
    incremental = np.bincount(k - k0)
    centers = np.round(np.arange(k0, k0 + incremental.size) * dm, 4)
    cumulative = np.cumsum(incremental[::-1])[::-1]  # N(>=M)
    return centers, incremental, cumulative


def mc_maxc(mags, dm=0.1, correction=0.2):
    """Magnitude of completeness by maximum curvature (peak of the incremental FMD).

    correction: the empirical +0.2 (Woessner & Wiemer 2005) added to the raw MAXC.
    """
    centers, incremental, _ = frequency_magnitude_distribution(mags, dm)
    if centers.size == 0:
        return None
    mc_raw = float(centers[int(np.argmax(incremental))])
    return round(mc_raw + correction, 4)


def b_value_aki_utsu(mags, mc, dm=0.1):
    """Aki-Utsu MLE b-value (+ Shi-Bolt σ, a-value) on events with M >= Mc - dm/2.

    The half-bin allowance is deliberate: for magnitudes binned to dm it keeps the whole
    bin centred on Mc, matching the (Mc - dm/2) binning correction in the formula. If
    magnitudes are not on the dm grid it admits events up to dm/2 below Mc and biases b
    (analyze() then adds a `warning`).

    Returns a dict with b, b_uncertainty, a, n, mean_mag, mc, dm.
    """
    mags = np.asarray(mags, float)
    m = mags[np.isfinite(mags) & (mags >= mc - dm / 2 + 1e-9)]
    n = int(m.size)
    if n < 2:
        return {"error": "too few events >= Mc", "n": n, "mc": mc}
    mean_m = float(m.mean())
    denom = mean_m - (mc - dm / 2)
    if denom <= 0:
        return {"error": "non-positive (mean - (Mc - dM/2)); check Mc/dM", "n": n,
                "mean_mag": mean_m, "mc": mc}
    b = LOG10E / denom
    # Shi & Bolt (1982) uncertainty
    var = float(np.sum((m - mean_m) ** 2) / (n * (n - 1)))
    sigma_b = 2.30 * b * b * math.sqrt(var)
    # a-value: log10 N(>=Mc) + b*Mc
    a = math.log10(n) + b * mc
    return {
        "b": round(b, 4),
        "b_uncertainty": round(sigma_b, 4),
        "a": round(a, 4),
        "n": n,
        "mean_mag": round(mean_m, 4),
        "mc": mc,
        "dm": dm,
        "method": "Aki-Utsu MLE; Shi-Bolt sigma",
        "n_warning": None if n >= 50 else f"N={n} < 50: b-value unstable (reviewer WARN)",
    }


def analyze(mags, dm=0.1, mc=None, magtypes=None):
    """Mc (forced, or MAXC+0.2) and the Aki-Utsu b-value. `magtypes` (optional, one per
    magnitude) is only used to warn when the catalog mixes magnitude types."""
    mags = np.asarray(mags, float)
    mags = mags[np.isfinite(mags)]
    if mags.size == 0:
        return {"error": "no finite magnitudes"}
    mc_supplied = mc is not None
    if not mc_supplied:
        mc = mc_maxc(mags, dm)
    res = {"n_total": int(mags.size), "mag_min": round(float(mags.min()), 2),
           "mag_max": round(float(mags.max()), 2),
           "mc": mc, "mc_method": "user-supplied" if mc_supplied else "MAXC+0.2"}
    res.update(b_value_aki_utsu(mags, mc, dm))
    warning = join_warnings(grid_warning(mags, dm), magtype_warning(magtypes))
    if warning:
        res["warning"] = warning
    centers, inc, cum = frequency_magnitude_distribution(mags, dm)
    res["fmd"] = [{"mag": float(c), "incremental": int(i), "cumulative": int(cu)}
                  for c, i, cu in zip(centers, inc, cum)]
    return res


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
    ap.add_argument("--catalog", help="CSV (mag column) or JSON (connector search result)")
    ap.add_argument("--mags", help="comma-separated magnitudes (quick check)")
    ap.add_argument("--dm", type=float, default=0.1, help="magnitude bin width (default 0.1)")
    ap.add_argument("--mc", type=float, default=None, help="force Mc (default: MAXC+0.2)")
    ap.add_argument("--no-fmd", action="store_true", help="omit the FMD table from output")
    args = ap.parse_args(fix_negative_option(sys.argv[1:] if argv is None else argv))

    mags, magtypes = _load_mags(args)
    res = analyze(mags, dm=args.dm, mc=args.mc, magtypes=magtypes)
    if args.no_fmd:
        res.pop("fmd", None)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
