#!/usr/bin/env python3
"""
b_positive.py — the b-positive b-value estimator (Van der Elst, 2021).

An ADDITION to catalog-statistics. b-positive is robust to time-varying magnitude
of completeness (e.g. short-term aftershock incompleteness, STAI, right after a
mainshock) — the situation where the ordinary Aki-Utsu b-value is biased low.

Idea (Van der Elst, JGR 2021, doi:10.1029/2020JB021027): take the catalog in TIME
order and form the differences between successive magnitudes,

    δ_i = m_{i+1} − m_i .

The POSITIVE differences (δ_i above a small threshold δMc) are distributed
exponentially with the SAME slope b as the underlying Gutenberg-Richter
distribution, and — crucially — this holds even when the completeness magnitude
drifts in time, because a difference only requires that BOTH events were detected,
not that any absolute threshold was met. The b-value then follows from the
Aki-Utsu MLE applied to the positive differences:

    b+ = log10(e) / ( mean(δ | δ ≥ δMc) − (δMc − Δm/2) )

with Δm the magnitude bin width (binning correction), δMc the difference threshold
(default one bin, Δm). Shi-Bolt gives the uncertainty.

House rules: MLE (not least-squares); reports σ and N; UTC only for any time input.

Limits: the argument above needs the detection threshold to be the same for two
neighbouring events or to change slowly. If it changes between ADJACENT events (for
example alternating between two values) the differences are shifted and b-positive is
biased low while its reported sigma stays small. See scripts/README.md for the
simulation.

Selection: positive differences with δ >= δMc - Δm/2 are kept (half-bin allowance for
magnitudes binned to Δm, as for the ordinary b-value). Magnitudes that are not on the
Δm grid (e.g. ComCat at 0.01 with the default Δm 0.1) bias the result; the output then
carries a `warning`.

Usage:
    # magnitudes IN TIME ORDER (oldest first); a negative first value is fine
    python b_positive.py --mags "1.2,0.8,1.5,..." --dm 0.1
    # from a connector result (JSON list/object) or a CSV; needs a time column/field,
    # events are sorted by time before differencing (ISO-8601 UTC text is parsed;
    # numbers such as decimal years are ordered as numbers; equal times by event id)
    python b_positive.py --catalog cat.json --dm 0.1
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
                         magtype_warning, parse_mags, sort_by_time)

LOG10E = math.log10(math.e)


def b_positive(mags_time_ordered, dm=0.1, dmc=None, magtypes=None):
    """b-positive estimator (Van der Elst 2021).

    Parameters
    ----------
    mags_time_ordered : sequence of magnitudes in TIME order (not sorted by size!).
    dm   : magnitude bin width Δm (default 0.1).
    dmc  : threshold on positive differences δMc (default = dm, i.e. keep δ >= dm).
    magtypes : optional magnitude types, only used to warn about a mixed catalog.

    Returns dict {b, b_uncertainty, n_pos, n_total, dmc, dm, mean_diff, method}.
    """
    if dmc is None:
        dmc = dm
    m = np.asarray(mags_time_ordered, float)
    m = m[np.isfinite(m)]
    if m.size < 3:
        return {"error": "need >= 3 magnitudes in time order", "n_total": int(m.size)}
    diffs = np.diff(m)                                   # successive differences
    pos = diffs[diffs >= dmc - dm / 2 + 1e-9]            # positive differences >= δMc
    n = int(pos.size)
    if n < 2:
        return {"error": "too few positive differences", "n_pos": n,
                "n_total": int(m.size)}
    mean_d = float(pos.mean())
    denom = mean_d - (dmc - dm / 2)
    if denom <= 0:
        return {"error": "non-positive denominator; check dm/dmc", "n_pos": n,
                "mean_diff": mean_d}
    b = LOG10E / denom
    var = float(np.sum((pos - mean_d) ** 2) / (n * (n - 1)))
    sigma_b = 2.30 * b * b * math.sqrt(var)              # Shi & Bolt (1982)
    out = {
        "b": round(b, 4),
        "b_uncertainty": round(sigma_b, 4),
        "n_pos": n,
        "n_total": int(m.size),
        "dmc": dmc,
        "dm": dm,
        "mean_diff": round(mean_d, 4),
        "method": "b-positive (Van der Elst 2021), Aki-Utsu MLE on positive diffs; "
                  "Shi-Bolt sigma",
        "note": "robust to slowly time-varying Mc, not to Mc changing between adjacent "
                "events; feed magnitudes in TIME order",
    }
    warning = join_warnings(grid_warning(m, dm), magtype_warning(magtypes))
    if warning:
        out["warning"] = warning
    return out


def _load_time_ordered_mags(args):
    """Return (mags_in_time_order, magtypes_or_None, notes)."""
    if args.mags:
        # taken exactly as given: the caller guarantees time order
        return parse_mags(args.mags), None, []
    if not args.catalog:
        raise SystemExit("provide --catalog or --mags")
    events, notes = load_events(args.catalog, need_time=True)
    ev, tie_notes = sort_by_time(events)   # by time; equal times by event id
    notes = notes + tie_notes
    types = [e["magtype"] for e in ev]
    return ([e["mag"] for e in ev], (types if any(t is not None for t in types) else None),
            notes)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", help="JSON connector result or CSV with a time column "
                    "(sorted by time here: ISO-8601 UTC, or numbers such as decimal years)")
    ap.add_argument("--mags", help="comma-separated magnitudes, TIME ORDERED (oldest "
                    "first); used exactly as given, never sorted")
    ap.add_argument("--dm", type=float, default=0.1, help="magnitude bin width Δm")
    ap.add_argument("--dmc", type=float, default=None,
                    help="positive-difference threshold δMc (default = dm)")
    args = ap.parse_args(fix_negative_option(sys.argv[1:] if argv is None else argv))
    mags, magtypes, notes = _load_time_ordered_mags(args)
    res = b_positive(mags, dm=args.dm, dmc=args.dmc, magtypes=magtypes)
    if notes:
        res["warning"] = join_warnings(res.get("warning"), *notes)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
