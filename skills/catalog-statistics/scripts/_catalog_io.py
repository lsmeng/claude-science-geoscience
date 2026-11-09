"""
_catalog_io.py — shared catalog loading and input checks for catalog-statistics.

Used by catalog_stats.py, mc_methods.py and b_positive.py so that all three read the
same inputs the same way:

  - JSON: a connector search result {"events": [...]} or a bare list of events
  - CSV : one row per event; needs a magnitude column, and a time column when the
          caller asks for one (b_positive.py does; the other two never read the time)
  - --mags "..." on the command line, including a negative first value

Not a user-facing script.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

MAG_COLS = ("mag", "magnitude", "Magnitude", "Mag", "ml", "Mw")
TIME_COLS = ("time", "Time", "origintime", "origin_time", "datetime", "time_utc")
TYPE_COLS = ("magtype", "magType", "mag_type", "magnitude_type")
ID_COLS = ("id", "eventid", "event_id", "ID")


def fix_negative_option(argv, option="--mags"):
    """argparse treats `--mags -1.0,0.5` as a missing value because '-1.0,0.5' is not a
    plain number. Rewrite it to `--mags=-1.0,0.5`, which argparse accepts."""
    argv = list(argv)
    out, i = [], 0
    while i < len(argv):
        if argv[i] == option and i + 1 < len(argv) and argv[i + 1].startswith("-"):
            out.append(f"{option}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def parse_mags(text):
    return [float(x) for x in text.split(",") if x.strip()]


_EMPTY_TIMES = {"", "nat", "nan", "none", "null"}


def _parse_time(value):
    """ISO-8601 text -> UTC Timestamp. Times without a zone are taken as UTC."""
    t = pd.to_datetime(value, utc=True, format="ISO8601")
    return t


def _as_number(value):
    """A finite float when `value` is a number or numeric text ('2019.5123'), else None."""
    if isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _read_times(rows, path):
    """Turn the raw `time` of every row into a sortable value, in place.

    All numeric (decimal years, epoch seconds or milliseconds, also as text): the numbers
    are kept as they are and only used for ordering. All text: ISO-8601, parsed to UTC.
    A mix is an error. Returns "numeric" or "iso".
    """
    nums = [_as_number(r["time"]) for r in rows]
    n_num = sum(x is not None for x in nums)
    if n_num == len(rows):
        for r, x in zip(rows, nums):
            r["time"] = x
        return "numeric"
    if n_num:
        raise SystemExit(
            f"{path}: the time values mix numbers (e.g. {next(r['time'] for r, x in zip(rows, nums) if x is not None)!r}) "
            f"and text (e.g. {next(r['time'] for r, x in zip(rows, nums) if x is None)!r}); "
            f"use one kind: all numeric (decimal year, epoch) or all ISO-8601 UTC.")
    for r in rows:
        try:
            t = _parse_time(r["time"])
            r["time"] = None if pd.isna(t) else t
        except (ValueError, TypeError) as e:
            raise SystemExit(f"{path}: cannot read time {r['time']!r} as ISO-8601 or as a "
                             f"number ({e}). A time of day alone (03:19:53) cannot be "
                             f"ordered; give a full date and time.")
    return "iso"


def load_events(path, need_time=False):
    """Read a catalog file into a list of {"mag", "time", "magtype", "id"} dicts.

    Times are only read when need_time is True (b_positive.py); otherwise "time" keeps
    the raw value and is never parsed, so a file whose time column is not a date (epoch
    milliseconds, time of day) still loads. Events without a magnitude are dropped. With
    need_time=True every kept event must have a time: a file without any time
    column/field raises SystemExit with a clear message; events missing a time are
    dropped and counted; times must be all numeric (kept as numbers, used for ordering
    only) or all ISO-8601 (UTC Timestamps).

    Returns (events, notes) where notes is a list of plain-text remarks.
    """
    notes = []
    if str(path).lower().endswith(".json"):
        with open(path) as fh:
            obj = json.load(fh)
        if isinstance(obj, list):
            raw = obj
        elif isinstance(obj, dict):
            raw = obj.get("events", [])
        else:
            raise SystemExit(f"{path}: JSON must be a list of events or an object "
                             f"with an 'events' list")
        rows = [{"mag": e.get("mag"), "time": e.get("time"),
                 "magtype": e.get("magtype", e.get("magType")), "id": e.get("id")}
                for e in raw if isinstance(e, dict)]
        has_time_field = any(r["time"] is not None for r in rows)
        where = "'time' field"
    else:
        df = pd.read_csv(path)
        mag_col = next((c for c in MAG_COLS if c in df.columns), None)
        if mag_col is None:
            raise SystemExit(f"no magnitude column in {path} (have {list(df.columns)})")
        time_col = next((c for c in TIME_COLS if c in df.columns), None)
        type_col = next((c for c in TYPE_COLS if c in df.columns), None)
        id_col = next((c for c in ID_COLS if c in df.columns), None)
        rows = []
        for i in range(len(df)):
            tv = df[time_col].iloc[i] if time_col else None
            tp = df[type_col].iloc[i] if type_col else None
            iv = df[id_col].iloc[i] if id_col else None
            rows.append({"mag": df[mag_col].iloc[i],
                         "time": None if (tv is None or pd.isna(tv)) else tv,
                         "magtype": None if (tp is None or pd.isna(tp)) else tp,
                         "id": None if (iv is None or pd.isna(iv)) else iv})
        has_time_field = time_col is not None
        where = f"time column (one of {list(TIME_COLS)})"

    rows = [r for r in rows if r["mag"] is not None and not pd.isna(r["mag"])]
    for r in rows:
        r["mag"] = float(r["mag"])
    if need_time:
        if not has_time_field:
            raise SystemExit(
                f"{path}: no {where} found. b-positive differences successive events in "
                f"TIME order, so every event needs a time (ISO-8601 UTC, or a number "
                f"such as a decimal year).")
        for r in rows:
            if isinstance(r["time"], str) and r["time"].strip().lower() in _EMPTY_TIMES:
                r["time"] = None
        kept = [r for r in rows if r["time"] is not None]
        if len(kept) < len(rows):
            notes.append(f"{len(rows) - len(kept)} event(s) without a time were dropped")
        rows = kept
        if rows:
            _read_times(rows, path)
            ok = [r for r in rows if r["time"] is not None]
            if len(ok) < len(rows):
                notes.append(f"{len(rows) - len(ok)} event(s) whose time parsed as empty "
                             f"(NaT) were dropped")
            rows = ok
    return rows, notes


def sort_by_time(events):
    """Order events by time; returns (ordered_events, notes).

    Events with equal times are ordered by event id when they have one (the order then
    does not depend on how the file was sorted: a connector result is newest first, a
    USGS CSV is whatever `orderby` said), and keep file order otherwise. Notes say so,
    and warn when all times are equal, in which case the file order is used throughout.
    """
    notes = []
    if len(events) < 2:
        return list(events), notes
    ordered = sorted(events, key=lambda e: (e["time"], "" if e.get("id") is None
                                            else str(e["id"])))
    times = [e["time"] for e in ordered]
    if times[0] == times[-1]:
        return list(events), [f"all {len(events)} events have the same time, so no time "
                              f"order exists: the file order was used, and b-positive "
                              f"depends on it"]
    tied = sum(1 for a, b in zip(times, times[1:]) if a == b)
    if tied:
        ids = all(e.get("id") is not None for e in ordered)
        notes.append(f"{tied} event(s) share their time with the previous event; "
                     + ("they were ordered by event id" if ids else
                        "no event ids, so they keep their file order"))
    return ordered, notes


def off_grid_fraction(mags, dm, tol=1e-6):
    """Fraction of finite magnitudes that are not multiples of dm."""
    m = np.asarray(mags, float)
    m = m[np.isfinite(m)]
    if m.size == 0:
        return 0.0
    return float((np.abs(m - np.round(m / dm) * dm) > tol).mean())


def coarser_grid_step(mags, dm, tol=1e-6, min_n=20, max_k=10, min_fraction=0.95):
    """The largest step k*dm (k = 2..max_k) that at least 95% of the magnitudes are
    multiples of (the data's own grid: 0.1-grid data with dm=0.01 gives 0.1, not 0.02), i.e. the data are rounded more coarsely than dm; None when they are not
    (or there are fewer than min_n values, or fewer than three distinct values)."""
    m = np.asarray(mags, float)
    m = m[np.isfinite(m)]
    if m.size < min_n or np.unique(np.round(m, 6)).size < 3:
        return None
    for k in range(max_k, 1, -1):
        step = k * dm
        if float((np.abs(m - np.round(m / step) * step) <= tol).mean()) >= min_fraction:
            return round(step, 6)
    return None


def grid_warning(mags, dm, tol=1e-6, max_off_fraction=0.05):
    """Warning text when the magnitudes do not fit the dm grid, else None.

    Two cases: more than 5% of the values are not multiples of dm (finer data than dm),
    or the values all sit on a grid coarser than dm (dm finer than the data). Both bias
    the binning correction (Mc - dm/2) and so b."""
    m = np.asarray(mags, float)
    m = m[np.isfinite(m)]
    if m.size == 0:
        return None
    frac = off_grid_fraction(m, dm, tol)
    if frac > max_off_fraction:
        return (f"{100 * frac:.0f}% of magnitudes are not multiples of dm={dm}: the "
                f"binning correction (Mc - dm/2) assumes magnitudes rounded to dm, so b "
                f"is biased. Round the magnitudes to dm, or set --dm to the catalog's "
                f"real resolution (e.g. 0.01 for ComCat).")
    step = coarser_grid_step(m, dm, tol)
    if step is not None:
        return (f"the magnitudes lie on a grid of {step:g}, coarser than dm={dm}: the "
                f"binning correction (Mc - dm/2) assumes bins of width dm, so b is "
                f"biased. Set --dm {step:g}, the catalog's real resolution.")
    return None


def magtype_warning(magtypes):
    """Warning text when more than one magnitude type is present, else None."""
    if magtypes is None:
        return None
    kinds = sorted({str(t).strip().lower() for t in magtypes
                    if t is not None and not (isinstance(t, float) and np.isnan(t))
                    and str(t).strip()})
    if len(kinds) > 1:
        return (f"catalog mixes magnitude types ({', '.join(kinds)}): one frequency-"
                f"magnitude distribution should use a single type")
    return None


def join_warnings(*items):
    items = [i for i in items if i]
    return " | ".join(items) if items else None
