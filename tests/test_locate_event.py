"""Regression test for skills/locate-event (offline, numpy and pytest only).

    python -m pytest tests/test_locate_event.py

When outlier picks are removed, `locate()` calls `refine()` with the 5-value solution
returned by an earlier `refine()`. Before the fix `refine()` unpacked four values and
raised "ValueError: too many values to unpack". The test uses a constant-velocity
travel-time function so it needs no ObsPy and no network.
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CSG_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / "skills" / "locate-event" / "scripts"))

import locate_event as le  # noqa: E402

VP, VS = 6.0, 3.5  # km/s


def tt(phase, dist_km, depth_km):
    v = VP if phase == "P" else VS
    return np.sqrt(np.asarray(dist_km, float) ** 2 + np.asarray(depth_km, float) ** 2) / v


def make_picks(true=(35.64, -117.59, 10.0), bad=()):
    lat0, lon0, z0 = true
    rng = np.random.default_rng(1)
    stations = [(lat0 + dy, lon0 + dx) for dy, dx in
                [(0.25, 0.0), (-0.25, 0.05), (0.0, 0.3), (0.05, -0.3), (0.2, 0.2), (-0.2, -0.2),
                 (0.35, -0.1), (-0.35, 0.15), (0.1, 0.45), (-0.1, -0.45)]]
    picks = []
    for k, (slat, slon) in enumerate(stations):
        d = float(le._dist_km(np.array([lat0]), np.array([lon0]), np.array([slat]), np.array([slon]))[0][0])
        for ph in ("P", "S"):
            t = float(tt(ph, d, z0)) + rng.normal(0, 0.05)
            if (k, ph) in bad:
                t += 6.0  # a wild pick
            picks.append(dict(station=f"S{k}", phase=ph, t=t, lat=slat, lon=slon))
    return picks


def test_locate_with_outlier_picks_does_not_crash():
    picks = make_picks(bad={(2, "S"), (7, "P")})
    sol = le.locate(picks, tt, center=(35.6, -117.6), n_boot=5)
    assert sol["n_picks"] < sol["n_picks_total"]  # the outliers were dropped
    km = np.hypot((sol["lat"] - 35.64) * le.KM_PER_DEG,
                  (sol["lon"] + 117.59) * le.KM_PER_DEG * np.cos(np.radians(35.64)))
    assert km < 3.0


def test_refine_accepts_five_value_solution():
    picks = make_picks()
    (rms, sol), *_ = le.grid_locate(picks, tt, (35.6, -117.6), half_deg=0.3, n=31)
    first = le.refine(picks, tt, sol)
    assert len(first) == 5
    again = le.refine(picks, tt, first)  # crashed before the fix
    assert len(again) == 5
