#!/usr/bin/env python3
"""Simulations behind the numbers in skills/catalog-statistics/scripts/README.md.

Not a test (slow, prints numbers). Seeded, so the output is reproducible:

    python tests/sim_catalog_statistics.py            # all
    python tests/sim_catalog_statistics.py lilliefors # one of: recovery, decay, alternate, calibrate, lilliefors, power, seeds
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("CSG_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / "skills" / "catalog-statistics" / "scripts"))
import b_positive as bp  # noqa: E402
import catalog_stats as cs  # noqa: E402
import mc_methods as mm  # noqa: E402

DM = 0.1


def gr(mc, n, b, rng, dm=DM):
    """Binned GR: bin centres mc, mc+dm, ...; continuous threshold mc - dm/2."""
    e = rng.exponential(1 / (b * math.log(10)), n)
    return np.round(mc + np.floor(e / dm) * dm, 4)


def recovery():
    print("recovery: N=20000 binned GR, Mc=1.0, seed 1")
    for b in (1.0, 0.8):
        m = gr(1.0, 20000, b, np.random.default_rng(1))
        o, p = cs.analyze(m, DM, mc=1.0), bp.b_positive(m, DM)
        print(f"  true b={b}: Aki-Utsu {o['b']}±{o['b_uncertainty']} (N={o['n']}), "
              f"b-positive {p['b']}±{p['b_uncertainty']}")
    m = gr(1.0, 3000, 1.0, np.random.default_rng(7))
    e = mm.estimate_mc_all(m, DM)
    print(f"  Mc estimators, N=3000 true Mc 1.0: {e['raw_estimates']} spread {e['spread_bins']} bins")


def decay():
    print("decay: detection threshold Mc_i = 1.0 + 1.0*exp(-i/3000) rounded to the grid, "
          "N=20000, true b=1; ordinary b uses Mc=1.0 and all events")
    out = []
    for seed in range(5):
        rng = np.random.default_rng(100 + seed)
        mc = np.round(1.0 + np.exp(-np.arange(20000) / 3000), 1)
        m = mc + (gr(1.0, 20000, 1.0, rng) - 1.0)
        o, p = cs.analyze(m, DM, mc=1.0), bp.b_positive(m, DM)
        out.append((o["b"], p["b"]))
        print(f"  seed {seed}: ordinary {o['b']}, b-positive {p['b']}±{p['b_uncertainty']}")
    print(f"  mean ordinary {np.mean([x[0] for x in out]):.3f}, "
          f"mean b-positive {np.mean([x[1] for x in out]):.3f}")


def alternate():
    print("alternate: each event is drawn above its own threshold; true b=1, N=20000")
    n = 20000
    for seed in range(3):
        rng = np.random.default_rng(200 + seed)
        base = gr(1.0, n, 1.0, rng) - 1.0
        i = np.arange(n)
        cases = {"constant Mc 1.0": np.full(n, 1.0),
                 "alternating 1.0/1.2": np.where(i % 2 == 0, 1.0, 1.2),
                 "alternating 1.0/1.5": np.where(i % 2 == 0, 1.0, 1.5),
                 "blocks of 500: 1.0/1.5": np.where((i // 500) % 2 == 0, 1.0, 1.5)}
        for name, mc in cases.items():
            r = bp.b_positive(mc + base, DM)
            print(f"  seed {seed} {name:24s} b+ {r['b']} ± {r['b_uncertainty']}")


TRIALS = int(os.environ.get("SIM_TRIALS", 600))       # per cell
BS = (0.7, 1.0, 1.5)
NS = (1000, 5000, 20000, 50000)


def _pool():
    import multiprocessing as mp
    return mp.Pool(min(8, os.cpu_count() or 1))


def binned_k(n, b, dm, rng):
    """Bin indices of binned GR data: value = k*dm above the lowest bin centre."""
    return np.floor(rng.exponential(1 / (b * math.log(10)), n) / dm)


def _calibrate_cell(a):
    b, n, dm, trials, seed = a
    rng = np.random.default_rng(seed)
    d = [mm.spread_median_D(binned_k(n, b, dm, rng), dm, seed=0)[0] * math.sqrt(n)
         for _ in range(trials)]
    return b, n, dm, float(np.quantile(d, 0.95)), float(np.quantile(d, 0.99))


def calibrate(trials=1000):
    """Quantiles of sqrt(n) * median-D for binned GR data: the SPREAD_C05/C01 constants.
    Uses seeds different from the ones in `lilliefors`, so the table is a check, not a fit."""
    print(f"calibrate: 95% and 99% quantiles of sqrt(n)*D, binned GR, dm=0.1, {trials} trials "
          f"per cell (module constants now: {mm.SPREAD_C05} and {mm.SPREAD_C01})")
    jobs = [(b, n, 0.1, trials, 1000 * i + j + 111)
            for i, b in enumerate(BS) for j, n in enumerate(NS)]
    with _pool() as p:
        res = p.map(_calibrate_cell, jobs)
    for b, n, dm, q95, q99 in res:
        print(f"  b={b} N={n}: q95 {q95:.3f}  q99 {q99:.3f}")
    print(f"  mean of cells: q95 {np.mean([r[3] for r in res]):.3f}  q99 "
          f"{np.mean([r[4] for r in res]):.3f}")


def _reject_cell(a):
    kind, b, n, dm, trials, seed = a
    rng = np.random.default_rng(seed)
    rej = 0
    for _ in range(trials):
        e = rng.exponential(1 / (b * math.log(10)), n)
        if kind == "continuous":
            rej += mm.lilliefors_exponential(e)["reject_05"]
        elif kind == "binned_plain":
            rej += mm.lilliefors_exponential(np.floor(e / dm) * dm)["reject_05"]
        else:
            rej += mm.lilliefors_exponential(np.floor(e / dm) * dm, dm=dm)["reject_05"]
    return rej / trials


def lilliefors(trials=TRIALS):
    print(f"lilliefors: false-rejection rate at the 5% level on GR data, {trials} trials "
          f"per cell (standard error about {100 * math.sqrt(.05 * .95 / trials):.1f} points)")
    print("  binned to 0.1, dm=0.1 (rows b, columns N):")
    jobs = [("dm", b, n, 0.1, trials, 20261103 + 100 * i + j)
            for i, b in enumerate(BS) for j, n in enumerate(NS)]
    with _pool() as p:
        res = p.map(_reject_cell, jobs)
    print("        " + "".join(f"N={n:<9d}" for n in NS))
    for i, b in enumerate(BS):
        print(f"  b={b}  " + "".join(f"{res[i * len(NS) + j]:<11.3f}" for j in range(len(NS))))
    print("  other cells, b=1:")
    jobs = [("continuous", 1.0, 5000, 0.1, trials, 1), ("continuous", 1.0, 20000, 0.1, trials, 2),
            ("binned_plain", 1.0, 5000, 0.1, trials, 3), ("binned_plain", 1.0, 20000, 0.1, trials, 4),
            ("dm", 1.0, 5000, 0.05, trials, 5), ("dm", 1.0, 20000, 0.05, trials, 6),
            ("dm", 1.0, 5000, 0.01, trials, 7), ("dm", 1.0, 20000, 0.01, trials, 8)]
    with _pool() as p:
        res = p.map(_reject_cell, jobs)
    for j, r in zip(jobs, res):
        print(f"  {j[0]:13s} dm={j[3]} N={j[2]}: {r:.3f}")


def seeds():
    """How much D moves with the seed on ONE dataset: single spread against the median of 21."""
    dm, n = 0.1, 20000
    k = binned_k(n, 1.0, dm, np.random.default_rng(5))
    print(f"seeds: one binned GR dataset (b=1, N={n}, dm=0.1), 100 seeds; sqrt(n)*D, 5% critical "
          f"value {mm.SPREAD_C05}")
    for label, sp in (("single spread", 1), (f"median of {mm.N_SPREADS}", mm.N_SPREADS)):
        v = np.array([mm.spread_median_D(k, dm, seed=s, spreads=sp)[0] * math.sqrt(n)
                      for s in range(100)])
        print(f"  {label:16s}: mean {v.mean():.3f}  sd {v.std():.3f}  range {v.min():.3f} to "
              f"{v.max():.3f}")


def _power_cell(a):
    kind, n, trials, seed = a
    rng = np.random.default_rng(seed)
    dm, rej = 0.1, 0
    for _ in range(trials):
        if kind == "mixture":                     # half b=0.7, half b=1.5
            bb = np.where(rng.random(n) < 0.5, 0.7, 1.5)
            e = rng.exponential(1 / (bb * math.log(10)))
            k = np.floor(e / dm)
        elif kind == "rolloff":                   # detection ramps up over the lowest bins
            e = rng.exponential(1 / math.log(10), 4 * n)
            k = np.floor(e / dm)
            keep = rng.random(k.size) < 1 - np.exp(-(k + 1) / 3.0)
            k = k[keep][:n]
        else:                                     # null control: pure GR b=1
            k = binned_k(n, 1.0, dm, rng)
        rej += mm.lilliefors_exponential(k * dm, dm=dm)["reject_05"]
    return rej / trials


def power(trials=TRIALS):
    print(f"power: rejection rate at the 5% level on non-GR data, dm=0.1, {trials} trials")
    jobs = [(kind, n, trials, 77 + i) for i, kind in enumerate(("mixture", "rolloff"))
            for n in (1000, 5000, 20000)]
    with _pool() as p:
        res = p.map(_power_cell, jobs)
    for j, r in zip(jobs, res):
        what = {"mixture": "half b=0.7 and half b=1.5", "rolloff": "low end rolled off "
                "(detection 1-exp(-(k+1)/3) in bin k)"}[j[0]]
        print(f"  {what}, N={j[1]}: {r:.3f}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["recovery", "decay", "alternate", "calibrate", "lilliefors", "power", "seeds"]
    for name in which:
        globals()[name]()
