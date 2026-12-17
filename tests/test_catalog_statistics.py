"""Tests for skills/catalog-statistics (offline, numpy/pandas/pytest only).

    python -m pytest tests/test_catalog_statistics.py

Each `test_item*` covers one numbered item of the review fixes and fails on the code
before the fixes (item 2 only on Python before argparse accepted such values, e.g. 3.9;
newer Pythons accept `--mags "-1.0,..."` even in the old code). Tests named
`test_unchanged_*` are regression guards that pin behaviour that must NOT change for
valid, correctly binned input, and `test_doc_*` checks a claim made in the README; both
also pass on the old code. `test_fix2_item<N>_*` cover the numbered items of the second
round of fixes (FIX_BRIEF_2). CSG_ROOT (env) points the tests at another checkout of the repository.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(os.environ.get("CSG_ROOT", Path(__file__).resolve().parent.parent))
SCRIPTS = ROOT / "skills" / "catalog-statistics" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import _catalog_io as cio  # noqa: E402
import b_positive as bp  # noqa: E402
import catalog_stats as cs  # noqa: E402
import mc_methods as mm  # noqa: E402


def gr(mc, n, b=1.0, seed=0, dm=0.1):
    """Binned Gutenberg-Richter sample: bin centres mc, mc+dm, ...; threshold mc - dm/2."""
    e = np.random.default_rng(seed).exponential(1 / (b * math.log(10)), n)
    return np.round(mc + np.floor(e / dm) * dm, 4)


def run(mod, argv, capsys):
    rc = mod.main(argv)
    assert rc == 0
    return json.loads(capsys.readouterr().out)


# ---------------------------------------------------------------- item 1
def test_item1_bpositive_sorts_by_parsed_time(tmp_path, capsys):
    # "...:20Z" is earlier than "...:20.25Z", but sorts after it as a string
    t = ["2019-07-06T03:00:10Z", "2019-07-06T03:00:20Z", "2019-07-06T03:00:20.25Z",
         "2019-07-06T03:00:30Z", "2019-07-06T03:00:40Z", "2019-07-06T03:00:50Z"]
    m = [1.0, 1.0, 2.5, 1.3, 2.0, 1.1]
    ev = [{"time": a, "mag": b} for a, b in zip(t, m)]
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"events": ev[::-1]}))      # shuffled on disk
    out = run(bp, ["--catalog", str(p), "--dm", "0.1"], capsys)
    expect = bp.b_positive(m, dm=0.1)
    wrong = bp.b_positive(m[:1] + [2.5, 1.0] + m[3:], dm=0.1)   # string-sort order
    assert expect["b"] != wrong["b"]
    assert out["b"] == expect["b"] and out["n_pos"] == expect["n_pos"]


def test_item1_bpositive_sort_is_stable_for_equal_times(tmp_path, capsys):
    t = "2019-07-06T03:00:10Z"
    ev = [{"time": t, "mag": x} for x in (1.0, 2.0, 1.2, 1.9)] + \
         [{"time": "2019-07-06T03:00:11Z", "mag": 1.5}]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(ev))
    out = run(bp, ["--catalog", str(p)], capsys)
    assert out["b"] == bp.b_positive([1.0, 2.0, 1.2, 1.9, 1.5])["b"]


# ---------------------------------------------------------------- item 2
def test_item2_negative_first_mag_all_three_scripts(capsys):
    mags = "-1.0,-0.9,-0.9,-0.8,-0.5,-0.9,-0.8,-0.7,-0.9,-0.6"
    assert run(bp, ["--mags", mags, "--dm", "0.1"], capsys)["n_total"] == 10
    assert run(cs, ["--mags", mags, "--no-fmd"], capsys)["n_total"] == 10
    assert run(mm, ["--mags", mags], capsys)["dm"] == 0.1
    # the '=' form keeps working
    assert run(bp, [f"--mags={mags}"], capsys)["n_total"] == 10


# ---------------------------------------------------------------- item 3
def test_item3_bpositive_reads_csv_sorted_by_time(tmp_path, capsys):
    m = [1.0, 1.0, 2.5, 1.3, 2.0, 1.1]
    t = ["2019-07-06T03:00:10Z", "2019-07-06T03:00:20Z", "2019-07-06T03:00:20.25Z",
         "2019-07-06T03:00:30Z", "2019-07-06T03:00:40Z", "2019-07-06T03:00:50Z"]
    rows = list(zip(t, m))[::-1]
    p = tmp_path / "c.csv"
    p.write_text("time,mag\n" + "\n".join(f"{a},{b}" for a, b in rows) + "\n")
    out = run(bp, ["--catalog", str(p)], capsys)
    assert out["b"] == bp.b_positive(m)["b"]


def test_item3_bpositive_csv_without_time_is_a_clear_error(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("mag\n1.0\n1.5\n1.2\n2.0\n")
    with pytest.raises(SystemExit) as e:
        bp.main(["--catalog", str(p)])
    assert "time" in str(e.value) and "Traceback" not in str(e.value)


def test_item3_bpositive_json_without_time_is_a_clear_error(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"events": [{"mag": 1.0}, {"mag": 1.5}, {"mag": 1.2}]}))
    with pytest.raises(SystemExit) as e:
        bp.main(["--catalog", str(p)])
    assert "time" in str(e.value)


def test_item3_mags_help_says_time_ordered(capsys):
    with pytest.raises(SystemExit):
        bp.main(["--help"])
    assert "TIME ORDERED" in capsys.readouterr().out.replace("\n", " ")


# ---------------------------------------------------------------- item 4
def test_item4_bare_json_list(tmp_path, capsys):
    m = gr(1.0, 300, seed=3)
    ev = [{"mag": float(x), "time": f"2020-01-01T00:{i // 60:02d}:{i % 60:02d}Z"}
          for i, x in enumerate(m)]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(ev))                       # bare list, no {"events": ...}
    out = run(cs, ["--catalog", str(p), "--no-fmd"], capsys)
    assert out["n_total"] == 300
    assert run(mm, ["--catalog", str(p)], capsys)["dm"] == 0.1
    assert run(bp, ["--catalog", str(p)], capsys)["n_total"] == 300


# ---------------------------------------------------------------- item 5
def test_item5_forced_mc_equal_to_automatic_is_user_supplied():
    m = gr(1.0, 2000, seed=5)
    auto = cs.analyze(m, dm=0.1)
    assert auto["mc_method"] == "MAXC+0.2"
    forced = cs.analyze(m, dm=0.1, mc=auto["mc"])
    assert forced["mc"] == auto["mc"] and forced["mc_method"] == "user-supplied"
    assert forced["b"] == auto["b"]


# ---------------------------------------------------------------- item 6
def _patched(monkeypatch, maxc_raw, mbs, gft, gft_fallback=False):
    monkeypatch.setattr(mm, "mc_maxc", lambda m, dm=0.1, correction=0.2: {
        "mc": round(maxc_raw + 0.2, 4), "mc_raw": maxc_raw, "method": "MAXC+0.2"})
    monkeypatch.setattr(mm, "mc_mbs", lambda m, dm=0.1, avg_window=0.5: {
        "mc": mbs, "method": "MBS", "sweep": []})
    monkeypatch.setattr(mm, "mc_gft", lambda m, dm=0.1, levels=(95.0, 90.0): {
        "mc": gft, "method": "GFT", "fallback": gft_fallback})


def test_item6_gft_fallback_is_not_independent_agreement(monkeypatch):
    _patched(monkeypatch, 1.1, None, 1.2, gft_fallback=True)   # MBS no result, GFT fell back
    r = mm.estimate_mc_all(gr(1.0, 100), dm=0.1)
    assert r["agree_within_bin"] is False
    assert r["n_independent_estimates"] == 1
    assert r["gft_fell_back"] is True
    assert "fell back" in r["warning"]


def test_item6_agreement_needs_two_independent_estimates(monkeypatch):
    _patched(monkeypatch, 1.1, None, None)                     # only MAXC has a result
    r = mm.estimate_mc_all(gr(1.0, 100), dm=0.1)
    assert r["n_independent_estimates"] == 1 and r["agree_within_bin"] is False
    assert r["spread_bins"] is None


def test_item6_two_independent_estimates_with_fallback_flagged(monkeypatch):
    _patched(monkeypatch, 1.1, 1.2, 1.3, gft_fallback=True)
    r = mm.estimate_mc_all(gr(1.0, 100), dm=0.1)
    assert r["n_independent_estimates"] == 2 and r["gft_fell_back"] is True
    assert r["agree_within_bin"] is True and r["spread_bins"] == 1.0


def test_item6_large_spread_warns(monkeypatch):
    _patched(monkeypatch, 1.0, 2.0, 1.1)                       # 10 bins apart
    r = mm.estimate_mc_all(gr(1.0, 100), dm=0.1)
    assert r["spread_bins"] == 10.0 and r["agree_within_bin"] is False
    assert "differ by" in r["warning"]


def test_item6_real_gr_catalog_three_independent_estimates():
    r = mm.estimate_mc_all(gr(1.0, 5000, seed=11), dm=0.1)
    assert r["n_independent_estimates"] == 3 and r["gft_fell_back"] is False
    assert r["agree_within_bin"] is True and "warning" not in r


# ---------------------------------------------------------------- item 7
def _binned_gr_values(n, b, dm, rng):
    """(M - Mc) of binned GR data: multiples of dm from the lowest bin centre."""
    return np.floor(rng.exponential(1 / (b * math.log(10)), n) / dm) * dm


def _false_rejection(n, b, trials, dm, seed):
    rng = np.random.default_rng(seed)
    return sum(mm.lilliefors_exponential(_binned_gr_values(n, b, dm, rng), dm=dm)["reject_05"]
               for _ in range(trials)) / trials


@pytest.mark.parametrize("b,n,trials,seed", [(1.0, 20000, 60, 1), (1.5, 20000, 40, 2),
                                             (0.7, 5000, 60, 3)])
def test_fix2_item1_binned_gr_false_rejection_stays_low(b, n, trials, seed):
    # Measured rates are 4-7% (README table, 1,500 trials per cell). With the old uniform
    # spread the rate was 59% at b=1 and 100% at b=1.5 for N=20,000. A rate above 25%
    # with this few trials is far outside the sampling noise of a 5% test.
    assert _false_rejection(n, b, trials, 0.1, seed) <= 0.25


def test_fix2_item1_still_rejects_non_gr_data():
    rng = np.random.default_rng(10)
    dm, n = 0.1, 5000
    bb = np.where(rng.random(n) < 0.5, 0.7, 1.5)             # mixture of two b values
    mix = np.floor(rng.exponential(1 / (bb * math.log(10))) / dm) * dm
    assert mm.lilliefors_exponential(mix, dm=dm)["reject_05"] is True
    k = np.floor(rng.exponential(1 / math.log(10), 4 * n) / dm)    # rolled-off low end
    k = k[rng.random(k.size) < 1 - np.exp(-(k + 1) / 3.0)][:n]
    assert mm.lilliefors_exponential(k * dm, dm=dm)["reject_05"] is True


def test_fix2_item1_spread_is_truncated_exponential_in_the_right_bin():
    dm = 0.1
    k = np.floor(np.random.default_rng(4).exponential(0.43, 20000) / dm)
    lam = math.log1p(dm / (dm * k.mean())) / dm
    y = mm._spread_in_bins(k, dm, lam, np.random.default_rng(0))
    t = y - k * dm
    # every value stays inside its own bin [k dm, (k+1) dm) ...
    assert t.min() >= 0 and t.max() < dm
    # ... and within a bin it is NOT flat: the truncated exponential puts more weight on
    # the lower half (a uniform spread, the old behaviour, would give 0.5)
    frac_low = float((t < dm / 2).mean())
    expected = (1 - math.exp(-lam * dm / 2)) / (1 - math.exp(-lam * dm))
    assert abs(frac_low - expected) < 0.01 and frac_low > 0.52
    # the code uses the rate ln(1 + dm/mean)/dm: pin it through the returned lambda
    r = mm.lilliefors_exponential(k * dm, dm=dm)
    assert r["lambda"] == round(lam, 4)


def test_fix2_item1_verdict_does_not_depend_on_one_random_spread():
    dm = 0.1
    v = _binned_gr_values(20000, 1.0, dm, np.random.default_rng(5))
    d = [mm.lilliefors_exponential(v, dm=dm, seed=s)["D"] for s in range(12)]
    assert (max(d) - min(d)) / float(np.median(d)) < 0.2      # one spread alone: about 0.45
    one = [mm.spread_median_D(np.round(v / dm), dm, seed=s, spreads=1)[0] for s in range(12)]
    assert (max(one) - min(one)) / float(np.median(one)) > 2 * (max(d) - min(d)) / float(np.median(d))


def test_fix2_item1_off_grid_dm_gives_a_note_not_a_verdict():
    m = np.round(np.random.default_rng(1).exponential(0.43, 5000) + 1.0, 1)  # steps of 0.1
    ok = mm.gr_exponential_test(m, 1.2, dm=0.1)
    assert ok["D"] is not None
    for mc in (1.25, 1.05):                       # Mc between grid points
        r = mm.gr_exponential_test(m, mc, dm=0.1)
        assert r["D"] is None and "reject_05" not in r and "dm grid" in r["note"]
    m01 = np.round(np.random.default_rng(2).exponential(0.43, 5000) + 1.0, 2)  # 0.01 steps
    r = mm.gr_exponential_test(m01, 1.0, dm=0.1)
    assert r["D"] is None and "dm grid" in r["note"]
    assert mm.gr_exponential_test(m01, 1.0, dm=0.01)["D"] is not None


def test_fix2_item1_data_coarser_than_dm_gives_a_note():
    m = np.round(np.random.default_rng(1).exponential(0.43, 5000) + 1.0, 1)
    r = mm.gr_exponential_test(m, 1.0, dm=0.05)
    assert r["D"] is None and "coarser" in r["note"] and "0.1" in r["note"]


def test_fix2_item1_cli_lilliefors_with_off_grid_mc(tmp_path, capsys):
    m = np.round(np.random.default_rng(1).exponential(0.43, 3000) + 1.0, 1)
    out = run(mm, ["--mags", ",".join(map(str, m)), "--dm", "0.1", "--lilliefors-mc", "1.25"],
              capsys)
    assert out["lilliefors"]["D"] is None and "dm grid" in out["lilliefors"]["note"]
    out = run(mm, ["--mags", ",".join(map(str, m)), "--dm", "0.1", "--lilliefors-mc", "1.2"],
              capsys)
    assert out["lilliefors"]["D"] is not None


def test_unchanged_binned_without_dm_still_rejects_almost_always():
    # documents WHY dm exists: the plain test on binned values is unusable
    rng = np.random.default_rng(2)
    rej = sum(mm.lilliefors_exponential(
        np.floor(rng.exponential(1 / math.log(10), 1000) / 0.1) * 0.1)["reject_05"]
        for _ in range(20))
    assert rej >= 19


def test_item7_dm_is_reproducible():
    v = np.floor(np.random.default_rng(3).exponential(0.43, 500) / 0.1) * 0.1
    assert mm.lilliefors_exponential(v, dm=0.1) == mm.lilliefors_exponential(v, dm=0.1)


def test_item7_zero_mean_returns_note_not_crash():
    r = mm.lilliefors_exponential([0.0] * 20)
    assert r["D"] is None and "zero mean" in r["note"]
    r = mm.lilliefors_exponential([0.0] * 20, dm=0.1)       # everything in the lowest bin
    assert r["D"] is None and "zero mean" in r["note"]


def test_fix2_item6_lilliefors_keeps_values_down_to_minus_1e_9_and_drops_below():
    base = [0.0, 0.1, 0.2, 0.3, 0.5]
    assert mm.lilliefors_exponential(base + [-1e-10])["n"] == 6      # rounding noise: kept
    assert mm.lilliefors_exponential(base + [-1e-3])["n"] == 5       # a real negative: dropped
    assert mm.lilliefors_exponential(base + [-1e-10], dm=0.1)["n"] == 6


def test_unchanged_continuous_critical_value_near_five_percent():
    rng = np.random.default_rng(4)
    rej = sum(mm.lilliefors_exponential(rng.exponential(1.0, 1000))["reject_05"]
              for _ in range(400))
    assert 0.02 <= rej / 400 <= 0.09          # passes on old code too (valid continuous input)


def test_item7_gr_exponential_test_uses_dm_selection():
    m = gr(1.0, 3000, seed=9)
    r = mm.gr_exponential_test(m, 1.0, dm=0.1)
    assert r["n"] == 3000 and r["D"] is not None


# ---------------------------------------------------------------- item 8
def test_item8_off_grid_magnitudes_warn_numbers_unchanged():
    m = np.round(np.random.default_rng(1).exponential(0.43, 3000) + 1.0, 2)   # 0.01 steps
    r = cs.analyze(m, dm=0.1, mc=1.0)
    assert "not multiples of dm" in r["warning"]
    # same numbers as the half-bin rule gives directly
    sel = m[m >= 1.0 - 0.05 + 1e-9]
    assert r["n"] == sel.size
    assert r["b"] == round(cs.LOG10E / (sel.mean() - (1.0 - 0.05)), 4)
    assert "not multiples of dm" in mm.estimate_mc_all(m, dm=0.1)["warning"]
    assert "not multiples of dm" in bp.b_positive(m, dm=0.1)["warning"]


def test_unchanged_on_grid_has_no_warning():
    m = gr(1.0, 2000, seed=2)
    assert "warning" not in cs.analyze(m, dm=0.1)
    assert "warning" not in bp.b_positive(m, dm=0.1)


def test_item8_mixed_magnitude_types_warn(tmp_path, capsys):
    m = gr(1.0, 400, seed=4)
    types = ["ml" if i % 2 else "mw" for i in range(len(m))]
    p = tmp_path / "c.csv"
    p.write_text("time,mag,magType\n" + "\n".join(
        f"2020-01-01T00:{i // 60:02d}:{i % 60:02d}Z,{x},{t}"
        for i, (x, t) in enumerate(zip(m, types))) + "\n")
    out = run(cs, ["--catalog", str(p), "--no-fmd"], capsys)
    assert "mixes magnitude types" in out["warning"]
    single = tmp_path / "s.csv"
    single.write_text(p.read_text().replace(",mw", ",ml"))
    out2 = run(cs, ["--catalog", str(single), "--no-fmd"], capsys)
    assert "warning" not in out2 and out2["b"] == out["b"]       # warning only, same numbers
    assert "mixes magnitude types" in run(bp, ["--catalog", str(p)], capsys)["warning"]


def test_unchanged_numbers_on_binned_input():
    """Values produced by the code before the fixes for gr(1.0, 3000, b=1, seed=7)."""
    m = gr(1.0, 3000, 1.0, 7)
    a = cs.analyze(m, 0.1)
    assert (a["mc"], a["b"], a["b_uncertainty"], a["a"], a["n"]) == (1.2, 0.9963, 0.0232, 4.4748, 1902)
    b = bp.b_positive(m, 0.1)
    assert (b["b"], b["b_uncertainty"], b["n_pos"]) == (0.9736, 0.026, 1323)
    e = mm.estimate_mc_all(m, 0.1)
    assert e["raw_estimates"] == {"maxc_raw": 1.0, "mbs": 1.0, "gft": 1.0}


# ---------------------------------------------------------------- fix round 2, item 2
def test_fix2_item2_time_is_not_parsed_when_not_needed(tmp_path, capsys):
    m = gr(1.0, 600, seed=12)
    ref = cs.analyze(m, dm=0.1)["b"]
    epoch = tmp_path / "epoch.json"                         # epoch milliseconds
    epoch.write_text(json.dumps({"events": [{"mag": float(x), "time": 1562400000000 + 1000 * i}
                                            for i, x in enumerate(m)]}))
    tod = tmp_path / "tod.csv"                              # date + time of day
    tod.write_text("date,time,mag\n" + "\n".join(
        f"2019-07-06,03:{(i // 60) % 60:02d}:{i % 60:02d},{x}" for i, x in enumerate(m)) + "\n")
    for path in (epoch, tod):
        assert run(cs, ["--catalog", str(path), "--no-fmd"], capsys)["b"] == ref
        assert run(mm, ["--catalog", str(path)], capsys)["dm"] == 0.1


def test_fix2_item2_time_of_day_alone_is_a_clear_error_for_bpositive(tmp_path):
    p = tmp_path / "tod.csv"
    p.write_text("date,time,mag\n" + "\n".join(
        f"2019-07-06,03:00:{i:02d},{1.0 + 0.1 * (i % 5)}" for i in range(10)) + "\n")
    with pytest.raises(SystemExit) as e:
        bp.main(["--catalog", str(p)])
    assert "time of day" in str(e.value)


# ---------------------------------------------------------------- fix round 2, item 3
def _csv(tmp_path, name, times, mags):
    p = tmp_path / name
    p.write_text("time,mag\n" + "\n".join(f"{t},{m}" for t, m in zip(times, mags)) + "\n")
    return p


MAGS6 = [1.0, 1.0, 2.5, 1.3, 2.0, 1.1]


def test_fix2_item3_decimal_year_times_are_ordered_as_numbers(tmp_path, capsys):
    years = [2019.5123, 2019.5124, 2019.5125, 2019.5126, 2019.5127, 2019.5128]
    order = [3, 0, 5, 1, 4, 2]                              # shuffled on disk
    p = _csv(tmp_path, "y.csv", [years[i] for i in order], [MAGS6[i] for i in order])
    out = run(bp, ["--catalog", str(p)], capsys)
    assert out["b"] == bp.b_positive(MAGS6)["b"] != bp.b_positive([MAGS6[i] for i in order])["b"]
    assert "warning" not in out


def test_fix2_item3_numbers_stored_as_text_and_epoch_json(tmp_path, capsys):
    order = [3, 0, 5, 1, 4, 2]
    t = [1562400000000 + 1000 * i for i in range(6)]         # epoch ms in JSON, as text too
    for conv in (int, str):
        p = tmp_path / f"e{conv.__name__}.json"
        p.write_text(json.dumps([{"time": conv(t[i]), "mag": MAGS6[i]} for i in order]))
        assert run(bp, ["--catalog", str(p)], capsys)["b"] == bp.b_positive(MAGS6)["b"]
    # a string column in a CSV mixed with a missing value is still numeric
    p = _csv(tmp_path, "m.csv", ["2019.5126", "2019.5123", "", "2019.5125", "2019.5124", "2019.5127"],
             [1.3, 1.0, 9.9, 2.5, 1.0, 2.0])
    out = run(bp, ["--catalog", str(p)], capsys)
    assert out["n_total"] == 5 and "without a time" in out["warning"]


def test_fix2_item3_numeric_and_text_times_mixed_is_an_error(tmp_path):
    p = _csv(tmp_path, "mix.csv", ["2019.5123", "2019-07-06T03:00:00Z", "2019.5125", "2019.5126"],
             [1.0, 1.5, 1.2, 2.0])
    with pytest.raises(SystemExit) as e:
        bp.main(["--catalog", str(p)])
    assert "mix" in str(e.value) and "numbers" in str(e.value)


@pytest.mark.parametrize("t", ["2019.5", "2019-07-06T03:00:00Z"])
def test_fix2_item3_all_times_equal_warns(tmp_path, capsys, t):
    p = _csv(tmp_path, "same.csv", [t] * 6, MAGS6)
    out = run(bp, ["--catalog", str(p)], capsys)
    assert "same time" in out["warning"] and out["b"] == bp.b_positive(MAGS6)["b"]


def test_fix2_item3_parse_time_unit():
    ev = [{"mag": 1.0, "time": "2019.5126", "id": None}, {"mag": 1.5, "time": 2019.5123, "id": None}]
    cio._read_times(ev, "x")
    assert [e["time"] for e in ev] == [2019.5126, 2019.5123]       # kept as numbers, not converted
    ordered, _ = cio.sort_by_time(ev)
    assert [e["mag"] for e in ordered] == [1.5, 1.0]


# ---------------------------------------------------------------- fix round 2, item 4
def test_fix2_item4_dm_finer_than_data_warns_numbers_unchanged():
    m = gr(1.0, 3000, seed=14)                                  # steps of 0.1
    r = cs.analyze(m, dm=0.05, mc=1.0)
    assert "coarser than dm=0.05" in r["warning"] and "--dm 0.1" in r["warning"]
    sel = m[m >= 1.0 - 0.025 + 1e-9]
    assert r["n"] == sel.size and r["b"] == round(cs.LOG10E / (sel.mean() - (1.0 - 0.025)), 4)
    assert "coarser than dm=0.05" in mm.estimate_mc_all(m, dm=0.05)["warning"]
    assert "coarser than dm=0.05" in bp.b_positive(m, dm=0.05)["warning"]
    assert "warning" not in cs.analyze(m, dm=0.1)


def test_fix2_item4_no_false_alarms():
    m01 = np.round(np.random.default_rng(1).exponential(0.43, 3000) + 1.0, 2)
    assert "warning" not in cs.analyze(m01, dm=0.01, mc=1.0)           # right dm, 0.01 data
    assert cio.grid_warning([1.0, 1.5, 2.0], 0.1) is None              # three values: no claim
    assert cio.grid_warning([1.0] * 50, 0.1) is None                   # one value: no claim


def test_fix2_item4_cli_warns(tmp_path, capsys):
    p = tmp_path / "m.csv"
    m = gr(1.0, 400, seed=15)
    p.write_text("time,mag\n" + "\n".join(f"2020-01-01T00:{i // 60:02d}:{i % 60:02d}Z,{x}"
                                           for i, x in enumerate(m)) + "\n")
    for mod in (cs, mm, bp):
        assert "coarser" in run(mod, ["--catalog", str(p), "--dm", "0.05"], capsys)["warning"]


# ---------------------------------------------------------------- fix round 2, item 6
def test_fix2_item6_events_without_time_are_dropped_and_warned(tmp_path, capsys):
    ev = [{"time": f"2019-07-06T03:00:{i:02d}Z", "mag": m} for i, m in enumerate(MAGS6)]
    ev.insert(2, {"mag": 3.0})                                          # no time at all
    ev.insert(4, {"time": None, "mag": 3.1})
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"events": ev}))
    out = run(bp, ["--catalog", str(p)], capsys)
    assert out["n_total"] == 6 and "2 event(s) without a time were dropped" in out["warning"]
    assert out["b"] == bp.b_positive(MAGS6)["b"]


def test_fix2_item6_fix_negative_option_directly():
    f = cio.fix_negative_option
    assert f(["--mags", "-1.0,0.5", "--dm", "0.1"]) == ["--mags=-1.0,0.5", "--dm", "0.1"]
    assert f(["--mags", "1.0,-0.5"]) == ["--mags", "1.0,-0.5"]          # only a leading '-'
    assert f(["--mags=-1.0,0.5"]) == ["--mags=-1.0,0.5"]
    assert f(["--mags"]) == ["--mags"]                                  # missing value untouched
    assert f(["--dm", "-0.1", "--mags", "-2,-1"], "--mags") == ["--dm", "-0.1", "--mags=-2,-1"]


# ---------------------------------------------------------------- fix round 2, item 7
def _tie_file(tmp_path, name, order, with_id=True):
    t0, t1 = "2019-07-06T03:00:10Z", "2019-07-06T03:00:20Z"
    ev = [{"id": f"ci{i}", "time": t0, "mag": m} for i, m in
          ((1, 1.0), (2, 2.0), (3, 1.2), (4, 1.9))]
    ev += [{"id": "ci5", "time": t1, "mag": 1.5}, {"id": "ci6", "time": "2019-07-06T03:00:30Z",
                                                   "mag": 2.2}]
    if not with_id:
        ev = [{k: v for k, v in e.items() if k != "id"} for e in ev]
    p = tmp_path / name
    p.write_text(json.dumps({"events": [ev[i] for i in order]}))
    return p


def test_fix2_item7_tied_times_are_ordered_by_id_not_by_input_order(tmp_path, capsys):
    a = run(bp, ["--catalog", str(_tie_file(tmp_path, "a.json", [0, 1, 2, 3, 4, 5]))], capsys)
    b = run(bp, ["--catalog", str(_tie_file(tmp_path, "b.json", [5, 4, 3, 2, 1, 0]))], capsys)
    c = run(bp, ["--catalog", str(_tie_file(tmp_path, "c.json", [2, 0, 3, 1, 5, 4]))], capsys)
    assert a == b == c
    assert a["b"] == bp.b_positive([1.0, 2.0, 1.2, 1.9, 1.5, 2.2])["b"]   # ci1..ci4 order
    assert "3 event(s) share their time" in a["warning"] and "ordered by event id" in a["warning"]


def test_fix2_item7_tied_times_without_ids_keep_file_order_and_say_so(tmp_path, capsys):
    out = run(bp, ["--catalog", str(_tie_file(tmp_path, "n.json", [3, 1, 0, 2, 5, 4], False))],
              capsys)
    assert out["b"] == bp.b_positive([1.9, 2.0, 1.0, 1.2, 1.5, 2.2])["b"]
    assert "keep their file order" in out["warning"]


def test_fix2_item7_csv_id_column_is_read(tmp_path, capsys):
    rows = [("ci2", 2.0), ("ci1", 1.0), ("ci3", 1.2)]
    p = tmp_path / "i.csv"
    p.write_text("time,mag,id\n" + "\n".join(f"2019-07-06T03:00:10Z,{m},{i}" for i, m in rows)
                 + "\n2019-07-06T03:00:20Z,2.0,ci4\n")
    out = run(bp, ["--catalog", str(p)], capsys)
    assert out["b"] == bp.b_positive([1.0, 2.0, 1.2, 2.0])["b"]


# ---------------------------------------------------------------- docs claim (README)
def test_doc_bpositive_biased_low_when_mc_alternates_between_adjacent_events():
    n, dm = 20000, 0.1
    base = gr(1.0, n, seed=21) - 1.0
    steady = bp.b_positive(1.0 + base, dm=dm)
    alt = bp.b_positive(np.where(np.arange(n) % 2 == 0, 1.0, 1.5) + base, dm=dm)
    blocks = bp.b_positive(np.where((np.arange(n) // 500) % 2 == 0, 1.0, 1.5) + base, dm=dm)
    assert abs(steady["b"] - 1.0) < 0.05 and abs(blocks["b"] - 1.0) < 0.06
    assert alt["b"] < 0.8 and alt["b_uncertainty"] < 0.02      # biased low, small sigma


def test_scripts_load_by_path_from_another_directory(tmp_path):
    # A script loaded by file path must still find _catalog_io beside it.
    for name in ("catalog_stats", "mc_methods", "b_positive"):
        path = SCRIPTS / f"{name}.py"
        code = ("import importlib.util as u; "
                f"s = u.spec_from_file_location('m', r'{path}'); "
                "m = u.module_from_spec(s); s.loader.exec_module(m)")
        r = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_r2_empty_or_nat_times_are_dropped_not_unsorted(tmp_path):
    js = tmp_path / "c.json"
    js.write_text(json.dumps({"events": [
        {"time": "2019-07-06T03:00:50Z", "mag": 1.1, "id": "a"},
        {"time": "", "mag": 3.0, "id": "b"},
        {"time": "2019-07-06T03:00:10Z", "mag": 1.0, "id": "c"},
        {"time": "2019-07-06T03:00:30Z", "mag": 1.3, "id": "d"}]}))
    csv = tmp_path / "c.csv"
    csv.write_text("time,mag,id\n2019-07-06T03:00:50Z,1.1,a\nNaT,3.0,b\n"
                   "2019-07-06T03:00:10Z,1.0,c\n2019-07-06T03:00:30Z,1.3,d\n")
    for path in (js, csv):
        ev, notes = cio.load_events(str(path), need_time=True)
        ev, _ = cio.sort_by_time(ev)
        assert [e["id"] for e in ev] == ["c", "d", "a"], path
        assert any("dropped" in n for n in notes), (path, notes)


def test_r2_coarser_grid_names_the_data_grid():
    rng = np.random.default_rng(1)
    m01 = np.round(rng.exponential(1 / np.log(10), 5000) + 1.5, 1)
    assert cio.coarser_grid_step(m01, 0.01) == pytest.approx(0.1)
    assert cio.coarser_grid_step(m01, 0.05) == pytest.approx(0.1)
    m02 = np.round((rng.exponential(1 / np.log(10), 5000) + 1.5) / 0.2) * 0.2
    assert cio.coarser_grid_step(m02, 0.05) == pytest.approx(0.2)
    assert "0.1" in (cio.grid_warning(m01, 0.01) or "")


# ---- 2026-12-17: bin edges must not depend on the NumPy version ----------------------
def test_edge_magnitudes_go_to_the_upper_bin_in_both_fmd_functions():
    # 0.01-step magnitudes that sit exactly on 0.1 bin edges (x.x5). With np.histogram on
    # float edges these landed in different bins under NumPy 1.x and 2.x.
    mags = [1.15, 1.15, 1.25, 1.35, 1.45, 1.45, 1.45, 1.05]
    for c, inc in [cs.frequency_magnitude_distribution(mags, 0.1)[:2],
                   mm.fmd(mags, 0.1)[:2]]:
        got = {round(float(x), 1): int(n) for x, n in zip(c, inc) if n}
        assert got == {1.1: 1, 1.2: 2, 1.3: 1, 1.4: 1, 1.5: 3}


def test_maxc_matches_selection_rule_on_edges():
    # Peak bin 1.5 holds the three 1.45 events; MAXC + 0.2 = 1.7.
    mags = [1.15, 1.25, 1.35, 1.45, 1.45, 1.45, 1.6, 1.8]
    assert cs.mc_maxc(mags, 0.1) == 1.7
