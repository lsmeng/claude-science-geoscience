"""Tests for connectors/comcat/server.py.

    python -m pytest tests/test_comcat.py                 # offline, HTTP stubbed
    COMCAT_LIVE=1 python -m pytest tests/test_comcat.py   # also the live USGS checks

Offline tests replace `server._fetch` with a small fake of the USGS FDSN event service
(or `urllib.request.urlopen` for the retry tests). Tests marked LIVE need the network
and are skipped unless COMCAT_LIVE=1. Each `test_item*` covers one numbered item of the
review fixes and fails on the code before the fixes; `test_unchanged_*` tests pin
behaviour that must stay the same and pass on both. CSG_ROOT (env) points the tests at
another checkout of the repository.
"""
import importlib.util
import io
import json
import os
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("CSG_ROOT", Path(__file__).resolve().parent.parent))
_spec = importlib.util.spec_from_file_location("comcat_server",
                                               ROOT / "connectors" / "comcat" / "server.py")
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

live = pytest.mark.skipif(os.environ.get("COMCAT_LIVE") != "1",
                          reason="LIVE: set COMCAT_LIVE=1 to query earthquake.usgs.gov")


# --------------------------------------------------------------------- fake service
def feature(i, mag=2.0, etype="earthquake"):
    return {"id": f"ev{i:05d}", "type": "Feature",
            "properties": {"time": 1562400000000 + i * 1000, "mag": mag, "magType": "ml",
                           "type": etype, "place": "somewhere", "types": ",origin,"},
            "geometry": {"coordinates": [-117.5, 35.7, 8.0]}}


def product(source, code, weight, contents, **props):
    return {"source": source, "code": code, "status": "UPDATE", "preferredWeight": weight,
            "updateTime": 1562400000000, "properties": props,
            "contents": {k: {"url": f"https://example.org/{code}/{k}", "length": 10,
                             "contentType": "text/plain"} for k in contents}}


EVENT = {
    "id": "ci1", "type": "Feature",
    "properties": {"time": 1562400000000, "mag": 7.1, "magType": "mw", "place": "Ridge",
                   "products": {
                       "origin": [
                           product("ci", "ci1", 157, ["quakeml.xml"], magnitude="7.1",
                                   **{"magnitude-type": "mw", "magnitude-source": "CI",
                                      "origin-source": "CI", "eventtime": "2019-07-06T03:19:53Z"}),
                           product("us", "us1", 8, ["quakeml.xml"], magnitude="7.1",
                                   **{"magnitude-type": "mww", "magnitude-source": "us",
                                      "origin-source": "us", "eventtime": "2019-07-06T03:19:53Z"}),
                       ],
                       "moment-tensor": [
                           product("ci", "ci_mt1", 157, ["a.xml", "b.xml"],
                                   **{"scalar-moment": "2.711E+19"}),     # no derived magnitude
                           product("us", "us_mww", 68, ["c.xml"], **{
                               "derived-magnitude": "7.1", "derived-magnitude-type": "Mww"}),
                       ],
                       "shakemap": [product("ci", "sm", 232, [f"f{i}.png" for i in range(50)])],
                   }},
    "geometry": {"coordinates": [-117.6, 35.77, 8.0]},
}


class Service:
    """Fake USGS service. Holds `features`; records every URL it is asked for.

    Like the real service it rejects a longitude outside -360..360 and a box whose
    minlongitude is not below maxlongitude, and /count and /query both apply the
    eventtype and magnitude filters."""

    def __init__(self, n=0, mag=2.0, features=None):
        self.features = features if features is not None else [feature(i, mag) for i in range(n)]
        self.calls = []

    def _matching(self, q):
        out = self.features
        if "eventtype" in q:
            out = [f for f in out if f["properties"]["type"] == q["eventtype"]]
        if "minmagnitude" in q:
            out = [f for f in out if f["properties"]["mag"] >= float(q["minmagnitude"])]
        if "maxmagnitude" in q:
            out = [f for f in out if f["properties"]["mag"] <= float(q["maxmagnitude"])]
        return out

    def __call__(self, url, tries=3):
        self.calls.append(url)
        parts = urllib.parse.urlsplit(url)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(parts.query).items()}
        method = parts.path.rsplit("/", 1)[-1]
        if "eventid" in q:
            if q["eventid"] != "ci1":
                raise RuntimeError("USGS rejected the request (HTTP 404): Not Found")
            return json.dumps(EVENT)
        for k in ("minlongitude", "maxlongitude"):
            if k in q and not -360 <= float(q[k]) <= 360:
                raise RuntimeError(f"USGS rejected the request (HTTP 400): {k} must be "
                                   f"between -360 and 360")
        if "minlongitude" in q and "maxlongitude" in q and \
           float(q["minlongitude"]) >= float(q["maxlongitude"]):
            raise RuntimeError("USGS rejected the request (HTTP 400): "
                               "minlongitude must be less than maxlongitude")
        hits = self._matching(q)
        if method == "count":
            return str(len(hits))
        limit = int(q.get("limit", 20000))
        off = int(q.get("offset", 1))
        return json.dumps({"features": hits[off - 1: off - 1 + limit]})

    def query_params(self, i=-1):
        return {k: v[0] for k, v in
                urllib.parse.parse_qs(urllib.parse.urlsplit(self.calls[i]).query).items()}


@pytest.fixture
def svc(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "DATA_DIR", str(tmp_path))

    def make(n=0, mag=2.0, features=None):
        s = Service(n, mag, features)
        monkeypatch.setattr(server, "_fetch", s)
        return s
    return make


def search(**kw):
    kw.setdefault("starttime", "2019-07-01")
    kw.setdefault("endtime", "2019-07-02")
    return json.loads(server.comcat_search(**kw))


# --------------------------------------------------------------------- item 10
def test_item10_one_sided_box_bounds_are_sent(svc):
    s = svc(3)
    out = search(minlatitude=30.0)
    q = s.query_params(0)
    assert q["minlatitude"] == "30.0" and "maxlatitude" not in q
    assert "minlatitude=30.0" in out["request"]
    search(maxlongitude=-100.0, minlatitude=30.0)
    q = s.query_params(-1)
    assert q["maxlongitude"] == "-100.0" and "minlongitude" not in q


def test_item10_one_sided_bounds_in_count(svc):
    s = svc(3)
    server.comcat_count("2019-07-01", "2019-07-02", maxlatitude=40.0)
    assert s.query_params()["maxlatitude"] == "40.0"


@pytest.mark.parametrize("kw,missing", [
    (dict(latitude=35.0, longitude=-117.0), "maxradius_km"),
    (dict(latitude=35.0, maxradius_km=50.0), "longitude"),
    (dict(maxradius_km=50.0), "latitude"),
])
def test_item10_partial_radius_is_an_error(svc, kw, missing):
    svc(3)
    with pytest.raises(ValueError) as e:
        search(**kw)
    assert missing in str(e.value) and "together" in str(e.value)
    with pytest.raises(ValueError):
        server.comcat_count("2019-07-01", "2019-07-02", **kw)


def test_unchanged_full_radius_still_works(svc):
    s = svc(3)
    search(latitude=35.0, longitude=-117.0, maxradius_km=50.0)
    q = s.query_params(0)
    assert (q["latitude"], q["longitude"], q["maxradiuskm"]) == ("35.0", "-117.0", "50.0")


# --------------------------------------------------------------------- item 11
def test_item11_box_across_180_is_rewritten(svc):
    s = svc(3)
    out = search(minlatitude=-30, maxlatitude=-10, minlongitude=170, maxlongitude=-170)
    q = s.query_params(0)
    assert q["minlongitude"] == "170" and q["maxlongitude"] == "190"
    assert out["count"] == 3
    server.comcat_count("2019-07-01", "2019-07-02", minlongitude=175, maxlongitude=-175)
    assert s.query_params()["maxlongitude"] == "185"


@pytest.mark.parametrize("lo,hi,sent_lo,sent_hi", [
    (350, 10, "-10", "10"),          # both edges east of 0 (0..360 convention, across 0)
    (190, 20, "-170", "20"),
    (170, -170, "170", "190"),       # the ordinary case: west edge east, east edge west of 0
])
def test_fix2_item6_box_across_180_stays_within_the_service_limit(svc, lo, hi, sent_lo, sent_hi):
    s = svc(3)
    out = search(minlongitude=lo, maxlongitude=hi)            # the stub rejects |lon| > 360
    q = s.query_params(0)
    assert (q["minlongitude"], q["maxlongitude"]) == (sent_lo, sent_hi)
    assert out["count"] == 3
    server.comcat_count("2019-07-01", "2019-07-02", minlongitude=lo, maxlongitude=hi)
    assert s.query_params()["maxlongitude"] == sent_hi


def test_fix2_item6_stub_enforces_the_360_limit(svc):
    svc(3)
    with pytest.raises(RuntimeError) as e:
        server._get("query", {"minlongitude": 350, "maxlongitude": 370, "format": "geojson"})
    assert "-360 and 360" in str(e.value)


def test_unchanged_ordinary_box(svc):
    s = svc(3)
    search(minlatitude=35, maxlatitude=36, minlongitude=-118, maxlongitude=-117)
    q = s.query_params(0)
    assert (q["minlongitude"], q["maxlongitude"]) == ("-118", "-117")


# --------------------------------------------------------------------- item 12
def test_item12_request_reproduces_whole_paged_result(svc):
    s = svc(1234)
    out = search(limit=1200)
    assert out["saved"] is True and out["count"] == 1200
    assert sum("/query" in u for u in s.calls) == 3          # 500 + 500 + 200
    saved = json.load(open(out["file"]))
    replayed = json.loads(s(out["request"]))["features"]
    assert [f["id"] for f in replayed] == [e["id"] for e in saved["events"]]
    assert len(replayed) == 1200
    assert saved["request"] == out["request"]


def test_unchanged_request_of_single_page_search(svc):
    s = svc(10)
    out = search(limit=50)
    assert len(json.loads(s(out["request"]))["features"]) == out["count"] == 10


# --------------------------------------------------------------------- item 13
def test_item13_result_equal_to_limit_is_not_truncated(svc):
    s = svc(5)
    out = search(limit=5)
    assert out["count"] == 5 and out["truncated_at_limit"] is False
    assert sum("/count" in u for u in s.calls) == 1        # one cheap count call


def test_unchanged_left_out_events_are_flagged(svc):
    svc(6)
    out = search(limit=5)
    assert out["count"] == 5 and out["truncated_at_limit"] is True


def test_unchanged_no_extra_call_when_under_limit(svc):
    s = svc(3)
    out = search(limit=10)
    assert out["truncated_at_limit"] is False
    assert not any("/count" in u for u in s.calls)


def _mixed_features():
    """5 earthquakes of M>=3, plus 2 quarry blasts and 2 small earthquakes."""
    return ([feature(i, 3.5) for i in range(5)] +
            [feature(10 + i, 3.5, "quarry blast") for i in range(2)] +
            [feature(20 + i, 1.0) for i in range(2)])


def test_fix2_item6_truncation_count_keeps_the_eventtype_filter(svc):
    s = svc(features=_mixed_features())
    out = search(limit=5, eventtype="earthquake", minmagnitude=3)
    assert out["count"] == 5 and out["truncated_at_limit"] is False
    assert s.query_params(-1)["eventtype"] == "earthquake"            # sent to /count
    out = search(limit=4, eventtype="earthquake", minmagnitude=3)
    assert out["count"] == 4 and out["truncated_at_limit"] is True


def test_fix2_item6_truncation_count_keeps_the_magnitude_filter(svc):
    s = svc(features=_mixed_features())
    out = search(limit=7, minmagnitude=3)                             # 7 events with M >= 3
    assert out["count"] == 7 and out["truncated_at_limit"] is False
    assert "minmagnitude" in s.query_params(-1)
    out = search(limit=5, minmagnitude=3)
    assert out["truncated_at_limit"] is True


@pytest.mark.parametrize("bad", [0, -3])
def test_item13_limit_below_one_is_an_error(svc, bad):
    s = svc(3)
    with pytest.raises(ValueError) as e:
        search(limit=bad)
    assert "limit" in str(e.value) and not s.calls


# --------------------------------------------------------------------- item 14
class _Resp:
    def __init__(self, text):
        self._t = text.encode()

    def read(self):
        return self._t

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http_error(code, text):
    return urllib.error.HTTPError("http://x", code, "reason", {}, io.BytesIO(text.encode()))


@pytest.fixture
def net(monkeypatch):
    class N:
        calls = 0
        sleeps = []
        script = []
    n = N()

    def fake_urlopen(req, timeout=0):
        n.calls += 1
        step = n.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return _Resp(step)
    monkeypatch.setattr(server.urllib.request, "urlopen", fake_urlopen)
    import time
    monkeypatch.setattr(time, "sleep", lambda s: n.sleeps.append(s))
    return n


@pytest.mark.parametrize("code", [400, 404])
def test_item14_permanent_errors_fail_at_once_with_service_message(net, code):
    body = ("Error %d: Bad Request\n\nminlongitude must be less than maxlongitude\n\n"
            "Usage details are available from https://earthquake.usgs.gov" % code)
    net.script = [_http_error(code, body)]
    with pytest.raises(RuntimeError) as e:
        server._fetch("http://x/query?a=1")
    assert net.calls == 1 and net.sleeps == []
    assert "minlongitude must be less than maxlongitude" in str(e.value)
    assert str(code) in str(e.value)


@pytest.mark.parametrize("err", [
    _http_error(503, "Error 503: Service Unavailable\n\ntry later"),
    _http_error(429, "Error 429: Too Many Requests\n\nslow down"),
    urllib.error.URLError("connection reset"),
    TimeoutError("slow"),
])
def test_unchanged_transient_errors_are_retried(net, err):
    net.script = [err, "ok"]
    assert server._fetch("http://x/query") == "ok"
    assert net.calls == 2 and len(net.sleeps) == 1


def test_item14_gives_up_after_retries_with_last_message(net):
    net.script = [_http_error(503, "Error 503: Service Unavailable\n\ndown for repairs")
                  for _ in range(3)]
    with pytest.raises(RuntimeError) as e:
        server._fetch("http://x/query")
    assert net.calls == 3 and "down for repairs" in str(e.value)


def test_fix2_item6_no_sleep_after_the_last_try(net):
    net.script = [_http_error(503, "Error 503: Service Unavailable\n\ndown") for _ in range(3)]
    with pytest.raises(RuntimeError):
        server._fetch("http://x/query")
    assert net.calls == 3 and net.sleeps == [2, 4]              # two waits for three tries
    net.calls, net.sleeps = 0, []
    net.script = [urllib.error.URLError("reset")]
    with pytest.raises(RuntimeError):
        server._fetch("http://x/query", tries=1)
    assert net.calls == 1 and net.sleeps == []


def test_fix2_item6_empty_body_is_an_empty_object(monkeypatch):
    for body in ("", "  \n"):
        monkeypatch.setattr(server, "_fetch", lambda url, tries=3, b=body: b)
        data, url = server._get("query", {"eventid": "x", "format": "geojson"})
        assert data == {} and url.endswith("eventid=x&format=geojson")


# --------------------------------------------------------------------- item 15
def test_item15_get_event_lists_all_magnitudes(svc):
    svc()
    r = json.loads(server.comcat_get_event("ci1"))
    mags = {(m["product"], m["source"], m["type"], m["mag"]) for m in r["magnitudes"]}
    assert mags == {("origin", "ci", "mw", 7.1), ("origin", "us", "mww", 7.1),
                    ("moment-tensor", "us", "Mww", 7.1), ("moment-tensor", "ci", "Mw", 6.89)}
    assert r["mag"] == 7.1 and r["magtype"] == "mw"          # summary fields unchanged


def test_fix2_item5_scalar_moment_only_tensor_gets_a_derived_mw(svc):
    svc()
    r = json.loads(server.comcat_get_event("ci1"))
    d = [m for m in r["magnitudes"] if m.get("derived_from")]
    assert len(d) == 1
    assert d[0]["source"] == "ci" and d[0]["product"] == "moment-tensor" and d[0]["mag"] == 6.89
    assert d[0]["type"] == "Mw" and d[0]["derived_from"] == "scalar-moment"
    assert d[0]["scalar_moment_nm"] == 2.711e19
    # tensors that report a magnitude themselves are not marked as derived
    assert all("derived_from" not in m for m in r["magnitudes"] if m["source"] == "us")


def test_fix2_item5_mw_from_moment_unit_and_bad_input():
    assert server._mw_from_moment("2.711E+19") == 6.89
    assert server._mw_from_moment(5.01e19) == 7.07           # the us Mww tensor, reported 7.1
    assert server._mw_from_moment(10 ** 16.6) == 5.0         # N m: Mw 5 is 10^(1.5*5 + 9.1) = 10^16.6
    for bad in (None, "", "abc", 0, -1e19):
        assert server._mw_from_moment(bad) is None


def test_item15_get_event_gives_urls_of_preferred_instance(svc):
    svc()
    r = json.loads(server.comcat_get_event("ci1"))
    mt = r["products_available"]["moment-tensor"]
    assert mt["n"] == 2 and mt["preferred"]["source"] == "ci"
    assert mt["urls"] == {"a.xml": "https://example.org/ci_mt1/a.xml",
                          "b.xml": "https://example.org/ci_mt1/b.xml"}
    assert "c.xml" not in mt["urls"]                          # the us instance is not listed
    sm = r["products_available"]["shakemap"]
    assert len(sm["urls"]) == server.URL_MAX and sm["n_contents"] == 50
    assert sm["urls_truncated"] is True and mt["urls_truncated"] is False


# --------------------------------------------------------------------- item 16
def test_item16_default_instance_and_instance_list(svc):
    svc()
    r = json.loads(server.comcat_get_product("ci1", "moment-tensor"))
    assert r["instance"] == {"index": 0, "source": "ci", "code": "ci_mt1"}
    assert [(i["index"], i["source"]) for i in r["instances"]] == [(0, "ci"), (1, "us")]
    assert set(r["contents"]) == {"a.xml", "b.xml"}          # default behaviour kept


def test_item16_pick_by_source_or_index(svc):
    svc()
    r = json.loads(server.comcat_get_product("ci1", "moment-tensor", source="US"))
    assert r["instance"]["source"] == "us" and set(r["contents"]) == {"c.xml"}
    r = json.loads(server.comcat_get_product("ci1", "moment-tensor", index=1))
    assert r["instance"]["code"] == "us_mww"
    r = json.loads(server.comcat_get_product("ci1", "moment-tensor", source="us", index=1))
    assert r["instance"]["index"] == 1


def test_item16_bad_selection_lists_instances(svc):
    svc()
    for kw in (dict(source="nc"), dict(index=5), dict(source="ci", index=1)):
        r = json.loads(server.comcat_get_product("ci1", "moment-tensor", **kw))
        assert "error" in r and len(r["instances"]) == 2


# --------------------------------------------------------------------- item 17
def test_item17_content_response_has_request(svc):
    svc()
    r = json.loads(server.comcat_get_product("ci1", "moment-tensor", content="c.xml",
                                             source="us"))
    assert r["request"].endswith("eventid=ci1&format=geojson")
    assert r["url"] == "https://example.org/us_mww/c.xml" and r["instance"]["source"] == "us"
    miss = json.loads(server.comcat_get_product("ci1", "moment-tensor", content="zzz"))
    assert "error" in miss and "request" in miss


# --------------------------------------------------------------------- LIVE checks
@live
def test_live_fix2_item5_scalar_moment_unit_is_n_m():
    """Mw from the scalar moment (N m) matches the magnitude the same instance reports."""
    data, _ = server._get("query", {"eventid": "ci38457511", "format": "geojson"})
    n = 0
    for inst in data["properties"]["products"]["moment-tensor"]:
        q = inst["properties"]
        if q.get("derived-magnitude") and q.get("scalar-moment"):
            assert abs(server._mw_from_moment(q["scalar-moment"]) - float(q["derived-magnitude"])) < 0.06
            n += 1
    assert n >= 1



@live
def test_live_item11_box_across_180_returns_events_on_both_sides():
    r = search(starttime="2019-01-01", endtime="2019-12-31", minmagnitude=6.5,
               minlongitude=170, maxlongitude=-170)
    lons = [e["lon"] for e in r["events"]]
    assert r["count"] > 0 and all(l >= 170 or l <= -170 for l in lons)
    assert any(l < 0 for l in lons) or any(l > 0 for l in lons)


@live
def test_live_item10_one_sided_box():
    a = search(starttime="2019-07-04", endtime="2019-07-06", minmagnitude=4, minlatitude=35.5)
    b = search(starttime="2019-07-04", endtime="2019-07-06", minmagnitude=4)
    assert 0 < a["count"] < b["count"] and all(e["lat"] >= 35.5 for e in a["events"])


@live
def test_live_item12_13_paged_request_replays_and_truncation(monkeypatch):
    monkeypatch.setattr(server, "PAGE", 100)               # force several pages
    kw = dict(starttime="2019-07-06", endtime="2019-07-08", minlatitude=35, maxlatitude=36.5,
              minlongitude=-118.5, maxlongitude=-117, save_to=None)
    out = search(limit=250, **kw)
    assert out["count"] == 250 and out["truncated_at_limit"] is True
    replay = json.loads(server._fetch(out["request"]))["features"]
    assert [f["id"] for f in replay] == [e["id"] for e in json.load(open(out["file"]))["events"]]
    total = json.loads(server.comcat_count(**{k: v for k, v in kw.items()
                                              if k != "save_to"}))["count"]
    full = search(limit=total, **kw)
    assert full["count"] == total and full["truncated_at_limit"] is False


@live
def test_live_item14_service_message_is_kept():
    with pytest.raises(RuntimeError) as e:
        server._get("query", {"starttime": "2019-07-06", "endtime": "2019-07-07",
                              "minlongitude": 170, "maxlongitude": -170, "format": "geojson"})
    assert "minlongitude must be less than maxlongitude" in str(e.value)
    with pytest.raises(RuntimeError) as e:
        server.comcat_get_event("zzz_not_an_event")
    assert "404" in str(e.value)


@live
def test_live_item15_16_17_ridgecrest_mainshock():
    ev = json.loads(server.comcat_get_event("ci38457511"))
    assert {m["type"] for m in ev["magnitudes"]} >= {"mw", "mww"}
    derived = [m for m in ev["magnitudes"] if m.get("derived_from") == "scalar-moment"]
    assert any(m["source"] == "ci" and 6.8 < m["mag"] < 7.0 for m in derived)
    assert ev["products_available"]["moment-tensor"]["urls"]
    mt = json.loads(server.comcat_get_product("ci38457511", "moment-tensor"))
    assert len(mt["instances"]) >= 2 and mt["instance"]["index"] == 0
    us = json.loads(server.comcat_get_product("ci38457511", "moment-tensor", source="us"))
    assert us["instance"]["source"] == "us" and us["contents"]
    name = next(iter(us["contents"]))
    one = json.loads(server.comcat_get_product("ci38457511", "moment-tensor",
                                               content=name, source="us"))
    assert one["request"] and one["instance"]["source"] == "us"
