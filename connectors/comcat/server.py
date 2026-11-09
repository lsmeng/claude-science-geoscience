#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["mcp>=1.2.0,<2"]
# ///
"""
comcat-mcp — Model Context Protocol connector for the USGS ComCat catalog.

The authoritative, deduplicated ANSS Comprehensive Catalog (ComCat): origins,
magnitudes, and per-event "products" (ShakeMap, moment tensor, focal mechanism,
phase data, finite-fault, PAGER). Analogue of Claude Science's biology catalogs.

Implemented as a **thin, dependency-light HTTP client** over the USGS FDSNWS-event
service (`earthquake.usgs.gov/fdsnws/event/1/`) — no `libcomcat` required, only the
Python stdlib. GeoJSON is used because it carries the `products` index that plain
FDSN-event does not.

Design (shared with fdsnws-mcp):
- Times are ISO-8601 UTC only.
- `comcat_count` is a cheap pre-check against the hard **20,000-event cap** so the
  agent can auto-chunk large queries.
- Every result carries a `request` (the exact query URL) for provenance.

Run (stdio):  uv run server.py     (dependencies install themselves)
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request

BASE = "https://earthquake.usgs.gov/fdsnws/event/1"
_UA = {"User-Agent": "claude-science-geoscience/0.1 (comcat-mcp)"}
CAP = 20000  # USGS hard cap per query
PAGE = 500  # events per request when paging a large search
URL_MAX = 30  # download URLs listed per product in comcat_get_event
INLINE_MAX = 200  # bigger results are saved to a file instead of returned inline
DATA_DIR = os.environ.get("COMCAT_MCP_DATADIR", "./comcat_data")

try:
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("comcat")
except ModuleNotFoundError:  # pragma: no cover - SDK-less fallback so tools stay callable
    class _NoMCP:
        def tool(self, *a, **k):
            def deco(fn):
                return fn
            return deco

        def run(self):
            raise SystemExit("Install 'mcp' to run as an MCP server; tools remain importable.")
    mcp = _NoMCP()


def _service_message(body: str) -> str:
    """The human part of a USGS error page ('Error 400: Bad Request\n\n<why>\n\nUsage...')."""
    parts = [p.strip() for p in (body or "").split("\n\n") if p.strip()]
    if len(parts) >= 2:
        return f"{parts[0]}: {parts[1]}"
    return (parts[0] if parts else "")[:300]


def _fetch(url: str, tries: int = 3) -> str:
    """GET with retries: USGS sometimes drops a long response mid-stream.

    Network errors, 429 and 5xx are retried. Other HTTP errors (400, 404, ...) are
    permanent: they fail at once with the service's own message.
    """
    import http.client
    import time
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            try:
                msg = _service_message(e.read().decode("utf-8", "replace"))
            except Exception:  # pragma: no cover
                msg = ""
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"USGS rejected the request (HTTP {e.code}): "
                                   f"{msg or e.reason}\n  {url}") from None
            last = f"HTTP {e.code} {msg}".strip()
        except (http.client.IncompleteRead, urllib.error.URLError, TimeoutError) as e:
            last = e
        if i < tries - 1:
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"USGS request failed after {tries} tries: {last}")


def _url(method: str, params: dict) -> str:
    q = {k: v for k, v in params.items() if v is not None}
    return f"{BASE}/{method}?" + urllib.parse.urlencode(q)


def _get(method: str, params: dict, raw: bool = False):
    """GET {BASE}/{method}?{params}; return parsed JSON (or raw text)."""
    url = _url(method, params)
    body = _fetch(url)
    if raw:
        return body, url
    return (json.loads(body) if body.strip() else {}), url


def _bbox_radius(kw, minlatitude, maxlatitude, minlongitude, maxlongitude,
                 latitude, longitude, maxradius_km):
    """Add the spatial filters to `kw`.

    Box bounds are sent one by one (the service accepts one-sided bounds). A radius
    needs latitude, longitude and maxradius_km together. A box with minlongitude >
    maxlongitude crosses 180 degrees: it is sent as maxlongitude + 360 (the service
    accepts -360 to 360), so 170 .. -170 becomes 170 .. 190.
    """
    radial = {"latitude": latitude, "longitude": longitude, "maxradius_km": maxradius_km}
    missing = [k for k, v in radial.items() if v is None]
    if missing and len(missing) < 3:
        raise ValueError("a radius search needs latitude, longitude and maxradius_km "
                         f"together; missing: {', '.join(missing)}")
    if minlongitude is not None and maxlongitude is not None and minlongitude > maxlongitude:
        if maxlongitude + 360 <= 360:
            maxlongitude = maxlongitude + 360
        else:                                  # both east of 0: shift the west edge instead
            minlongitude = minlongitude - 360
    for k, v in (("minlatitude", minlatitude), ("maxlatitude", maxlatitude),
                 ("minlongitude", minlongitude), ("maxlongitude", maxlongitude)):
        if v is not None:
            kw[k] = v
    if not missing:
        kw.update(latitude=latitude, longitude=longitude, maxradiuskm=maxradius_km)
    return kw


@mcp.tool()
def comcat_count(
    starttime: str,
    endtime: str,
    minmagnitude: float = None,
    maxmagnitude: float = None,
    minlatitude: float = None,
    maxlatitude: float = None,
    minlongitude: float = None,
    maxlongitude: float = None,
    latitude: float = None,
    longitude: float = None,
    maxradius_km: float = None,
    mindepth_km: float = None,
    maxdepth_km: float = None,
) -> str:
    """Return how many ComCat events match a query (cheap pre-check vs the 20k cap).

    Use this before comcat_search on wide windows: if count > 20000, split the time
    range. Returns JSON {count, over_cap, request}.
    """
    kw = dict(starttime=starttime, endtime=endtime,
              minmagnitude=minmagnitude, maxmagnitude=maxmagnitude,
              mindepth=mindepth_km, maxdepth=maxdepth_km, format="text")
    _bbox_radius(kw, minlatitude, maxlatitude, minlongitude, maxlongitude,
                 latitude, longitude, maxradius_km)
    body, url = _get("count", kw, raw=True)
    n = int(body.strip())
    return json.dumps({"count": n, "over_cap": n > CAP, "request": url}, indent=2)


@mcp.tool()
def comcat_search(
    starttime: str,
    endtime: str,
    minmagnitude: float = None,
    maxmagnitude: float = None,
    minlatitude: float = None,
    maxlatitude: float = None,
    minlongitude: float = None,
    maxlongitude: float = None,
    latitude: float = None,
    longitude: float = None,
    maxradius_km: float = None,
    mindepth_km: float = None,
    maxdepth_km: float = None,
    eventtype: str = None,
    orderby: str = "time",
    limit: int = 500,
    save_to: str = None,
) -> str:
    """Search ComCat and return a compact event list.

    Times ISO-8601 UTC. Box (min/max lat/lon) OR radial (latitude, longitude,
    maxradius_km). Depths km, positive down. Large searches are fetched in pages
    (limit up to 20000, at least 1). Returns JSON {count, events:[{id, time, lat, lon,
    depth_km, mag, magtype, place, types}], request, truncated_at_limit}. `types` lists
    the products available per event (shakemap, moment-tensor, ...) for
    comcat_get_product. `request` is one URL that returns the whole result when fetched;
    `truncated_at_limit` is true only when more matching events exist than were returned.

    Box bounds may be one-sided (e.g. only minlatitude). A radius needs latitude,
    longitude and maxradius_km together (otherwise an error). minlongitude >
    maxlongitude means a box across 180 degrees (170 .. -170 is sent as 170 .. 190).

    To keep the conversation small, a result with more than 200 events is written to
    a JSON file (`save_to`, or COMCAT_MCP_DATADIR) and only the first 20 events are
    returned together with {"file": path, "saved": true}. The file has the same
    {"events": [...]} layout, so analysis skills (e.g. catalog-statistics) read it directly.
    """
    base = dict(starttime=starttime, endtime=endtime,
                minmagnitude=minmagnitude, maxmagnitude=maxmagnitude,
                mindepth=mindepth_km, maxdepth=maxdepth_km,
                eventtype=eventtype, orderby=orderby, format="geojson")
    _bbox_radius(base, minlatitude, maxlatitude, minlongitude, maxlongitude,
                 latitude, longitude, maxradius_km)
    if limit < 1:
        raise ValueError(f"limit must be at least 1 (got {limit})")
    limit = min(limit, CAP)

    events, offset = [], 1
    while len(events) < limit:
        n = min(PAGE, limit - len(events))
        data, _ = _get("query", dict(base, limit=n, offset=offset))
        feats = data.get("features", [])
        for f in feats:
            p = f.get("properties", {})
            coords = (f.get("geometry") or {}).get("coordinates", [None, None, None])
            events.append({
                "id": f.get("id"),
                "time": _epoch_ms_to_iso(p.get("time")),
                "lat": coords[1], "lon": coords[0],
                "depth_km": coords[2],
                "mag": p.get("mag"), "magtype": p.get("magType"),
                "place": p.get("place"),
                "types": [t for t in (p.get("types") or "").split(",") if t],
            })
        if len(feats) < n:
            break
        offset += n

    # One URL that returns the whole result (the pages above are an implementation detail).
    url = _url("query", dict(base, limit=limit))
    truncated = False
    if len(events) >= limit:      # only now could matching events have been left out
        cnt = {k: v for k, v in base.items() if k not in ("orderby", "format")}
        body, _ = _get("count", dict(cnt, format="text"), raw=True)
        truncated = int(body.strip()) > len(events)
    out = {"count": len(events), "events": events, "request": url,
           "truncated_at_limit": truncated}
    if save_to or len(events) > INLINE_MAX:
        path = save_to or os.path.join(
            DATA_DIR, f"comcat_{starttime[:10]}_{endtime[:10]}_{len(events)}.json")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(out, fh)
        out = {"count": len(events), "saved": True, "file": os.path.abspath(path),
               "events": events[:20], "note": "first 20 of the saved events shown",
               "request": url, "truncated_at_limit": out["truncated_at_limit"]}
    return json.dumps(out, indent=2)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _mw_from_moment(m0_nm):
    """Moment magnitude from a scalar moment in N m: Mw = (2/3)(log10(M0) - 9.1).
    None when the moment is missing or not positive."""
    m0 = _num(m0_nm)
    if m0 is None or m0 <= 0:
        return None
    return round(2.0 / 3.0 * (math.log10(m0) - 9.1), 2)


def _magnitudes(products):
    """Every magnitude the event's origin products (and moment tensors) carry, with
    who reported it and the magnitude type. A moment tensor that reports only a
    `scalar-moment` (N m) gets Mw computed from it, flagged by `derived_from`."""
    out = []
    for inst in products.get("origin") or []:
        q = inst.get("properties") or {}
        if q.get("magnitude") is None:
            continue
        out.append({"product": "origin", "source": inst.get("source"),
                    "origin_source": q.get("origin-source"),
                    "magnitude_source": q.get("magnitude-source"),
                    "mag": _num(q.get("magnitude")), "type": q.get("magnitude-type"),
                    "origin_time": q.get("eventtime"), "code": inst.get("code"),
                    "status": q.get("evaluation-status") or inst.get("status")})
    for inst in products.get("moment-tensor") or []:
        q = inst.get("properties") or {}
        if q.get("derived-magnitude") is None:
            mw = _mw_from_moment(q.get("scalar-moment"))
            if mw is not None:
                out.append({"product": "moment-tensor", "source": inst.get("source"),
                            "origin_source": None, "magnitude_source": inst.get("source"),
                            "mag": mw, "type": "Mw", "origin_time": None,
                            "code": inst.get("code"), "status": inst.get("status"),
                            "derived_from": "scalar-moment",
                            "scalar_moment_nm": _num(q.get("scalar-moment"))})
            continue
        out.append({"product": "moment-tensor", "source": inst.get("source"),
                    "origin_source": None, "magnitude_source": inst.get("source"),
                    "mag": _num(q.get("derived-magnitude")),
                    "type": q.get("derived-magnitude-type"), "origin_time": None,
                    "code": inst.get("code"), "status": inst.get("status")})
    return out


def _instances(plist):
    return [{"index": i, "source": x.get("source"), "code": x.get("code"),
             "updateTime": _epoch_ms_to_iso(x.get("updateTime")),
             "status": x.get("status"), "preferredWeight": x.get("preferredWeight")}
            for i, x in enumerate(plist)]


@mcp.tool()
def comcat_get_event(eventid: str) -> str:
    """Fetch full detail for one ComCat event by id (e.g. 'hv70116556').

    Returns JSON with the preferred origin, `magnitudes` (every magnitude carried by the
    origin and moment-tensor products: product source, magnitude source, type, value;
    a moment tensor with only a scalar moment gets Mw = (2/3)(log10(M0) - 9.1), M0 in N m,
    marked `derived_from: "scalar-moment"`), and `products_available`:
    per product type the number of instances, the preferred instance (the one USGS lists
    first) and download URLs of its files (at most 30 per product; use comcat_get_product
    for the full list, other instances, or a file's contents).
    """
    data, url = _get("query", {"eventid": eventid, "format": "geojson"})
    p = data.get("properties", {})
    g = data.get("geometry", {}) or {}
    coords = g.get("coordinates", [None, None, None])
    products = {}
    for ptype, plist in (p.get("products") or {}).items():
        if plist:
            pref = plist[0]
            contents = pref.get("contents") or {}
            names = list(contents)[:URL_MAX]
            products[ptype] = {
                "n": len(plist),
                "preferred": {"source": pref.get("source"), "code": pref.get("code"),
                              "updateTime": _epoch_ms_to_iso(pref.get("updateTime")),
                              "status": pref.get("status")},
                "n_contents": len(contents),
                "urls": {k: contents[k].get("url") for k in names},
                "urls_truncated": len(contents) > URL_MAX,
            }
    out = {
        "id": data.get("id"),
        "time": _epoch_ms_to_iso(p.get("time")),
        "lat": coords[1], "lon": coords[0], "depth_km": coords[2],
        "mag": p.get("mag"), "magtype": p.get("magType"), "place": p.get("place"),
        "magnitudes": _magnitudes(p.get("products") or {}),
        "products_available": products,
        "request": url,
    }
    return json.dumps(out, indent=2)


@mcp.tool()
def comcat_get_product(eventid: str, producttype: str, content: str = None,
                       source: str = None, index: int = None) -> str:
    """List (or fetch the URL of) a product's contents for an event.

    producttype e.g. 'moment-tensor', 'focal-mechanism', 'shakemap', 'phase-data',
    'origin'. Without `content`, lists available content files + their URLs. With
    `content` (a filename from that list), returns that file's direct URL and, for
    small text/quakeml/json files, its body. Returns JSON.

    An event can carry several instances of one product (e.g. moment tensors from ci
    and us). By default the first (preferred) instance is used. `source` (e.g. 'us')
    picks the first instance from that source; `index` picks by position in the
    `instances` list that every response includes. Both given must agree.
    """
    data, url = _get("query", {"eventid": eventid, "format": "geojson"})
    allp = data.get("properties", {}).get("products") or {}
    plist = allp.get(producttype)
    if not plist:
        return json.dumps({"error": f"no product '{producttype}' for {eventid}",
                           "available_products": sorted(k for k, v in allp.items() if v),
                           "request": url}, indent=2)
    inst_list = _instances(plist)
    sel = 0
    if source is not None:
        hits = [i for i, x in enumerate(plist)
                if str(x.get("source")).lower() == source.lower()]
        if not hits:
            return json.dumps({"error": f"no '{producttype}' instance from source "
                               f"'{source}'", "instances": inst_list, "request": url},
                              indent=2)
        sel = hits[0]
    if index is not None:
        if not 0 <= index < len(plist):
            return json.dumps({"error": f"index {index} out of range (0..{len(plist) - 1})",
                               "instances": inst_list, "request": url}, indent=2)
        if source is not None and sel != index and \
           str(plist[index].get("source")).lower() != source.lower():
            return json.dumps({"error": f"instance {index} is from source "
                               f"'{plist[index].get('source')}', not '{source}'",
                               "instances": inst_list, "request": url}, indent=2)
        sel = index
    contents = plist[sel].get("contents") or {}
    chosen = {"index": sel, "source": plist[sel].get("source"),
              "code": plist[sel].get("code")}
    if content is None:
        return json.dumps({
            "eventid": eventid, "producttype": producttype,
            "instance": chosen, "instances": inst_list,
            "contents": {k: v.get("url") for k, v in contents.items()},
            "request": url,
        }, indent=2)
    item = contents.get(content)
    if not item:
        return json.dumps({"error": f"no content '{content}'", "instance": chosen,
                           "available": list(contents)[:40], "request": url}, indent=2)
    result = {"eventid": eventid, "producttype": producttype,
              "content": content, "url": item.get("url"),
              "bytes": item.get("length"), "type": item.get("contentType"),
              "instance": chosen, "instances": inst_list, "request": url}
    # inline small text-ish payloads
    ctype = (item.get("contentType") or "")
    if item.get("url") and (item.get("length") or 0) < 200000 and \
       any(t in ctype for t in ("text", "xml", "json")):
        try:
            body, _ = _get_url(item["url"])
            result["body"] = body[:200000]
        except Exception as e:  # pragma: no cover
            result["body_error"] = str(e)
    return json.dumps(result, indent=2)


def _get_url(url):
    return _fetch(url), url


def _epoch_ms_to_iso(ms):
    """USGS times are epoch milliseconds UTC. Convert without Date.now-style calls."""
    if ms is None:
        return None
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    mcp.run()
