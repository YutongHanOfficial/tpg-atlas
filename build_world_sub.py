#!/usr/bin/env python3
"""Build world_sub.js (window.TPG_SUB) — admin-1 geometry + per-guess / per-round
region ids for the stats page's SUBDIVISION map. One-time + static-ish (borders
change rarely); NOT part of CI. Lazy-loaded by the page only in subdivision mode.

It REUSES the border-accurate country already in stats_geo.js (gsubC) and then
resolves the first-level subdivision WITHIN that country via Natural Earth 10m
admin-1 point-in-polygon (containing polygon, else nearest region centroid), so
the subdivision map stays consistent with the country map (e.g. the China/Russia/
North Korea tripoint guess resolves to China/Jilin, never flipping to NK).

Usage: python3 build_world_sub.py <data_dir> <stats_geo.js> <out_js>
  (points.js is read from out_js's directory; build_data.ISO2 via PYTHONPATH)
"""
import json, os, sys, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson"
UA = "tpg-atlas-build"
ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
AMAP = {c: i for i, c in enumerate(ALPHA)}
EPS = float(os.environ.get("EPS", "0.025"))


def dl(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=240) as r:
        open(dest, "wb").write(r.read())
    return dest


def pack(ids):
    mx = max(ids) if ids else 0
    w = 1
    while 64 ** w <= mx:
        w += 1
    out = []
    for v in ids:
        s = []
        x = int(v)
        for _ in range(w):
            s.append(ALPHA[x & 63]); x >>= 6
        out.append("".join(reversed(s)))
    return w, "".join(out)


def unpack(s, w, n):
    a = []; p = 0
    for _ in range(n):
        v = 0
        for _ in range(w):
            v = v * 64 + AMAP[s[p]]; p += 1
        a.append(v)
    return a


def dp(pts, eps):
    if len(pts) < 3:
        return pts
    def rec(a, b):
        ax, ay = pts[a]; bx, by = pts[b]
        dx, dy = bx - ax, by - ay; dd = dx * dx + dy * dy
        idx, far = -1, -1.0
        for i in range(a + 1, b):
            px, py = pts[i]
            if dd == 0:
                d = (px - ax) ** 2 + (py - ay) ** 2
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / dd
                t = 0.0 if t < 0 else (1.0 if t > 1 else t)
                cx, cy = ax + t * dx, ay + t * dy
                d = (px - cx) ** 2 + (py - cy) ** 2
            if d > far:
                far, idx = d, i
        if far > eps * eps and idx != -1:
            return rec(a, idx)[:-1] + rec(idx, b)
        return [pts[a], pts[b]]
    return rec(0, len(pts) - 1)


def simp_ring(ring, eps):
    pts = [[round(float(x), 3), round(float(y), 3)] for x, y in ring]
    if pts and pts[0] != pts[-1]:
        pts.append(pts[0])
    s = dp(pts, eps)
    if s and s[0] == s[-1]:
        s = s[:-1]
    return s if len(s) >= 4 else None


def raw_ring(ring):
    """Unsimplified outline (3dp, de-duped) — used for regions too small to survive DP."""
    out = []
    for x, y in ring:
        xy = [round(float(x), 3), round(float(y), 3)]
        if out and out[-1] == xy:
            continue
        out.append(xy)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out if len(out) >= 3 else None


def _in_ring(px, py, ring):
    x1 = ring[:, 0]; y1 = ring[:, 1]; x2 = np.roll(x1, -1); y2 = np.roll(y1, -1)
    cond = (y1 > py) != (y2 > py)
    dy = y2 - y1; denom = np.where(dy == 0.0, 1.0, dy)
    xint = x1 + (py - y1) * (x2 - x1) / denom
    return (int(np.count_nonzero(cond & (px < xint))) & 1) == 1


def load_obj(fn):
    t = open(fn, encoding="utf-8").read()
    return json.loads(t[t.index("=") + 1: t.rindex(";")])


def main():
    data_dir, stats_geo_js, out_js = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(data_dir, exist_ok=True)
    src_dir = os.path.dirname(os.path.abspath(out_js))

    TPG = load_obj(os.path.join(src_dir, "points.js"))
    G = load_obj(stats_geo_js)
    from build_data import ISO2
    pts = TPG["pts"]; truth = TPG["truth"]; countries = TPG["countries"]
    gN = G.get("gN", 0)
    GSUB = unpack(G["gsub"], G["gsubW"], gN) if gN else []
    gsubC = G["gsubC"]
    guess_country = [gsubC[GSUB[i]] if i < gN else "" for i in range(len(pts))]

    # NE 10m admin-1 -> features grouped by country name
    path = dl(NE, os.path.join(data_dir, "ne_10m_admin_1_states_provinces.geojson"))
    gj = json.load(open(path, encoding="utf-8"))
    feats = []
    by_country = {}
    for ft in gj["features"]:
        pr = ft["properties"]
        iso = (pr.get("iso_a2") or "").strip().upper()
        if not iso or iso == "-99":
            code = (pr.get("iso_3166_2") or "")
            iso = code.split("-")[0].upper() if "-" in code else ""
        cn = ISO2.get(iso)
        if not cn:
            continue
        geom = ft.get("geometry") or {}
        t = geom.get("type"); cs = geom.get("coordinates")
        raw = [cs] if t == "Polygon" else (cs if t == "MultiPolygon" else [])
        polys = []
        for poly in raw:
            rr = [np.asarray(r, dtype=float) for r in poly if len(r) >= 4]
            if rr:
                polys.append(rr)
        if not polys:
            continue
        allpts = np.concatenate([rings[0] for rings in polys])
        bb = (allpts[:, 0].min(), allpts[:, 1].min(), allpts[:, 0].max(), allpts[:, 1].max())
        cen = (float(allpts[:, 0].mean()), float(allpts[:, 1].mean()))
        fi = len(feats)
        feats.append({"en": pr.get("name_en") or pr.get("name") or "", "cn": cn,
                      "polys": polys, "bb": bb, "cen": cen})
        by_country.setdefault(cn, []).append(fi)
    # smallest-bbox-first within a country so enclosed/small regions win
    for cn in by_country:
        by_country[cn].sort(key=lambda fi: (feats[fi]["bb"][2] - feats[fi]["bb"][0]) * (feats[fi]["bb"][3] - feats[fi]["bb"][1]))
    print("admin1 features usable: %d across %d countries" % (len(feats), len(by_country)))

    def region_of(country, lat, lon):
        cand = by_country.get(country)
        if not cand:
            return None
        for fi in cand:
            bb = feats[fi]["bb"]
            if lon < bb[0] or lon > bb[2] or lat < bb[1] or lat > bb[3]:
                continue
            for rings in feats[fi]["polys"]:
                if _in_ring(lon, lat, rings[0]) and not any(_in_ring(lon, lat, h) for h in rings[1:]):
                    return fi
        # nearest centroid within the country (coastal / simplification gaps)
        best, bd = None, 1e18
        for fi in cand:
            cx, cy = feats[fi]["cen"]; d = (cx - lon) ** 2 + (cy - lat) ** 2
            if d < bd:
                bd, best = d, fi
        return best

    reg_id = {}; reg_list = []
    def rid(fi):
        r = reg_id.get(fi)
        if r is None:
            r = len(reg_list) + 1; reg_id[fi] = r; reg_list.append(fi)
        return r

    gsub_ids = [0] * len(pts)
    cache = {}; got = 0
    for i, p in enumerate(pts):
        c = guess_country[i]
        if not c:
            continue
        la, lo = p[0], p[1]; k = (c, round(la, 1), round(lo, 1))
        fi = cache.get(k, 0)
        if fi == 0:
            fi = region_of(c, la, lo); cache[k] = fi
        if fi is not None:
            gsub_ids[i] = rid(fi); got += 1

    ts = {}
    for t in truth:
        ci = t[4]
        if not ci:
            continue
        fi = region_of(countries[ci], t[0], t[1])
        if fi is not None:
            ts[str(t[2])] = rid(fi)

    r = []; boxed = 0
    for fi in reg_list:
        f = feats[fi]; g = []
        for rings in f["polys"]:
            for ring in rings:
                s = simp_ring(ring, EPS)
                if s:
                    g.append(s)
        if not g:  # too small to survive simplification -> keep its real (unsimplified) outline
            for rings in f["polys"]:
                for ring in rings:
                    s = raw_ring(ring)
                    if s:
                        g.append(s)
            boxed += 1
        r.append({"nm": f["en"], "c": f["cn"], "g": g})
    print("tiny regions kept at full detail (no simplification):", boxed)
    gw, gsub = pack(gsub_ids)
    out = {"gen": __import__("datetime").datetime.utcnow().strftime("%Y-%m-%d"),
           "gN": len(pts), "r": r, "gw": gw, "gsub": gsub, "ts": ts}
    with open(out_js, "w", encoding="utf-8") as f:
        f.write("window.TPG_SUB=")
        json.dump(out, f, separators=(",", ":"), ensure_ascii=False)
        f.write(";")
    print("guesses with a region: %d/%d (%.1f%%), distinct regions %d, target rounds mapped %d"
          % (got, len(pts), 100.0 * got / len(pts), len(reg_list), len(ts)))
    print("wrote", out_js, os.path.getsize(out_js), "bytes")


if __name__ == "__main__":
    main()
