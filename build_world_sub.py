#!/usr/bin/env python3
"""Build world_sub.js (window.TPG_SUB): static first-level subdivision SHAPES for the
stats page's subdivision map, named exactly the way gen_geo.py names subdivisions.

How the map works: gen_geo.py (run by CI on every data update) gives every guess its
country + subdivision with gen_geo.Geocoder (stats_geo.js gsub/gsubN/gsubC). The stats
page lights the subdivision map from THAT per-guess assignment, so the map covers every
guess - including rounds added after this file was built - and always agrees with the
"where guesses landed" list. This file holds geometry only (no per-guess or per-round
data), so it is NOT part of CI: rebuild it only when the borders or gen_geo.Geocoder's
rules change, and then bump SUBV in stats.html so browsers fetch the new file. (Should
the list ever name a subdivision this file lacks, stats.html draws a small dot for it.)

Shapes: one per GeoNames admin1 region that contains a 5000+ town (= every subdivision
gen_geo.py can emit), built from Natural Earth 10m admin-1 pieces:
  * each piece's country comes from the same Geocoder.country() gen_geo.py uses (so a
    piece is only ever drawn for the country a guess there would be counted in);
  * the piece goes to the admin1 region of that country's towns inside it (majority;
    a town sitting just offshore attaches to the nearest piece; a piece with no town
    takes what Geocoder.resolve() gives a point inside it), and one region's pieces are
    dissolved into a single outline (shared borders cancel), e.g. Lazio's 5 provinces;
  * where Natural Earth is COARSER than GeoNames (Kenya's 8 old provinces vs 47
    counties, DR Congo's 11 vs 26 provinces, single-piece Puerto Rico, ...), a piece
    holding a region found nowhere else is carved among its towns' regions by nearest
    town - the same rule gen_geo.py applies to guesses;
  * a region with no usable piece at all (tiny atolls/cays) gets a small dot per town.
NE's own gn_a1_code is not used: it is stale or wrong in places (it tags Anseba as
Maekel and leaves Westminster blank).

Usage: python3 build_world_sub.py <data_dir> <out_js> [stats_geo.js to validate against]
"""
import json, math, os, sys
from collections import Counter, defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_geo import Geocoder, dl   # noqa: E402  (the one country/subdivision rule)

NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson"
EPS = float(os.environ.get("EPS", "0.02"))   # Douglas-Peucker tolerance for real outlines, degrees
SNAP = 7                                     # decimals used to match shared border vertices
OFFSHORE = 0.3                               # attach a town outside every piece if within this many degrees
CELLS = 120000                               # raster budget per carved piece


def load_obj(fn):
    t = open(fn, encoding="utf-8").read()
    return json.loads(t[t.index("=") + 1: t.rindex(";")])


# ---------------- geometry helpers ----------------
def pip_many(px, py, ring):
    """Even-odd point-in-ring for many points at once. ring: (m,2) array."""
    x1 = ring[:, 0]; y1 = ring[:, 1]; x2 = np.roll(x1, -1); y2 = np.roll(y1, -1)
    dy = y2 - y1; slope = (x2 - x1) / np.where(dy == 0.0, 1.0, dy)
    out = np.zeros(len(px), dtype=bool)
    step = max(1, 4_000_000 // max(1, len(x1)))
    for s in range(0, len(px), step):
        X = px[s:s + step, None]; Y = py[s:s + step, None]
        cond = (y1 > Y) != (y2 > Y)
        out[s:s + step] = (np.count_nonzero(cond & (X < x1 + (Y - y1) * slope), axis=1) & 1) == 1
    return out


def in_piece(px, py, polys):
    res = np.zeros(len(px), dtype=bool)
    for rings in polys:
        o = rings[0]
        m = (px >= o[:, 0].min()) & (px <= o[:, 0].max()) & (py >= o[:, 1].min()) & (py <= o[:, 1].max())
        if not m.any():
            continue
        idx = np.nonzero(m)[0]
        ins = pip_many(px[idx], py[idx], o)
        for h in rings[1:]:
            ins &= ~pip_many(px[idx], py[idx], h)
        res[idx[ins]] = True
    return res


def interior_point(polys):
    """A point inside the piece's largest polygon: middle of the widest span on its mid-latitude."""
    best = max(polys, key=lambda rr: np.ptp(rr[0][:, 0]) * np.ptp(rr[0][:, 1]))
    o = best[0]; y = float((o[:, 1].min() + o[:, 1].max()) / 2.0); xs = []
    for r in best:
        x1 = r[:, 0]; y1 = r[:, 1]; x2 = np.roll(x1, -1); y2 = np.roll(y1, -1)
        m = (y1 > y) != (y2 > y)
        xs += (x1[m] + (y - y1[m]) * (x2[m] - x1[m]) / (y2[m] - y1[m])).tolist()
    xs.sort(); bw, bx = -1.0, None
    for k in range(0, len(xs) - 1, 2):
        if xs[k + 1] - xs[k] > bw:
            bw, bx = xs[k + 1] - xs[k], (xs[k] + xs[k + 1]) / 2.0
    return (float(o[0, 0]), float(o[0, 1])) if bx is None else (bx, y)


def signed_area(pts):
    a = 0.0; n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]; x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return a / 2.0


def clean_ring(ring):
    out = []
    for x, y in ring:
        v = (round(float(x), SNAP), round(float(y), SNAP))
        if not out or out[-1] != v:
            out.append(v)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out if len(out) >= 3 else None


def chain(edges):
    """Directed edge multiset {(a,b): n} -> closed rings, or None if an edge dangles."""
    adj = defaultdict(list)
    for (a, b), n in edges.items():
        adj[a].extend([b] * n)
    rings = []
    while adj:
        start = next(iter(adj)); ring = [start]; cur = start
        while True:
            nx = adj.get(cur)
            if not nx:
                return None
            nxt = nx.pop()
            if not nx:
                del adj[cur]
            if nxt == start:
                break
            ring.append(nxt); cur = nxt
        if len(ring) >= 3:
            rings.append(ring)
    return rings


def dissolve(polys):
    """Union of edge-sharing polygons by cancelling shared opposite-direction edges."""
    edges = Counter()
    for rings in polys:
        for ri, ring in enumerate(rings):
            pts = clean_ring(ring)
            if not pts:
                continue
            a = signed_area(pts)
            if (ri == 0 and a < 0) or (ri > 0 and a > 0):   # outer CCW, holes CW
                pts.reverse()
            n = len(pts)
            for i in range(n):
                e = (pts[i], pts[(i + 1) % n]); rev = (e[1], e[0])
                if edges[rev] > 0:
                    edges[rev] -= 1
                    if not edges[rev]:
                        del edges[rev]
                else:
                    edges[e] += 1
    return chain(edges)


def dp_simplify(pts, eps):
    """Iterative Douglas-Peucker on an open ring (treated as closed); 3-dp output."""
    P = np.asarray(list(pts) + [pts[0]], dtype=float); n = len(P)
    if n >= 5 and eps > 0:
        keep = np.zeros(n, dtype=bool); keep[0] = keep[-1] = True
        far = int(np.argmax(np.hypot(P[:, 0] - P[0, 0], P[:, 1] - P[0, 1]))); keep[far] = True
        stack = [(0, far), (far, n - 1)]; e2 = eps * eps
        while stack:
            a, b = stack.pop()
            if b - a < 2:
                continue
            seg = P[a + 1:b]; ax, ay = P[a]; bx, by = P[b]; dx, dy = bx - ax, by - ay; dd = dx * dx + dy * dy
            if dd == 0.0:
                d = (seg[:, 0] - ax) ** 2 + (seg[:, 1] - ay) ** 2
            else:
                t = np.clip(((seg[:, 0] - ax) * dx + (seg[:, 1] - ay) * dy) / dd, 0.0, 1.0)
                d = (seg[:, 0] - (ax + t * dx)) ** 2 + (seg[:, 1] - (ay + t * dy)) ** 2
            i = int(np.argmax(d))
            if d[i] > e2:
                m = a + 1 + i; keep[m] = True; stack.append((a, m)); stack.append((m, b))
        P = P[keep]
    out = []
    for x, y in P[:-1]:
        v = [round(float(x), 3), round(float(y), 3)]
        if not out or out[-1] != v:
            out.append(v)
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


def carve(polys, tx, ty, tlab):
    """Rasterise a piece, label each cell by its nearest town, vectorise each label.
    Returns ({label: [ring, ...]}, cell size in degrees)."""
    xs = np.concatenate([r[:, 0] for rr in polys for r in rr]); ys = np.concatenate([r[:, 1] for rr in polys for r in rr])
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    c = max(0.0008, math.sqrt(max(1e-9, (x1 - x0) * (y1 - y0)) / CELLS))
    nx = int(math.ceil((x1 - x0) / c)) + 1; ny = int(math.ceil((y1 - y0) / c)) + 1
    A = np.concatenate([r for rr in polys for r in rr]); B = np.concatenate([np.roll(r, -1, axis=0) for rr in polys for r in rr])
    xa, ya, xb, yb = A[:, 0], A[:, 1], B[:, 0], B[:, 1]
    inside = np.zeros((ny, nx), dtype=bool)
    for j in range(ny):                                   # scan-line even-odd fill of cell centres
        y = y0 + (j + 0.5) * c
        m = (ya > y) != (yb > y)
        if not m.any():
            continue
        xx = np.sort(xa[m] + (y - ya[m]) * (xb[m] - xa[m]) / (yb[m] - ya[m]))
        for k in range(0, len(xx) - 1, 2):
            i0 = max(0, int(math.ceil((xx[k] - x0) / c - 0.5))); i1 = min(nx - 1, int(math.floor((xx[k + 1] - x0) / c - 0.5)))
            if i1 >= i0:
                inside[j, i0:i1 + 1] = True
    jj, ii = np.nonzero(inside)
    if not len(jj):
        return {}, c
    cx = x0 + (ii + 0.5) * c; cy = y0 + (jj + 0.5) * c; k = math.cos(math.radians((y0 + y1) / 2))
    lab = np.empty(len(jj), dtype=np.int64)
    for s in range(0, len(jj), 20000):                    # nearest town per cell
        d = ((cx[s:s + 20000, None] - tx[None, :]) * k) ** 2 + (cy[s:s + 20000, None] - ty[None, :]) ** 2
        lab[s:s + 20000] = tlab[np.argmin(d, axis=1)]
    grid = np.full((ny + 2, nx + 2), -1, dtype=np.int64); grid[jj + 1, ii + 1] = lab
    out = {}
    for L in np.unique(lab):
        M = grid == L; core = M[1:-1, 1:-1]
        edges = Counter()
        for (jb, ib) in zip(*np.nonzero(core & ~M[:-2, 1:-1])):   # bottom: left->right
            edges[((ib, jb), (ib + 1, jb))] += 1
        for (jb, ib) in zip(*np.nonzero(core & ~M[1:-1, 2:])):    # right: bottom->top
            edges[((ib + 1, jb), (ib + 1, jb + 1))] += 1
        for (jb, ib) in zip(*np.nonzero(core & ~M[2:, 1:-1])):    # top: right->left
            edges[((ib + 1, jb + 1), (ib, jb + 1))] += 1
        for (jb, ib) in zip(*np.nonzero(core & ~M[1:-1, :-2])):   # left: top->bottom
            edges[((ib, jb + 1), (ib, jb))] += 1
        out[int(L)] = [[(x0 + a * c, y0 + b * c) for a, b in r] for r in (chain(edges) or [])]
    return out, c


def main():
    data_dir, out_js = sys.argv[1], sys.argv[2]
    validate = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(data_dir, exist_ok=True)
    from build_data import ISO2
    geo = Geocoder(data_dir, ISO2)

    # ---- towns -> (country name, admin1 name), the keys gen_geo.py emits ----
    tlat, tlon, tcc = geo.lat, geo.lon, geo.cc
    tkey = []; kcc = {}
    for j in range(len(tlat)):
        cn = ISO2.get(tcc[j]); nm = geo.town_admin1(j)
        tkey.append((cn, nm) if (cn and nm) else None)
        if cn and nm:
            kcc.setdefault((cn, nm), tcc[j])
    keys = sorted(set(k for k in tkey if k)); kid = {k: i for i, k in enumerate(keys)}
    tk = np.array([kid[k] if k else -1 for k in tkey])
    print("first-level regions gen_geo.py can emit: %d" % len(keys))

    # ---- Natural Earth 10m admin-1 pieces, each with the country gen_geo.py gives a point inside it ----
    gj = json.load(open(dl(NE, os.path.join(data_dir, "ne_10m_admin_1_states_provinces.geojson")), encoding="utf-8"))
    pieces = []
    for ft in gj["features"]:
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
        allp = np.concatenate([rr[0] for rr in polys])
        rx, ry = interior_point(polys)
        iso, _ = geo.country(ry, rx)
        pieces.append({"polys": polys, "bb": (allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()),
                       "nm": ft["properties"].get("name") or "", "iso": iso, "rep": (rx, ry)})
    print("NE pieces: %d (no country - open water/Antarctica: %d)" % (len(pieces), sum(1 for p in pieces if not p["iso"])))

    # ---- which towns lie in which piece (offshore towns attach to the nearest piece) ----
    town_piece = np.full(len(tlat), -1, dtype=np.int64)
    for pi, pc in enumerate(pieces):
        x0, y0, x1, y1 = pc["bb"]
        cand = np.nonzero((tlon >= x0) & (tlon <= x1) & (tlat >= y0) & (tlat <= y1) & (town_piece < 0))[0]
        if len(cand):
            town_piece[cand[in_piece(tlon[cand], tlat[cand], pc["polys"])]] = pi
    orphan = np.nonzero((town_piece < 0) & (tk >= 0))[0]
    best = np.full(len(tlat), np.inf)
    for pi, pc in enumerate(pieces):
        x0, y0, x1, y1 = pc["bb"]
        o = orphan[(tlon[orphan] >= x0 - OFFSHORE) & (tlon[orphan] <= x1 + OFFSHORE) & (tlat[orphan] >= y0 - OFFSHORE) & (tlat[orphan] <= y1 + OFFSHORE)]
        if not len(o):
            continue
        V = np.concatenate([rr[0] for rr in pc["polys"]])
        for s in range(0, len(o), 64):
            oo = o[s:s + 64]
            d = np.min((tlon[oo, None] - V[None, :, 0]) ** 2 + (tlat[oo, None] - V[None, :, 1]) ** 2, axis=1)
            better = (d < best[oo]) & (d < OFFSHORE ** 2)
            best[oo[better]] = d[better]; town_piece[oo[better]] = pi
    # a town inside a piece of ANOTHER country (coarse coastline: Taipa in the Guangdong piece,
    # Gorizia in Slovenia's Sempeter-Vrtojba) moves to the nearest piece of its own country
    moved = 0
    for j in np.nonzero((town_piece >= 0) & (tk >= 0))[0]:
        pi = town_piece[j]
        if pieces[pi]["iso"] == tcc[j]:
            continue
        bestd, bestp = 1.0, -1
        for qi, q in enumerate(pieces):
            if q["iso"] != tcc[j]:
                continue
            x0, y0, x1, y1 = q["bb"]
            if tlon[j] < x0 - 1 or tlon[j] > x1 + 1 or tlat[j] < y0 - 1 or tlat[j] > y1 + 1:
                continue
            V = np.concatenate([rr[0] for rr in q["polys"]])
            d = float(np.min((V[:, 0] - tlon[j]) ** 2 + (V[:, 1] - tlat[j]) ** 2))
            if d < bestd:
                bestd, bestp = d, qi
        if bestp >= 0:
            town_piece[j] = bestp; moved += 1
    print("towns attached from offshore: %d | moved out of another country's piece: %d | unplaced: %d" % (
        int(np.sum(np.isfinite(best))), moved, int(np.sum((town_piece < 0) & (tk >= 0)))))

    # ---- votes (same-country towns only) -> majority; carve pieces hiding a region found nowhere else ----
    votes = [Counter() for _ in pieces]
    for j in np.nonzero((town_piece >= 0) & (tk >= 0))[0]:
        pi = town_piece[j]
        if pieces[pi]["iso"] == tcc[j]:
            votes[pi][int(tk[j])] += 1
    major = {pi: v.most_common(1)[0][0] for pi, v in enumerate(votes) if v}
    hold = set(major.values())
    via = Counter(); whole = defaultdict(list); parts = defaultdict(list); owner = {}
    for pi, pc in enumerate(pieces):
        if pi in major and any(k not in hold for k in votes[pi]):
            js = np.nonzero((town_piece == pi) & (tk >= 0))[0]
            js = js[tcc[js] == pc["iso"]]
            labs, c = carve(pc["polys"], tlon[js], tlat[js], tk[js])
            ext = max(pc["bb"][2] - pc["bb"][0], pc["bb"][3] - pc["bb"][1])
            eps = max(c, min(EPS, ext / 50.0))
            for L, rings in labs.items():
                parts[L].append((rings, eps)); owner.setdefault(L, set()).add(pi)
            via["carved among its towns"] += 1
        elif pi in major:
            whole[major[pi]].append(pc["polys"]); owner.setdefault(major[pi], set()).add(pi); via["towns inside"] += 1
        elif pc["iso"]:
            sn, cn, _ = geo.resolve(pc["rep"][1], pc["rep"][0])
            k = kid.get((cn, sn))
            if k is not None:
                whole[k].append(pc["polys"]); owner.setdefault(k, set()).add(pi); via["no town: Geocoder.resolve"] += 1
            else:
                via["not drawn (no subdivision there)"] += 1
        else:
            via["not drawn (no country)"] += 1
    print("pieces: %s" % dict(via))
    cross = sorted(set((pieces[pi]["nm"], ISO2.get(pieces[pi]["iso"]), keys[k]) for k, ps in owner.items() for pi in ps
                       if ISO2.get(pieces[pi]["iso"]) != keys[k][0]))
    print("pieces drawn for another country's region: %d %s" % (len(cross), cross[:10]))

    # ---- dissolve + simplify ----
    regions = []; stat = Counter(); dots = []
    for k in range(len(keys)):
        g = []
        if whole[k]:
            polys = [rr for pl in whole[k] for rr in pl]
            rings = dissolve(polys) if len(polys) > 1 else None
            if rings is None:
                rings = [x for x in (clean_ring(r) for rr in polys for r in rr) if x]
                stat["kept as pieces" if len(polys) > 1 else "single piece"] += 1
            else:
                stat["dissolved"] += 1
            sg = [s for s in (dp_simplify(r, EPS) for r in rings) if len(s) >= 4]
            if not sg:
                sg = [s for s in (dp_simplify(r, 0.0) for r in rings) if len(s) >= 3]
                stat["tiny, kept at full detail"] += 1
            g += sg
        for rings, eps in parts.get(k, ()):
            g += [s for s in (dp_simplify(r, eps) for r in rings) if len(s) >= 3]
        if parts.get(k):
            stat["has a carved part"] += 1
        if not g:   # no usable piece (tiny atolls/cays): a small dot per town
            for j in np.nonzero(tk == k)[0]:
                kx = 0.03 / max(0.2, math.cos(math.radians(tlat[j])))
                g.append([[round(float(tlon[j] + kx * math.cos(a)), 3), round(float(tlat[j] + 0.03 * math.sin(a)), 3)]
                          for a in np.linspace(0, 2 * math.pi, 13)[:-1]])
            stat["town dot"] += 1; dots.append("%s/%s" % keys[k])
        regions.append({"nm": keys[k][1], "c": keys[k][0], "cc": kcc[keys[k]], "g": g})
    print("regions: %d | %s" % (len(regions), dict(stat)))
    print("   town dots:", ", ".join(dots))

    out = {"gen": __import__("datetime").datetime.utcnow().strftime("%Y-%m-%d"), "v": 2, "r": regions,
           # legacy fields: a cached old stats.html then shows "nothing lit" instead of crashing
           "gN": 0, "gw": 1, "gsub": "", "ts": {}}
    with open(out_js, "w", encoding="utf-8") as f:
        f.write("window.TPG_SUB=")
        json.dump(out, f, separators=(",", ":"), ensure_ascii=False)
        f.write(";")
    import gzip
    print("wrote %s %d bytes (%d gzipped), %d vertices" % (out_js, os.path.getsize(out_js),
          len(gzip.compress(open(out_js, "rb").read(), 9)), sum(len(r) for x in regions for r in x["g"])))

    if validate:   # every subdivision the list shows must have a shape
        G = load_obj(validate)
        A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"; AM = {ch: i for i, ch in enumerate(A)}
        s, w, n = G["gsub"], G["gsubW"], G["gN"]; per = Counter(); p = 0
        for _ in range(n):
            v = 0
            for _ in range(w):
                v = v * 64 + AM[s[p]]; p += 1
            per[v] += 1
        have = set((r["c"], r["nm"]) for r in regions)
        used = [gi for gi in per if G["gsubN"][gi]]
        miss = [(G["gsubC"][gi], G["gsubN"][gi], per[gi]) for gi in used if (G["gsubC"][gi], G["gsubN"][gi]) not in have]
        print("VALIDATE list subdivisions: %d used, %d without a shape (%d of %d guesses) %s" % (
            len(used), len(miss), sum(m[2] for m in miss), sum(per[gi] for gi in used), miss[:10]))
        havecc = set((r["cc"], r["nm"]) for r in regions); byname = Counter(r["nm"] for r in regions)
        rm = [(k, G["sub"][k], G["subCc"][k]) for k in G["sub"]   # stats.html: (code, name), else a unique name
              if (G["subCc"][k], G["sub"][k]) not in havecc and byname.get(G["sub"][k], 0) != 1]
        print("VALIDATE round targets: %d, without a shape: %d %s" % (len(G["sub"]), len(rm), rm[:10]))


if __name__ == "__main__":
    main()
