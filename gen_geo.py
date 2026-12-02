#!/usr/bin/env python3
"""Generate stats_geo.js (window.TPG_GEO) for the Travel Pics stats page.

Reverse-geocodes:
  * each finalized round's answer coordinate -> its first-level subdivision
    (admin1), constrained to the round's own country for accuracy;
  * every finalized guess -> its country by POINT-IN-POLYGON against real
    country borders (Natural Earth 50m), then its first-level subdivision by
    nearest populated place WITHIN that country. Points that fall outside every
    border (open water) fall back to the globally nearest populated place.
    Emitted as compact per-guess arrays so the client can build any aggregate
    (where guesses land by country / by region) or per-player distribution.

Offline-ish: downloads GeoNames + Natural Earth files once into an isolated
data dir and parses them as plain text/JSON. numpy only (no scipy/shapely).

Usage: python3 gen_geo.py <data_dir> <rounds_json_or_api> <out_js>
"""
import io, json, math, os, sys, urllib.request, zipfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

GEO = "https://download.geonames.org/export/dump/"
NE50 = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson"
UA = "tpg-atlas-build"
OCEAN = "Ocean / remote"
ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"

# ISO2 -> continent (Natural Earth style groupings; a few common dependencies included)
CONT = {
 "AF":"Asia","AX":"Europe","AL":"Europe","DZ":"Africa","AS":"Oceania","AD":"Europe","AO":"Africa","AI":"North America","AQ":"Antarctica","AG":"North America","AR":"South America","AM":"Asia","AW":"North America","AU":"Oceania","AT":"Europe","AZ":"Asia",
 "BS":"North America","BH":"Asia","BD":"Asia","BB":"North America","BY":"Europe","BE":"Europe","BZ":"North America","BJ":"Africa","BM":"North America","BT":"Asia","BO":"South America","BQ":"North America","BA":"Europe","BW":"Africa","BV":"Antarctica","BR":"South America","IO":"Asia","BN":"Asia","BG":"Europe","BF":"Africa","BI":"Africa",
 "KH":"Asia","CM":"Africa","CA":"North America","CV":"Africa","KY":"North America","CF":"Africa","TD":"Africa","CL":"South America","CN":"Asia","CX":"Asia","CC":"Asia","CO":"South America","KM":"Africa","CG":"Africa","CD":"Africa","CK":"Oceania","CR":"North America","CI":"Africa","HR":"Europe","CU":"North America","CW":"North America","CY":"Asia","CZ":"Europe",
 "DK":"Europe","DJ":"Africa","DM":"North America","DO":"North America",
 "EC":"South America","EG":"Africa","SV":"North America","GQ":"Africa","ER":"Africa","EE":"Europe","SZ":"Africa","ET":"Africa",
 "FK":"South America","FO":"Europe","FJ":"Oceania","FI":"Europe","FR":"Europe","GF":"South America","PF":"Oceania","TF":"Antarctica",
 "GA":"Africa","GM":"Africa","GE":"Asia","DE":"Europe","GH":"Africa","GI":"Europe","GR":"Europe","GL":"North America","GD":"North America","GP":"North America","GU":"Oceania","GT":"North America","GG":"Europe","GN":"Africa","GW":"Africa","GY":"South America",
 "HT":"North America","HM":"Antarctica","HN":"North America","HK":"Asia","HU":"Europe",
 "IS":"Europe","IN":"Asia","ID":"Asia","IR":"Asia","IQ":"Asia","IE":"Europe","IM":"Europe","IL":"Asia","IT":"Europe",
 "JM":"North America","JP":"Asia","JE":"Europe","JO":"Asia",
 "KZ":"Asia","KE":"Africa","KI":"Oceania","KP":"Asia","KR":"Asia","KW":"Asia","KG":"Asia",
 "LA":"Asia","LV":"Europe","LB":"Asia","LS":"Africa","LR":"Africa","LY":"Africa","LI":"Europe","LT":"Europe","LU":"Europe",
 "MO":"Asia","MK":"Europe","MG":"Africa","MW":"Africa","MY":"Asia","MV":"Asia","ML":"Africa","MT":"Europe","MH":"Oceania","MQ":"North America","MR":"Africa","MU":"Africa","YT":"Africa","MX":"North America","FM":"Oceania","MD":"Europe","MC":"Europe","MN":"Asia","ME":"Europe","MS":"North America","MA":"Africa","MZ":"Africa","MM":"Asia",
 "NA":"Africa","NR":"Oceania","NP":"Asia","NL":"Europe","NC":"Oceania","NZ":"Oceania","NI":"North America","NE":"Africa","NG":"Africa","NU":"Oceania","NF":"Oceania","MP":"Oceania","NO":"Europe",
 "OM":"Asia","PK":"Asia","PW":"Oceania","PS":"Asia","PA":"North America","PG":"Oceania","PY":"South America","PE":"South America","PH":"Asia","PN":"Oceania","PL":"Europe","PT":"Europe","PR":"North America",
 "QA":"Asia","RE":"Africa","RO":"Europe","RU":"Europe","RW":"Africa",
 "BL":"North America","SH":"Africa","KN":"North America","LC":"North America","MF":"North America","PM":"North America","VC":"North America","WS":"Oceania","SM":"Europe","ST":"Africa","SA":"Asia","SN":"Africa","RS":"Europe","SC":"Africa","SL":"Africa","SG":"Asia","SX":"North America","SK":"Europe","SI":"Europe","SB":"Oceania","SO":"Africa","ZA":"Africa","GS":"Antarctica","SS":"Africa","ES":"Europe","LK":"Asia","SD":"Africa","SR":"South America","SJ":"Europe","SE":"Europe","CH":"Europe","SY":"Asia",
 "TW":"Asia","TJ":"Asia","TZ":"Africa","TH":"Asia","TL":"Asia","TG":"Africa","TK":"Oceania","TO":"Oceania","TT":"North America","TN":"Africa","TR":"Asia","TM":"Asia","TC":"North America","TV":"Oceania",
 "UG":"Africa","UA":"Europe","AE":"Asia","GB":"Europe","US":"North America","UM":"Oceania","UY":"South America","UZ":"Asia",
 "VU":"Oceania","VA":"Europe","VE":"South America","VN":"Asia","VG":"North America","VI":"North America",
 "WF":"Oceania","EH":"Africa","YE":"Asia","ZM":"Africa","ZW":"Africa","XK":"Europe",
}


def dl(url, dest, timeout=180):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    with open(dest, "wb") as f:
        f.write(data)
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


def load_borders(data_dir):
    """NE 50m admin-0 -> [(iso2, (minx,miny,maxx,maxy), [ [ext, hole, ...], ... ]), ...],
    smallest-bbox first so tight/enclosed countries win ties."""
    path = dl(NE50, os.path.join(data_dir, "ne_50m_admin_0_countries.geojson"))
    gj = json.load(open(path, encoding="utf-8"))
    borders = []
    for ft in gj.get("features", []):
        props = ft.get("properties", {}) or {}
        iso = ""
        # Real ISO fields ONLY. WB_A2/POSTAL are NOT ISO codes and collide with
        # unrelated countries' ISO codes (Somaliland POSTAL "SL"=Sierra Leone,
        # N.Cyprus "CN"=China, Siachen "SG"=Singapore). De-facto states with no
        # ISO fall through to the nearest-city fallback -> their sovereign parent.
        for key in ("ISO_A2_EH", "ISO_A2"):
            v = (props.get(key) or "").strip().upper()
            if v and v != "-99":
                iso = v; break
        if not iso:
            continue
        geom = ft.get("geometry") or {}
        t = geom.get("type"); cs = geom.get("coordinates")
        raw = [cs] if t == "Polygon" else (cs if t == "MultiPolygon" else [])
        polys = []; mnx = mny = 1e18; mxx = mxy = -1e18
        for poly in raw:
            rings = []
            for ring in poly:
                if len(ring) < 4:
                    continue
                arr = np.asarray(ring, dtype=float)
                rings.append(arr)
                mnx = min(mnx, arr[:, 0].min()); mxx = max(mxx, arr[:, 0].max())
                mny = min(mny, arr[:, 1].min()); mxy = max(mxy, arr[:, 1].max())
            if rings:
                polys.append(rings)
        if polys:
            borders.append((iso, (mnx, mny, mxx, mxy), polys))
    for src, dst, pt, box in MOVE_PIECES:   # Crimea -> Ukraine
        for bi, (iso, bb, polys) in enumerate(borders):
            if iso == src:
                piece = take_piece(polys, pt, box)
                if piece is not None:
                    borders[bi] = (iso, polys_bbox(polys), polys)
                    borders.append((dst, polys_bbox([piece]), [piece]))
                    break
    borders.sort(key=lambda b: (b[1][2] - b[1][0]) * (b[1][3] - b[1][1]))
    return borders


def _in_ring(px, py, ring):
    x1 = ring[:, 0]; y1 = ring[:, 1]
    x2 = np.roll(x1, -1); y2 = np.roll(y1, -1)
    cond = (y1 > py) != (y2 > py)
    dy = y2 - y1
    denom = np.where(dy == 0.0, 1.0, dy)
    xint = x1 + (py - y1) * (x2 - x1) / denom
    return (int(np.count_nonzero(cond & (px < xint))) & 1) == 1


# Natural Earth's default worldview draws Crimea as a separate piece of Russia. This site follows
# ISO 3166 and GeoNames, whose towns name every subdivision here and code Crimea's as Ukraine, so
# that piece is moved to Ukraine (in these borders and in build_world.py's country outlines).
# Before this a guess in Simferopol took the nearest Russia-coded town and was listed as
# "Russia / Krasnodar Krai". Each entry: (from, to, (lon, lat) inside the piece, a box the piece
# must fit in - so a redrawn source file can never hand over more than Crimea).
MOVE_PIECES = [("RU", "UA", (34.10, 44.95), (32.0, 44.0, 37.0, 46.5))]


def take_piece(polys, pt, box):
    """Remove and return the polygon ([outer, hole, ...]) of `polys` whose outer ring holds
    pt=(lon, lat), if it fits inside box=(minx, miny, maxx, maxy); else None."""
    for k, poly in enumerate(polys):
        o = np.asarray(poly[0], dtype=float)
        if _in_ring(pt[0], pt[1], o):
            if o[:, 0].min() >= box[0] and o[:, 1].min() >= box[1] and o[:, 0].max() <= box[2] and o[:, 1].max() <= box[3]:
                return polys.pop(k)
            return None
    return None


def polys_bbox(polys):
    o = np.concatenate([np.asarray(p[0], dtype=float) for p in polys])
    return (o[:, 0].min(), o[:, 1].min(), o[:, 0].max(), o[:, 1].max())


def point_iso(borders, px, py):
    for iso, bb, polys in borders:
        if px < bb[0] or px > bb[2] or py < bb[1] or py > bb[3]:
            continue
        for rings in polys:
            if _in_ring(px, py, rings[0]) and not any(_in_ring(px, py, h) for h in rings[1:]):
                return iso
    return None


# Natural Earth's 50m admin-0 polygons swallow places that GeoNames (and the game) give a
# country code of their own: France's and the Netherlands' overseas parts (French Guiana,
# Reunion, Bonaire, ...), Norway's Svalbard and Jan Mayen, and Spain's Ceuta and Melilla,
# too small at 50m to be cut out of Morocco. Inside those polygons the nearest town among
# the polygon's country and these parts ("CC" = a whole country, "CC.A1" = one admin1
# region of it) decides the country. Before this, a guess in French Guiana took the nearest
# *France-coded* town (in Europe) and was listed under "New Aquitaine", a guess in Ceuta
# was Morocco, and one in Svalbard was Norway's "Finnmark".
OVERSEAS = {"FR": ("GF", "GP", "MQ", "RE", "YT", "PM", "BL", "MF"), "NL": ("BQ",), "NO": ("SJ",),
            "MA": ("ES.CE", "ES.ML")}


class Geocoder:
    """Country + first-level subdivision for a point: border polygon first, then the
    GeoNames admin1 region of the nearest 5000+ town in that country. The single rule
    behind the per-guess regions in stats_geo.js AND the map shapes build_world_sub.py
    writes to world_sub.js, so the stats page's list and map can never disagree."""

    def __init__(self, data_dir, ISO2):
        self.ISO2 = ISO2
        a1 = dl(GEO + "admin1CodesASCII.txt", os.path.join(data_dir, "admin1CodesASCII.txt"))
        self.admin1 = {}
        for line in open(a1, encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                self.admin1[parts[0]] = parts[1]
        print("admin1 entries:", len(self.admin1))

        czip = dl(GEO + "cities5000.zip", os.path.join(data_dir, "cities5000.zip"))
        lat, lon, cc, a1c, name, pop = [], [], [], [], [], []
        with zipfile.ZipFile(czip) as z:
            with z.open("cities5000.txt") as fh:
                for raw in io.TextIOWrapper(fh, encoding="utf-8"):
                    p = raw.split("\t")
                    if len(p) < 11:
                        continue
                    try:
                        la = float(p[4]); lo = float(p[5])
                    except ValueError:
                        continue
                    lat.append(la); lon.append(lo); cc.append(p[8]); a1c.append(p[10])
                    name.append(p[1]); pop.append(int(p[14]) if len(p) > 14 and p[14].isdigit() else 0)
        self.lat = np.array(lat); self.lon = np.array(lon)
        self.cc = np.array(cc, dtype=object); self.a1c = np.array(a1c, dtype=object)
        self.name = name; self.pop = np.array(pop)   # town names + populations (build_sub2.py names unnamed units by them)
        print("cities:", len(self.lat))
        by_cc = {}
        for i, c in enumerate(self.cc):
            by_cc.setdefault(c, []).append(i)
        self.by_cc = {k: np.array(v) for k, v in by_cc.items()}
        # per OVERSEAS polygon country: its own towns + the towns of the parts it swallows
        self.overseas = {}
        for iso, parts in OVERSEAS.items():
            idx = [self.by_cc[iso]] if iso in self.by_cc else []
            for code in parts:
                pc, _, a1 = code.partition(".")
                p = self.by_cc.get(pc)
                if p is not None and ISO2.get(pc):
                    idx.append(p[self.a1c[p] == a1] if a1 else p)
            if len(idx) > 1:
                self.overseas[iso] = np.concatenate(idx)
        self.grid = {}
        for ii in range(len(self.lat)):
            self.grid.setdefault((int(math.floor(self.lat[ii])), int(math.floor(self.lon[ii]))), []).append(ii)

        try:
            self.borders = load_borders(data_dir)
            print("border polygons: %d countries" % len(self.borders))
        except Exception as e:
            self.borders = None
            print("borders unavailable, falling back to nearest-city for country:", e)

    def _nearest(self, idx, tlat, tlon):
        la = np.radians(self.lat[idx]); lo = np.radians(self.lon[idx])
        p1 = np.radians(tlat); l1 = np.radians(tlon)
        h = np.sin((la - p1) / 2) ** 2 + np.cos(p1) * np.cos(la) * np.sin((lo - l1) / 2) ** 2
        return idx[int(np.argmin(h))]

    def town_admin1(self, j):
        return self.admin1.get("%s.%s" % (self.cc[j], self.a1c[j]), "")

    def nearest_admin1(self, tlat, tlon, iso, strict=False):
        idx = self.by_cc.get(iso)
        if idx is None or len(idx) == 0:
            if strict:
                return ""
            idx = np.arange(len(self.lat))
        return self.town_admin1(self._nearest(idx, tlat, tlon))

    def _block(self, bl, bo, r):
        c = []
        for a in range(bl - r, bl + r + 1):
            for b in range(bo - r, bo + r + 1):
                g = self.grid.get((a, b))
                if g:
                    c += g
        return c

    def nearest_town(self, qlat, qlon):
        """Index of the nearest 5000+ town within ~8 degrees, else None."""
        bl = int(math.floor(qlat)); bo = int(math.floor(qlon))
        for r in range(0, 8):
            if self._block(bl, bo, r):
                cand = np.array(self._block(bl, bo, r + 1))
                p1 = math.radians(qlat)
                dla = np.radians(self.lat[cand] - qlat); dlo = np.radians(self.lon[cand] - qlon)
                h = np.sin(dla / 2) ** 2 + math.cos(p1) * np.cos(np.radians(self.lat[cand])) * np.sin(dlo / 2) ** 2
                return int(cand[int(np.argmin(h))])
        return None

    def country(self, la, lo):
        """-> (iso2, source): 'pip' (inside a border), 'near' (nearest town), or (None, 'ocean')."""
        iso = point_iso(self.borders, lo, la) if self.borders is not None else None
        if iso and self.ISO2.get(iso):
            idx = self.overseas.get(iso)
            if idx is not None:
                iso = self.cc[self._nearest(idx, la, lo)]
            return iso, "pip"
        j = self.nearest_town(la, lo)   # outside every border (open water) or unnamed territory
        if j is not None:
            iso2 = (self.cc[j] or "").upper()
            if self.ISO2.get(iso2):
                return iso2, "near"
        return None, "ocean"

    def resolve(self, la, lo):
        """-> (region_name, country_name, source)."""
        iso, src = self.country(la, lo)
        if not iso:
            return "", "", "ocean"
        return self.nearest_admin1(la, lo, iso, strict=True), self.ISO2[iso], src


# ---------------- second level (sub2/<CC>.js shapes from build_sub2.py) ----------------
SUB2_NEAR = 0.15   # a point outside every unit (coastline/border slack) takes the nearest unit within this many degrees


def _pip_many(px, py, ring):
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


def _seg_dist2(x, y, r, kx):
    """Squared distance (degrees, longitude scaled by kx) from (x, y) to a closed ring's edges."""
    ax = (r[:, 0] - x) * kx; ay = r[:, 1] - y
    bx = np.roll(ax, -1); by = np.roll(ay, -1); dx = bx - ax; dy = by - ay; dd = dx * dx + dy * dy
    t = np.clip(-(ax * dx + ay * dy) / np.where(dd == 0.0, 1.0, dd), 0.0, 1.0)
    px = ax + t * dx; py = ay + t * dy
    return float(np.min(px * px + py * py))


def load_sub2(path):
    t = open(path, encoding="utf-8").read()
    return json.loads(t[t.index("(") + 1: t.rindex(")")])


def assign_sub2(lat, lon, isos, sub2_dir, files):
    """Second-level unit for each point, inside the country the first level gave it, using the
    same shapes the map draws. -> [(cc, unit index) or None]. files caches parsed sub2 files."""
    out = [None] * len(lat); by = {}
    for i, cc in enumerate(isos):
        if cc:
            by.setdefault(cc, []).append(i)
    for cc, idx in by.items():
        if cc not in files:
            fn = os.path.join(sub2_dir, cc + ".js")
            files[cc] = load_sub2(fn) if os.path.exists(fn) else None
        D = files[cc]
        if not D:
            continue
        if "_r" not in D:
            D["_r"] = []
            for u in D["u"]:
                rr = [np.asarray(r, dtype=float) for r in u[3]]; a = np.concatenate(rr)
                D["_r"].append((rr, a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()))
        idx = np.array(idx); X = lon[idx]; Y = lat[idx]; got = np.full(len(idx), -1)
        for k, (rr, x0, y0, x1, y1) in enumerate(D["_r"]):
            m = np.nonzero((got < 0) & (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1))[0]
            if not len(m):
                continue
            ins = np.zeros(len(m), dtype=bool)
            for r in rr:
                ins ^= _pip_many(X[m], Y[m], r)
            got[m[ins]] = k
        for j in np.nonzero(got < 0)[0]:
            x, y = float(X[j]), float(Y[j]); kx = max(0.2, math.cos(math.radians(y))); pad = SUB2_NEAR / kx
            best, bk = SUB2_NEAR ** 2, -1
            for k, (rr, x0, y0, x1, y1) in enumerate(D["_r"]):
                if x < x0 - pad or x > x1 + pad or y < y0 - SUB2_NEAR or y > y1 + SUB2_NEAR:
                    continue
                for r in rr:
                    d = _seg_dist2(x, y, r, kx)
                    if d < best:
                        best, bk = d, k
            got[j] = bk
        for j, i in enumerate(idx):
            if got[j] >= 0:
                out[i] = (cc, int(got[j]))
    return out


def write_sub2(path, guesses, gisos, rounds, gen, names):
    """stats_geo2.js: every guess's (and round target's) second-level unit, for the stats page's
    "Second-level" map + list. Units listed once (1-based ids, u[0] = null): [cc, name, first-level
    parent, lon, lat, index in sub2/<cc>.js]. cs: per country [file bytes, unit kind, country name]."""
    sub2_dir = os.path.join(os.path.dirname(os.path.abspath(path)), "sub2")
    if not os.path.isdir(sub2_dir):
        print("no sub2/ folder - second level skipped"); return
    files = {}
    ga = assign_sub2(np.array([g[0] for g in guesses], dtype=float), np.array([g[1] for g in guesses], dtype=float),
                     gisos, sub2_dir, files)
    rr = [r for r in rounds if not r.get("water") and r.get("country")]
    ta = assign_sub2(np.array([r["latitude"] for r in rr], dtype=float), np.array([r["longitude"] for r in rr], dtype=float),
                     [(r.get("country") or "").upper() for r in rr], sub2_dir, files)
    uid = {}; units = [None]

    def id_of(a):
        if a is None:
            return 0
        if a not in uid:
            cc, k = a; u = files[cc]["u"][k]
            uid[a] = len(units); units.append([cc, u[0], u[1], u[2][0], u[2][1], k])
        return uid[a]
    ids = [id_of(a) for a in ga]
    t = {str(int(r["number"])): id_of(a) for r, a in zip(rr, ta) if a}
    w, packed = pack(ids)
    cs = {cc: [os.path.getsize(os.path.join(sub2_dir, cc + ".js")), files[cc].get("kind") or "", names.get(cc, cc)]
          for cc in sorted(set(u[0] for u in units[1:]))}
    out = {"gen": gen, "gN": len(ids), "w": w, "g": packed, "u": units, "t": t, "cs": cs}
    with open(path, "w", encoding="utf-8") as f:
        f.write("window.TPG_GEO2=")
        json.dump(out, f, separators=(",", ":"), ensure_ascii=False)
        f.write(";")
    withc = sum(1 for c in gisos if c and files.get(c))
    print("second level: %d of %d guesses placed (%d in countries that have shapes), %d units lit, %d of %d round targets | wrote %s"
          % (sum(1 for x in ids if x), len(ids), withc, len(units) - 1, len(t), len(rr), path))


def main():
    data_dir, rounds_src, out_js = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(data_dir, exist_ok=True)

    # 1) rounds
    if rounds_src.startswith("http"):
        req = urllib.request.Request(rounds_src, headers={"User-Agent": UA})
        rounds = json.load(urllib.request.urlopen(req, timeout=60))
    else:
        rounds = json.load(open(rounds_src))
    rounds = [r for r in rounds if not r.get("ongoing")]
    print("finalized rounds:", len(rounds))

    # 2) GeoNames admin1 names + 5000+ towns + Natural Earth country borders. One Geocoder
    #    serves the round targets, every guess, and build_world_sub.py's map shapes.
    from build_data import ISO2
    geo = Geocoder(data_dir, ISO2)

    # 3) round target subdivisions (constrained to the round's own country)
    sub, subCc = {}, {}
    resolved = 0
    for r in rounds:
        n = int(r["number"]); iso = (r.get("country") or "").upper()
        if r.get("water") or not iso:
            continue
        name = geo.nearest_admin1(r["latitude"], r["longitude"], iso)
        if name:
            sub[str(n)] = name; subCc[str(n)] = iso; resolved += 1
    print("subdivisions resolved: %d / %d non-water rounds" % (resolved, sum(1 for r in rounds if not r.get("water") and r.get("country"))))

    # 4) country name -> continent
    cont = {}
    for iso, nm in ISO2.items():
        c = CONT.get(iso)
        if c:
            cont[nm] = c

    # 5) per-guess reverse geocode -> subdivision/country index (packed array)
    pj = os.path.join(os.path.dirname(os.path.abspath(out_js)), "points.js")
    out = {"gen": __import__("datetime").datetime.utcnow().strftime("%Y-%m-%d"),
           "cont": cont, "sub": sub, "subCc": subCc}
    try:
        ptxt = open(pj, encoding="utf-8").read()
        TPG = json.loads(ptxt[ptxt.index("=") + 1: ptxt.rindex(";")])
        guesses = TPG["pts"]
        gsubN = [""]; gsubC = [""]; gsub_idx = {("", ""): 0}
        gsubIds = []; gisos = []; name2iso = {v: k for k, v in ISO2.items()}
        cache = {}
        srcN = {"pip": 0, "near": 0, "ocean": 0}
        for g in guesses:
            la, lo = g[0], g[1]
            k = (round(la, 1), round(lo, 1))
            if k in cache:
                sn, sc = cache[k]
            else:
                sn, sc, src = geo.resolve(la, lo)
                cache[k] = (sn, sc); srcN[src] += 1
            sk = (sn, sc)
            si = gsub_idx.get(sk)
            if si is None:
                si = len(gsubN); gsub_idx[sk] = si; gsubN.append(sn); gsubC.append(sc)
            gsubIds.append(si); gisos.append(name2iso.get(sc, ""))

        gsubW, gsub = pack(gsubIds)
        out.update({"gN": len(guesses), "gsubN": gsubN, "gsubC": gsubC, "gsubW": gsubW, "gsub": gsub})
        oc = sum(1 for x in gsubIds if gsubC[x] == "")
        realsub = sum(1 for x in gsubIds if gsubN[x] != "")
        ncountry = len(set(c for c in gsubC if c))
        print("guesses geocoded: %d (ocean/remote %d, %.1f%%), %d distinct coords [borders=%d nearest=%d ocean=%d]"
              % (len(guesses), oc, 100.0 * oc / max(1, len(guesses)), len(cache), srcN["pip"], srcN["near"], srcN["ocean"]))
        print("distinct guess countries: %d | distinct guess subdivisions: %d (w=%d) | guesses with a region: %d" % (ncountry, len(gsubN) - 1, gsubW, realsub))
    except Exception as e:
        import traceback; traceback.print_exc()
        print("guess geocode skipped:", e)

    with open(out_js, "w", encoding="utf-8") as f:
        f.write("window.TPG_GEO=")
        json.dump(out, f, separators=(",", ":"), ensure_ascii=False)
        f.write(";")
    print("wrote", out_js, "cont=%d sub=%d" % (len(cont), len(sub)))

    # 6) second level (counties, districts...) -> stats_geo2.js, using step 5's countries
    try:
        write_sub2(os.path.join(os.path.dirname(os.path.abspath(out_js)), "stats_geo2.js"), guesses, gisos, rounds, out["gen"], ISO2)
    except Exception as e:
        import traceback; traceback.print_exc()
        print("second level skipped:", e)


if __name__ == "__main__":
    main()
