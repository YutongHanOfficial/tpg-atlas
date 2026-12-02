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


def point_iso(borders, px, py):
    for iso, bb, polys in borders:
        if px < bb[0] or px > bb[2] or py < bb[1] or py > bb[3]:
            continue
        for rings in polys:
            if _in_ring(px, py, rings[0]) and not any(_in_ring(px, py, h) for h in rings[1:]):
                return iso
    return None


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

    # 2) GeoNames admin1 names
    a1 = dl(GEO + "admin1CodesASCII.txt", os.path.join(data_dir, "admin1CodesASCII.txt"))
    admin1 = {}
    for line in open(a1, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 2:
            admin1[parts[0]] = parts[1]
    print("admin1 entries:", len(admin1))

    # 3) GeoNames cities (carrier of nearest-place admin1)
    czip = dl(GEO + "cities5000.zip", os.path.join(data_dir, "cities5000.zip"))
    lat, lon, cc, a1c = [], [], [], []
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
    lat = np.array(lat); lon = np.array(lon)
    cc = np.array(cc, dtype=object); a1c = np.array(a1c, dtype=object)
    print("cities:", len(lat))
    by_cc = {}
    for i, c in enumerate(cc):
        by_cc.setdefault(c, []).append(i)
    by_cc = {k: np.array(v) for k, v in by_cc.items()}

    def nearest_admin1(tlat, tlon, iso, strict=False):
        idx = by_cc.get(iso)
        if idx is None or len(idx) == 0:
            if strict:
                return ""
            idx = np.arange(len(lat))
        la = np.radians(lat[idx]); lo = np.radians(lon[idx])
        p1 = np.radians(tlat); l1 = np.radians(tlon)
        dla = la - p1; dlo = lo - l1
        h = np.sin(dla/2)**2 + np.cos(p1)*np.cos(la)*np.sin(dlo/2)**2
        j = idx[int(np.argmin(h))]
        return admin1.get("%s.%s" % (cc[j], a1c[j]), "")

    # 3a) round target subdivisions (constrained to the round's own country)
    sub, subCc = {}, {}
    resolved = 0
    for r in rounds:
        n = int(r["number"]); iso = (r.get("country") or "").upper()
        if r.get("water") or not iso:
            continue
        name = nearest_admin1(r["latitude"], r["longitude"], iso)
        if name:
            sub[str(n)] = name; subCc[str(n)] = iso; resolved += 1
    print("subdivisions resolved: %d / %d non-water rounds" % (resolved, sum(1 for r in rounds if not r.get("water") and r.get("country"))))

    # 3b) country borders (point-in-polygon)
    try:
        borders = load_borders(data_dir)
        print("border polygons: %d countries" % len(borders))
    except Exception as e:
        borders = None
        print("borders unavailable, falling back to nearest-city for country:", e)

    # 4) country name -> continent
    from build_data import ISO2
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
        grid = {}
        for ii in range(len(lat)):
            grid.setdefault((int(math.floor(lat[ii])), int(math.floor(lon[ii]))), []).append(ii)

        def block(bl, bo, r):
            c = []
            for a in range(bl - r, bl + r + 1):
                for b in range(bo - r, bo + r + 1):
                    g = grid.get((a, b))
                    if g:
                        c += g
            return c

        def gc_idx(qlat, qlon):
            bl = int(math.floor(qlat)); bo = int(math.floor(qlon))
            for r in range(0, 8):
                if block(bl, bo, r):
                    cand = np.array(block(bl, bo, r + 1))
                    p1 = math.radians(qlat)
                    dla = np.radians(lat[cand] - qlat); dlo = np.radians(lon[cand] - qlon)
                    h = np.sin(dla / 2) ** 2 + math.cos(p1) * np.cos(np.radians(lat[cand])) * np.sin(dlo / 2) ** 2
                    return int(cand[int(np.argmin(h))])
            return None

        def resolve(la, lo):
            """-> (region_name, country_name, source). Border polygon first, then nearest city."""
            iso = point_iso(borders, lo, la) if borders is not None else None
            cn = ISO2.get(iso) if iso else None
            src = "pip" if cn else ""
            if not cn:  # outside every border (open water) or unnamed territory -> nearest place
                j = gc_idx(la, lo)
                if j is not None:
                    iso2 = (cc[j] or "").upper(); cn2 = ISO2.get(iso2)
                    if cn2:
                        iso, cn, src = iso2, cn2, "near"
            if not cn:
                return "", "", "ocean"
            return nearest_admin1(la, lo, iso, strict=True), cn, src

        gsubN = [""]; gsubC = [""]; gsub_idx = {("", ""): 0}
        gsubIds = []
        cache = {}
        srcN = {"pip": 0, "near": 0, "ocean": 0}
        for g in guesses:
            la, lo = g[0], g[1]
            k = (round(la, 1), round(lo, 1))
            if k in cache:
                sn, sc = cache[k]
            else:
                sn, sc, src = resolve(la, lo)
                cache[k] = (sn, sc); srcN[src] += 1
            sk = (sn, sc)
            si = gsub_idx.get(sk)
            if si is None:
                si = len(gsubN); gsub_idx[sk] = si; gsubN.append(sn); gsubC.append(sc)
            gsubIds.append(si)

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


if __name__ == "__main__":
    main()
