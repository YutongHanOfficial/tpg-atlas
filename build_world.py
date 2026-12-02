#!/usr/bin/env python3
"""One-time build of world.js (window.TPG_WORLD) for the stats page map.

Downloads Natural Earth 110m admin-0 countries (GeoJSON), joins each feature to
the game's own country names (build_data.ISO2) by ISO code, simplifies the
geometry (2 dp, de-duped, Antarctica dropped), and writes a compact country
outline set the stats page renders as an equirectangular SVG choropleth.

Country borders are static, so this runs once and world.js is committed — it is
NOT part of the 30-min CI (unlike stats_geo.js).

Usage: python3 build_world.py <data_dir> <out_js>
"""
import json, os, sys, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

SRC = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"
UA = "tpg-atlas-build"


def norm(s):
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def main():
    data_dir, out_js = sys.argv[1], sys.argv[2]
    os.makedirs(data_dir, exist_ok=True)
    raw = os.path.join(data_dir, "ne_110m_admin_0_countries.geojson")
    if not (os.path.exists(raw) and os.path.getsize(raw) > 0):
        req = urllib.request.Request(SRC, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            open(raw, "wb").write(r.read())
    gj = json.load(open(raw, encoding="utf-8"))

    from build_data import ISO2
    name_by_norm = {norm(v): v for v in ISO2.values()}
    # a few Natural Earth name spellings that differ from build_data's
    ALIAS = {
        "unitedstatesofamerica": "United States", "democraticrepublicofthecongo": "DR Congo",
        "republicofthecongo": "Congo", "czechrepublic": "Czechia", "russianfederation": "Russia",
        "republicofserbia": "Serbia", "unitedrepublicoftanzania": "Tanzania", "thebahamas": "Bahamas",
        "eswatini": "Eswatini", "macedonia": "North Macedonia", "northmacedonia": "North Macedonia",
        "ivorycoast": "Cote d'Ivoire", "cotedivoire": "Cote d'Ivoire", "guineabissau": "Guinea-Bissau",
        "easttimor": "Timor-Leste", "timorleste": "Timor-Leste", "myanmar": "Myanmar",
        "southkorea": "South Korea", "northkorea": "North Korea", "laos": "Laos",
        "brunei": "Brunei", "syria": "Syria", "iran": "Iran", "vietnam": "Vietnam",
        "westernsahara": "Western Sahara", "falklandislands": "Falkland Islands",
        "capeverde": "Cabo Verde", "swaziland": "Eswatini", "bolivia": "Bolivia",
        "venezuela": "Venezuela", "tanzania": "Tanzania", "moldova": "Moldova",
        "kosovo": "Kosovo", "somaliland": "Somalia", "northerncyprus": "Cyprus",
    }

    def match(props):
        # Real ISO fields ONLY — WB_A2/POSTAL are not ISO codes and collide with
        # unrelated countries (Somaliland POSTAL "SL"=Sierra Leone, N.Cyprus
        # "CN"=China). De-facto states with no ISO fall to the name/ALIAS pass below.
        for k in ("ISO_A2_EH", "ISO_A2"):
            v = (props.get(k) or "").strip().upper()
            if v and v != "-99" and v in ISO2:
                return ISO2[v], v
        for k in ("ADMIN", "NAME_LONG", "NAME", "SOVEREIGNT", "BRK_NAME", "GEOUNIT"):
            nm = props.get(k)
            if not nm:
                continue
            n = norm(nm)
            if n in name_by_norm:
                return name_by_norm[n], ""
            if n in ALIAS:
                return ALIAS[n], ""
        return None, ""

    def simplify_ring(ring):
        out = []
        for lon, lat in ring:
            x = round(lon, 2); y = round(lat, 2)
            if out and out[-1][0] == x and out[-1][1] == y:
                continue
            out.append([x, y])
        if len(out) > 1 and out[0] == out[-1]:
            out.pop()
        return out if len(out) >= 4 else None

    def polys_of(geom):
        t = geom.get("type"); cs = geom.get("coordinates")
        return list([cs] if t == "Polygon" else (cs if t == "MultiPolygon" else []))

    def rings_of(polys):
        out = []
        for poly in polys:
            for ring in poly:
                r = simplify_ring(ring)
                if r:
                    out.append(r)
        return out

    feats = []
    for ft in gj["features"]:
        props = ft.get("properties", {})
        nm, iso = match(props)
        if (props.get("ISO_A3") or props.get("ADM0_A3") or "").upper() == "ATA" or nm == "Antarctica":
            continue  # drop Antarctica
        feats.append((nm, iso, props, polys_of(ft.get("geometry") or {})))
    # Crimea -> Ukraine: the same piece gen_geo.py moves in the border lookup behind every guess
    from gen_geo import MOVE_PIECES, take_piece
    for src, dst, pt, box in MOVE_PIECES:
        s = [f for f in feats if f[1] == src]; d = [f for f in feats if f[1] == dst]
        piece = take_piece(s[0][3], pt, box) if (s and d) else None
        if piece is not None:
            d[0][3].append(piece)
        print("moved the %s piece at %s to %s: %s" % (src, pt, dst, piece is not None))

    countries, matched, unmatched = [], 0, []
    for nm, iso, props, polys in feats:
        rings = rings_of(polys)
        if not rings:
            continue
        rec = {"g": rings}
        if nm:
            rec["nm"] = nm
            if iso:
                rec["iso"] = iso
            matched += 1
        else:
            label = props.get("ADMIN") or props.get("NAME") or ""
            if label:
                rec["lb"] = label
            unmatched.append(label or "?")
        countries.append(rec)

    out = {"gen": __import__("datetime").datetime.utcnow().strftime("%Y-%m-%d"), "c": countries}
    with open(out_js, "w", encoding="utf-8") as f:
        f.write("window.TPG_WORLD=")
        json.dump(out, f, separators=(",", ":"), ensure_ascii=False)
        f.write(";")
    npts = sum(len(r) for c in countries for r in c["g"])
    print("features: %d (matched to a game country: %d), rings pts: %d" % (len(countries), matched, npts))
    print("unmatched (drawn gray, never lit):", ", ".join(sorted(set(unmatched))[:40]))
    print("wrote", out_js, os.path.getsize(out_js), "bytes")


if __name__ == "__main__":
    main()
