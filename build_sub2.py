#!/usr/bin/env python3
"""Build sub2/<CC>.js: SECOND-level subdivision shapes (counties, districts, provinces...) for
the stats page's "Second-level" map, one file per country, from geoBoundaries (gbOpen, open
licences; per-country sources and licences are written to sub2/SOURCES.md).

Which level counts as "second": the first geoBoundaries level (ADM1..ADM4) that is clearly
finer than the first-level regions this site already uses (GeoNames admin1 = world_sub.js):
at least 2.5x as many units, else at least 1.5x. That gives US counties (ADM2), French
departements (ADM2), Italian provinces (ADM3 - geoBoundaries' ITA ADM2 is the 20 regions),
German Kreise (ADM3), Irish counties (ADM1 - our first level is the 4 provinces). A country
with no finer level (UAE, Malta...) gets no file.

Each unit: name, its first-level parent (the world_sub.js region holding its interior point,
named like the "where guesses land" list), interior point, simplified outline. gen_geo.py (CI)
puts every guess in one of these same shapes (stats_geo2.js), so the map and the list agree.
Static: rebuild only when the source or the level rule changes, then bump SUB2V in stats.html.

Usage: python3 build_sub2.py <data_dir> <world_sub.js> <out_dir>
"""
import difflib, json, math, os, re, sys, unicodedata, urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_geo import Geocoder, dl   # noqa: E402
from build_world_sub import clean_ring, dp_simplify, interior_point, load_obj   # noqa: E402

API = "https://www.geoboundaries.org/api/current/gbOpen/ALL/%s/"
UA = "tpg-atlas-build"
LEVELS = ("ADM1", "ADM2", "ADM3", "ADM4")
MAX_UNITS = 8000
# GeoNames territories Natural Earth has no separate admin-0 for
ISO3_EXTRA = {"GUF": "GF", "GLP": "GP", "MTQ": "MQ", "REU": "RE", "MYT": "YT", "BES": "BQ", "SJM": "SJ", "XKX": "XK"}


# ---- unit names: a few sources need tidying ----
FULL_NAMES = {   # cut off at 30 characters in the source
    "West Coast--Northern Peninsul*": "West Coast--Northern Peninsula--Labrador",
    "South Coast--Burin Peninsula *": "South Coast--Burin Peninsula",
    "Notre Dame--Central Bonavista*": "Notre Dame--Central Bonavista Bay",
    "Banff--Jasper--Rocky Mountain*": "Banff--Jasper--Rocky Mountain House",
    "Athabasca--Grande Prairie--Pe*": "Athabasca--Grande Prairie--Peace River",
    "Distrito Especial, Industrial Y Portuario De Barr*": "Barranquilla",
}
# geoBoundaries' Slovak district names lost their accented letters ("Kolice" for Kosice, "Ronnava" for
# Roznava): each is matched to the closest official name, every official name used once
OFFICIAL = {"SK": ("District of ", [
    "Bratislava I", "Bratislava II", "Bratislava III", "Bratislava IV", "Bratislava V", "Malacky", "Pezinok", "Senec",
    "Dunajská Streda", "Galanta", "Hlohovec", "Piešťany", "Senica", "Skalica", "Trnava",
    "Bánovce nad Bebravou", "Ilava", "Myjava", "Nové Mesto nad Váhom", "Partizánske", "Považská Bystrica", "Prievidza", "Púchov", "Trenčín",
    "Komárno", "Levice", "Nitra", "Nové Zámky", "Šaľa", "Topoľčany", "Zlaté Moravce",
    "Bytča", "Čadca", "Dolný Kubín", "Kysucké Nové Mesto", "Liptovský Mikuláš", "Martin", "Námestovo", "Ružomberok", "Turčianske Teplice", "Tvrdošín", "Žilina",
    "Banská Bystrica", "Banská Štiavnica", "Brezno", "Detva", "Krupina", "Lučenec", "Poltár", "Revúca", "Rimavská Sobota", "Veľký Krtíš", "Zvolen", "Žarnovica", "Žiar nad Hronom",
    "Bardejov", "Humenné", "Kežmarok", "Levoča", "Medzilaborce", "Poprad", "Prešov", "Sabinov", "Snina", "Stará Ľubovňa", "Stropkov", "Svidník", "Vranov nad Topľou",
    "Gelnica", "Košice I", "Košice II", "Košice III", "Košice IV", "Košice-okolie", "Michalovce", "Rožňava", "Sobrance", "Spišská Nová Ves", "Trebišov"])}
PLACEHOLDER = re.compile(r"^(\?+|null|none|n/?a|data not available|unknown|-+)$", re.I)
LOWER_WORDS = {"de", "din", "lui", "la", "pe", "cu", "si", "şi", "și", "în", "sub", "del", "of", "and", "the"}


def fold(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower()


def match_official(names, prefix, official):
    """source name -> prefix + the most similar official name (greedy, best pairs first, one-to-one)."""
    src = [(n[len(prefix):] if n.startswith(prefix) else n).rstrip("* ").replace(" - ", "-") for n in names]
    pairs = sorted(((difflib.SequenceMatcher(None, fold(s), fold(o)).ratio(), i, j)
                    for i, s in enumerate(src) for j, o in enumerate(official)), reverse=True)
    out = {}; used = set()
    for r, i, j in pairs:
        if names[i] in out or j in used:
            continue
        out[names[i]] = prefix + official[j]; used.add(j)
    return out


def clean_name(nm, cc):
    nm = " ".join((nm or "").replace("_", " ").split())
    if any(ch in nm for ch in "ÃÂÅÄ"):   # UTF-8 that was read as Windows-1252 ("AdzopÃ©" -> "Adzopé")
        for enc in ("cp1252", "latin-1"):
            try:
                nm = nm.encode(enc).decode("utf-8"); break
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
    nm = FULL_NAMES.get(nm, nm)
    if not nm or PLACEHOLDER.match(nm):
        return "Unnamed area"
    if cc == "CA" and " / " in nm:   # bilingual "English / French", often cut off: keep the English
        nm = nm.split(" / ")[0]
    nm = nm.replace("--", "–")
    if nm.endswith("*"):
        nm = nm.rstrip("* ") + "…"
    if re.fullmatch(r"\d+(-\d+)?", nm):   # Qatar's numbered zones
        nm = "Zone " + nm
    letters = [c for c in nm if c.isalpha()]
    if len(letters) > 3 and all(c.isupper() for c in letters):   # ALL CAPS -> Title Case
        nm = " ".join(w.lower() if i and w.lower() in LOWER_WORDS else "-".join(p[:1].upper() + p[1:].lower() for p in w.split("-"))
                      for i, w in enumerate(nm.split(" ")))
    m = re.fullmatch(r"(.+), (La|Las|El|Los|Les|Illes|A|As|O|Os)", nm)   # "Palmas, Las" -> "Las Palmas"
    if m:
        nm = m.group(2) + " " + m.group(1)
    m = re.fullmatch(r"(.+), ([AaEe]l-)", nm)   # "Qantara Gharb, al-" -> "al-Qantara Gharb"
    if m:
        nm = m.group(2) + m.group(1)
    return nm


def name_from_towns(geo, cc, polys, ix, iy):
    """A unit the source left unnamed: called after the biggest 5000+ town inside it (else the nearest)."""
    idx = geo.by_cc.get(cc)
    if idx is None or not len(idx):
        return "Unnamed area"
    rings = [r for p in polys for r in p]; a = np.concatenate(rings)
    box = idx[(geo.lon[idx] >= a[:, 0].min()) & (geo.lon[idx] <= a[:, 0].max()) & (geo.lat[idx] >= a[:, 1].min()) & (geo.lat[idx] <= a[:, 1].max())]
    inside = [j for j in box if pip_rings(geo.lon[j], geo.lat[j], rings)]
    if inside:
        return "Area around " + geo.name[max(inside, key=lambda j: geo.pop[j])]
    return "Area near " + geo.name[geo._nearest(idx, iy, ix)]


def get_json(url, dest):
    if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        with open(dest, "wb") as f:
            f.write(data)
    return json.load(open(dest, encoding="utf-8"))


def pip_rings(x, y, rings):
    """Even-odd over all rings (outer + holes, like the page's pipRings)."""
    inside = False
    for r in rings:
        x1 = r[:, 0]; y1 = r[:, 1]; x2 = np.roll(x1, -1); y2 = np.roll(y1, -1)
        m = (y1 > y) != (y2 > y)
        xs = x1[m] + (y - y1[m]) * (x2[m] - x1[m]) / (y2[m] - y1[m])
        if np.count_nonzero(x < xs) & 1:
            inside = not inside
    return inside


def main():
    data_dir, world_sub, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(data_dir, exist_ok=True); os.makedirs(out_dir, exist_ok=True)
    from build_data import ISO2

    # ---- ISO3 -> ISO2 (geoBoundaries names files by ISO3) from Natural Earth's own codes ----
    ne = json.load(open(dl("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson",
                           os.path.join(data_dir, "ne_50m_admin_0_countries.geojson")), encoding="utf-8"))
    iso3to2 = dict(ISO3_EXTRA)
    for ft in ne["features"]:
        p = ft["properties"]; a2 = ""
        for k in ("ISO_A2_EH", "ISO_A2"):
            v = (p.get(k) or "").strip().upper()
            if v and v != "-99":
                a2 = v; break
        if not a2:
            continue
        for k in ("ISO_A3_EH", "ISO_A3", "ADM0_A3", "GU_A3", "SU_A3", "BRK_A3"):
            v = (p.get(k) or "").strip().upper()
            if v and v != "-99":
                iso3to2.setdefault(v, a2)

    meta = {L: {m["boundaryISO"]: m for m in get_json(API % L, os.path.join(data_dir, "gb_%s_meta.json" % L.lower()))} for L in LEVELS}
    ours = Counter(r["cc"] for r in load_obj(world_sub)["r"])

    # ---- pick each country's second level ----
    picks = {}; skipped = []
    for iso3 in sorted(set().union(*[set(meta[L]) for L in LEVELS])):
        cc = iso3to2.get(iso3)
        if not cc or cc not in ISO2:
            skipped.append(iso3); continue
        lv = [(L, int(meta[L][iso3]["admUnitCount"] or 0)) for L in LEVELS
              if iso3 in meta[L] and not (meta[L][iso3].get("boundaryLicense") or "").startswith("Other")]
        base = max(1, ours.get(cc, 0))
        pick = next((L for L, n in lv if n >= 2.5 * base and n <= MAX_UNITS), None) or \
            next((L for L, n in lv if n >= 1.5 * base and n <= MAX_UNITS), None)
        if pick:
            picks[cc] = (iso3, pick, meta[pick][iso3])
    print("countries with a second level: %d | geoBoundaries codes not in this site's country list: %s" % (len(picks), skipped))
    print("levels used:", dict(Counter(p[1] for p in picks.values())))

    # ---- download (parallel, cached) ----
    def fetch(cc):
        iso3, L, m = picks[cc]
        dest = os.path.join(data_dir, "gb_%s_%s_simplified.geojson" % (iso3, L))
        try:
            return cc, get_json(m["simplifiedGeometryGeoJSON"], dest)
        except Exception as e:
            print("  download failed %s %s: %s" % (iso3, L, e)); return cc, None
    with ThreadPoolExecutor(8) as ex:
        gj = dict(ex.map(fetch, sorted(picks)))

    # ---- first-level parents: our world_sub.js regions, else the Geocoder's nearest-town rule ----
    regions = {}
    for r in load_obj(world_sub)["r"]:
        rg = [np.asarray(x, dtype=float) for x in r["g"]]; a = np.concatenate(rg)
        regions.setdefault(r["cc"], []).append((r["nm"], rg, (a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max())))
    geo = Geocoder(data_dir, ISO2)

    sources = []; tot_units = 0; tot_bytes = 0; fallback = 0; renamed = []
    for cc in sorted(picks):
        if not gj.get(cc):
            continue
        iso3, L, m = picks[cc]
        units = []
        fixed = {}
        if cc in OFFICIAL:
            raw = [((ft.get("properties") or {}).get("shapeName") or "").strip() for ft in gj[cc].get("features", [])]
            fixed = match_official(raw, *OFFICIAL[cc])
            print("  %s names matched to the official list: %s" % (cc, "; ".join("%s -> %s" % kv for kv in sorted(fixed.items()))))
        for ft in gj[cc].get("features", []):
            geom = ft.get("geometry") or {}; t = geom.get("type"); cs = geom.get("coordinates")
            raw = [cs] if t == "Polygon" else (cs if t == "MultiPolygon" else [])
            polys = []
            for poly in raw:
                rr = [np.asarray(r, dtype=float)[:, :2] for r in poly if len(r) >= 4]
                if rr:
                    polys.append(rr)
            if not polys:
                continue
            nm = ((ft.get("properties") or {}).get("shapeName") or "").strip()
            nm = fixed.get(nm) or clean_name(nm, cc)
            allp = np.concatenate([p[0] for p in polys])
            ext = max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1]))
            eps = min(0.02, max(0.0015, ext / 50.0))
            g = []
            for p in polys:
                for r in p:
                    c = clean_ring(r)
                    if c:
                        s = dp_simplify(c, eps)
                        if len(s) >= 4:
                            g.append(s)
            if not g:   # too small to survive simplification: keep its largest ring as is
                big = max((clean_ring(r) for p in polys for r in p), key=lambda c: len(c or []))
                g = [dp_simplify(big, 0.0)] if big else []
            if not g:
                continue
            ix, iy = interior_point(polys)
            if nm == "Unnamed area":
                nm = name_from_towns(geo, cc, polys, ix, iy); renamed.append("%s %s" % (cc, nm))
            par = ""
            for rn, rg, bb in regions.get(cc, ()):
                if bb[0] <= ix <= bb[2] and bb[1] <= iy <= bb[3] and pip_rings(ix, iy, rg):
                    par = rn; break
            if not par and regions.get(cc):
                par = geo.nearest_admin1(iy, ix, cc, strict=True); fallback += 1
            units.append([nm, par, [round(ix, 3), round(iy, 3)], g])
        units.sort(key=lambda u: (u[1], u[0]))
        out = {"cc": cc, "lv": L, "kind": m.get("boundaryCanonical") or "", "u": units}
        fn = os.path.join(out_dir, cc + ".js")
        with open(fn, "w", encoding="utf-8") as f:
            f.write("TPG_SUB2(")
            json.dump(out, f, separators=(",", ":"), ensure_ascii=False)
            f.write(");")
        tot_units += len(units); tot_bytes += os.path.getsize(fn)
        sources.append("| %s | %s | %s (%s) | %d | %s | %s |" % (ISO2[cc], cc, L, m.get("boundaryCanonical") or "-", len(units),
                       (m.get("boundarySource") or "").replace("|", "/"), m.get("boundaryLicense") or ""))
    with open(os.path.join(out_dir, "SOURCES.md"), "w", encoding="utf-8") as f:
        f.write("# Second-level boundaries\n\nFrom [geoBoundaries](https://www.geoboundaries.org) (gbOpen): Runfola, D. et al. (2020) "
                "geoBoundaries: A global database of political administrative boundaries. PLoS ONE 15(4): e0231866. "
                "Simplified by build_sub2.py. Each country's file is derived from the source below and is shared under that "
                "source's licence.\n\n| Country | Code | Level | Units | Source | Licence |\n|---|---|---|---|---|---|\n")
        f.write("\n".join(sources) + "\n")
    print("unnamed in the source, named by towns: %d (%s)" % (len(renamed), "; ".join(renamed[:12])))
    print("wrote %d country files, %d units, %.1f MB (parents by nearest town: %d)" % (len(sources), tot_units, tot_bytes / 1e6, fallback))


if __name__ == "__main__":
    main()
