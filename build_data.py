#!/usr/bin/env python3
"""
Travel Pics Atlas data builder (runs in CI on a schedule).

Writes, into the current directory:
  points.js  -- window.TPG: every FINALIZED guess (rounds that have ended).
                Rebuilt only when a new round has finalized since last run.
  live.js    -- window.TPG_LIVE: the current ONGOING round's guesses, each flagged
                verified vs pending. Spoiler-safe: guess positions + player only,
                NO answer location / distance (the round is still in progress).

Only the Python standard library. Game 1 = World TPG.
"""
import concurrent.futures as cf
import datetime as dt
import json, math, os, sys, time, urllib.request

BASE = "https://travelpicsgame.com/api/v1"
UA = "Mozilla/5.0 (tpg-atlas-build)"
GAME = 1
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."

ISO2 = {
 "AD":"Andorra","AE":"United Arab Emirates","AF":"Afghanistan","AG":"Antigua and Barbuda","AI":"Anguilla","AL":"Albania","AM":"Armenia","AO":"Angola","AQ":"Antarctica","AR":"Argentina","AS":"American Samoa","AT":"Austria","AU":"Australia","AW":"Aruba","AX":"Aland Islands","AZ":"Azerbaijan","BA":"Bosnia and Herzegovina","BB":"Barbados","BD":"Bangladesh","BE":"Belgium","BF":"Burkina Faso","BG":"Bulgaria","BH":"Bahrain","BI":"Burundi","BJ":"Benin","BL":"Saint Barthelemy","BM":"Bermuda","BN":"Brunei","BO":"Bolivia","BQ":"Bonaire","BR":"Brazil","BS":"Bahamas","BT":"Bhutan","BV":"Bouvet Island","BW":"Botswana","BY":"Belarus","BZ":"Belize","CA":"Canada","CC":"Cocos (Keeling) Islands","CD":"DR Congo","CF":"Central African Republic","CG":"Congo","CH":"Switzerland","CI":"Cote d'Ivoire","CK":"Cook Islands","CL":"Chile","CM":"Cameroon","CN":"China","CO":"Colombia","CR":"Costa Rica","CU":"Cuba","CV":"Cabo Verde","CW":"Curacao","CX":"Christmas Island","CY":"Cyprus","CZ":"Czechia","DE":"Germany","DJ":"Djibouti","DK":"Denmark","DM":"Dominica","DO":"Dominican Republic","DZ":"Algeria","EC":"Ecuador","EE":"Estonia","EG":"Egypt","EH":"Western Sahara","ER":"Eritrea","ES":"Spain","ET":"Ethiopia","FI":"Finland","FJ":"Fiji","FK":"Falkland Islands","FM":"Micronesia","FO":"Faroe Islands","FR":"France","GA":"Gabon","GB":"United Kingdom","GD":"Grenada","GE":"Georgia","GF":"French Guiana","GG":"Guernsey","GH":"Ghana","GI":"Gibraltar","GL":"Greenland","GM":"Gambia","GN":"Guinea","GP":"Guadeloupe","GQ":"Equatorial Guinea","GR":"Greece","GS":"South Georgia","GT":"Guatemala","GU":"Guam","GW":"Guinea-Bissau","GY":"Guyana","HK":"Hong Kong","HM":"Heard Island","HN":"Honduras","HR":"Croatia","HT":"Haiti","HU":"Hungary","ID":"Indonesia","IE":"Ireland","IL":"Israel","IM":"Isle of Man","IN":"India","IO":"British Indian Ocean Territory","IQ":"Iraq","IR":"Iran","IS":"Iceland","IT":"Italy","JE":"Jersey","JM":"Jamaica","JO":"Jordan","JP":"Japan","KE":"Kenya","KG":"Kyrgyzstan","KH":"Cambodia","KI":"Kiribati","KM":"Comoros","KN":"Saint Kitts and Nevis","KP":"North Korea","KR":"South Korea","KW":"Kuwait","KY":"Cayman Islands","KZ":"Kazakhstan","LA":"Laos","LB":"Lebanon","LC":"Saint Lucia","LI":"Liechtenstein","LK":"Sri Lanka","LR":"Liberia","LS":"Lesotho","LT":"Lithuania","LU":"Luxembourg","LV":"Latvia","LY":"Libya","MA":"Morocco","MC":"Monaco","MD":"Moldova","ME":"Montenegro","MF":"Saint Martin","MG":"Madagascar","MH":"Marshall Islands","MK":"North Macedonia","ML":"Mali","MM":"Myanmar","MN":"Mongolia","MO":"Macao","MP":"Northern Mariana Islands","MQ":"Martinique","MR":"Mauritania","MS":"Montserrat","MT":"Malta","MU":"Mauritius","MV":"Maldives","MW":"Malawi","MX":"Mexico","MY":"Malaysia","MZ":"Mozambique","NA":"Namibia","NC":"New Caledonia","NE":"Niger","NF":"Norfolk Island","NG":"Nigeria","NI":"Nicaragua","NL":"Netherlands","NO":"Norway","NP":"Nepal","NR":"Nauru","NU":"Niue","NZ":"New Zealand","OM":"Oman","PA":"Panama","PE":"Peru","PF":"French Polynesia","PG":"Papua New Guinea","PH":"Philippines","PK":"Pakistan","PL":"Poland","PM":"Saint Pierre and Miquelon","PN":"Pitcairn","PR":"Puerto Rico","PS":"Palestine","PT":"Portugal","PW":"Palau","PY":"Paraguay","QA":"Qatar","RE":"Reunion","RO":"Romania","RS":"Serbia","RU":"Russia","RW":"Rwanda","SA":"Saudi Arabia","SB":"Solomon Islands","SC":"Seychelles","SD":"Sudan","SE":"Sweden","SG":"Singapore","SH":"Saint Helena","SI":"Slovenia","SJ":"Svalbard and Jan Mayen","SK":"Slovakia","SL":"Sierra Leone","SM":"San Marino","SN":"Senegal","SO":"Somalia","SR":"Suriname","SS":"South Sudan","ST":"Sao Tome and Principe","SV":"El Salvador","SX":"Sint Maarten","SY":"Syria","SZ":"Eswatini","TC":"Turks and Caicos Islands","TD":"Chad","TF":"French Southern Territories","TG":"Togo","TH":"Thailand","TJ":"Tajikistan","TK":"Tokelau","TL":"Timor-Leste","TM":"Turkmenistan","TN":"Tunisia","TO":"Tonga","TR":"Turkey","TT":"Trinidad and Tobago","TV":"Tuvalu","TW":"Taiwan","TZ":"Tanzania","UA":"Ukraine","UG":"Uganda","UM":"U.S. Minor Outlying Islands","US":"United States","UY":"Uruguay","UZ":"Uzbekistan","VA":"Vatican City","VC":"Saint Vincent and the Grenadines","VE":"Venezuela","VG":"British Virgin Islands","VI":"U.S. Virgin Islands","VN":"Vietnam","VU":"Vanuatu","WF":"Wallis and Futuna","WS":"Samoa","XK":"Kosovo","YE":"Yemen","YT":"Mayotte","ZA":"South Africa","ZM":"Zambia","ZW":"Zimbabwe",
}

def get(url, retries=4):
    last = None
    for a in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa
            last = e; time.sleep(1 + a * 1.5)
    raise RuntimeError("failed %s: %s" % (url, last))

def hav(a, b, c, d):
    R = 6371.0088; p1 = math.radians(a); p2 = math.radians(c)
    x = math.sin(math.radians(c - a) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(x)))

def dumpjs(var, obj, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(var + "="); json.dump(obj, f, separators=(",", ":"), ensure_ascii=False); f.write(";")

def write_ver():
    """Tiny version file (content hashes) for cache-busting the big data scripts.
    Loaded uncached (ver.js?cb=Date.now()); points.js/live.js then load as ?v=<hash>,
    so browsers re-fetch them the instant content changes, and cache them otherwise."""
    import hashlib
    def h(fn):
        try: return hashlib.md5(open(os.path.join(HERE, fn), "rb").read()).hexdigest()[:10]
        except Exception: return "0"
    pv, lv = h("points.js"), h("live.js")
    with open(os.path.join(HERE, "ver.js"), "w", encoding="utf-8") as f:
        f.write('window.__pv="%s";window.__lv="%s";' % (pv, lv))
    print("ver.js: pv=%s lv=%s" % (pv, lv))

def baked_max():
    p = os.path.join(HERE, "points.js")
    if not os.path.exists(p): return 0
    try:
        txt = open(p, encoding="utf-8").read()
        obj = json.loads(txt[txt.index("=") + 1: txt.rindex(";")])
        return max((r[4] for r in obj.get("pts", [])), default=0)
    except Exception:
        return 0

def round_num(r):  # supports {'number':..} or similar
    return int(r["number"])

def build_points(rounds, players, finalized_max):
    cname = {}  # discord_id -> name already resolved below
    rmeta = {round_num(r): r for r in rounds}
    want = [n for n in range(1, finalized_max + 1) if n in rmeta and not rmeta[n]["ongoing"]]
    subs = {}
    def fetch(n): return n, get("%s/submissions/game/%d/round/%d" % (BASE, GAME, n))
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for n, data in ex.map(fetch, want): subs[n] = data
    countries = [ "Water / open sea" ] + sorted({ISO2.get((rmeta[n].get("country") or "").upper(), "") for n in want if rmeta[n].get("country")} - {""})
    cidx = {name: i for i, name in enumerate(countries)}
    pl, pidx = [], {}
    for did, nm in players.items():
        pass
    def pget(did):
        if did not in pidx:
            pidx[did] = len(pl); pl.append(players.get(did, did))
        return pidx[did]
    pts, truth, roundN = [], [], [0] * (finalized_max + 1)
    for n in want:
        r = rmeta[n]; tlat, tlon = r["latitude"], r["longitude"]
        iso = (r.get("country") or "").upper(); ci = cidx.get(ISO2.get(iso, ""), 0)
        rows = subs.get(n, []); roundN[n] = len(rows)
        ds = []
        for s in rows:
            try: ds.append((s, hav(tlat, tlon, s["latitude"], s["longitude"])))
            except Exception: ds.append((s, None))
        valid = [d for _, d in ds if d is not None]
        for s, d in ds:
            rank = (1 + sum(1 for x in valid if x < d)) if d is not None else 0
            pts.append([s["latitude"], s["longitude"], int(r["season"]), int(round(d)) if d is not None else -1, n, pget(str(s["discord_id"])), ci, rank])
        truth.append([tlat, tlon, n, int(r["season"]), ci, 1 if r.get("water") else 0])
    meta = {"generated": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ"), "nSub": len(pts), "nRounds": len(want), "nPlayers": len(pl), "seasons": sorted({p[2] for p in pts}), "maxDist": max((p[3] for p in pts), default=0)}
    dumpjs("window.TPG", {"meta": meta, "countries": countries, "players": pl, "roundN": roundN, "pts": pts, "truth": truth}, os.path.join(HERE, "points.js"))
    print("points.js rebuilt: %d guesses, %d rounds" % (len(pts), len(want)))

def build_live(rounds, players):
    ongoing = [r for r in rounds if r["ongoing"]]
    if not ongoing:
        dumpjs("window.TPG_LIVE", {"round": None, "guesses": []}, os.path.join(HERE, "live.js")); print("live.js: no ongoing round"); return
    cur = max(ongoing, key=round_num); rn = round_num(cur)
    tlat, tlon = cur["latitude"], cur["longitude"]
    iso = (cur.get("country") or "").upper(); cname = ISO2.get(iso, "")
    guesses = []
    def add(lat, lon, pend, name):
        if lat is None or lon is None: return
        try: d = int(round(hav(tlat, tlon, lat, lon)))
        except Exception: d = -1
        guesses.append([lat, lon, pend, name, d])
    try:
        for s in get("%s/submissions/game/%d/round/%d" % (BASE, GAME, rn)):
            add(s.get("latitude"), s.get("longitude"), 0, players.get(str(s["discord_id"]), "Unknown"))
    except Exception as e:
        print("verified fetch failed:", e)
    try:
        for s in get("%s/pending/%d" % (BASE, GAME)):
            add(s.get("latitude"), s.get("longitude"), 1, players.get(str(s.get("player")), "Unknown"))
    except Exception as e:
        print("pending fetch failed:", e)
    valid = sorted(g[4] for g in guesses if g[4] >= 0)
    for g in guesses:
        g.append((1 + sum(1 for x in valid if x < g[4])) if g[4] >= 0 else 0)  # provisional rank by distance
    nv = sum(1 for g in guesses if g[2] == 0); npd = len(guesses) - nv
    dumpjs("window.TPG_LIVE", {"round": rn, "season": int(cur["season"]), "countryIso": iso, "country": cname,
        "lat": tlat, "lon": tlon, "water": 1 if cur.get("water") else 0,
        "generated": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ"), "nVerified": nv, "nPending": npd, "guesses": guesses}, os.path.join(HERE, "live.js"))
    print("live.js: round %d (%s), %d verified + %d pending" % (rn, cname or iso, nv, npd))

def main():
    rounds = get("%s/rounds/%d" % (BASE, GAME))
    players = {str(p["discord_id"]): (p.get("name") or p.get("username") or str(p["discord_id"])) for p in get("%s/players" % BASE)}
    finalized_max = max((round_num(r) for r in rounds if not r["ongoing"]), default=0)
    bm = baked_max()
    print("API finalized max: %d, baked max: %d" % (finalized_max, bm))
    if finalized_max > bm or "--force" in sys.argv:
        build_points(rounds, players, finalized_max)
    else:
        print("points.js up to date (no newly finalized round)")
    build_live(rounds, players)
    write_ver()

if __name__ == "__main__":
    main()
