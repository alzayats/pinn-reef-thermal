"""Full CRW v3.1 daily record (SST, HotSpot, DHW) for the 5-km cell nearest each reef. One CSV per reef and 5-yr block."""
import os, sys, time, requests
from concurrent.futures import ThreadPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = R + "/data/crw_full/"
C = {"davies_reef": (-18.8316, 147.6345), "rib_reef": (-18.473, 146.8774), "myrmidon_reef": (-18.2660, 147.3830), "kelso_reef": (-18.4317, 146.9883)}
B = [(f"{y}-01-01" if y > 1985 else "1985-04-01", f"{y+4}-12-31" if y < 2025 else "last") for y in range(1985, 2026, 5)]
def get(a):   # PacIOOS copy of dhw_5km, reached through upwell.pfeg (redirects)
    reef, y = a; la, lo = C[reef]; out = f"{D}all_{reef}_{y}.csv"
    if os.path.exists(out): return out, "cached"
    i = f"%5B({y if y > 1985 else '1985-04'}{'-01-01' if y > 1985 else '-01'}T12:00:00Z):1:({'last' if y == 2026 else f'{y}-12-31T12:00:00Z'})%5D%5B({la})%5D%5B({lo})%5D"
    url = "https://upwell.pfeg.noaa.gov/erddap/griddap/dhw_5km.csv?" + ",".join(v + i for v in ("CRW_SST", "CRW_HOTSPOT", "CRW_DHW"))
    err = ""
    for k in range(4):
        try:
            r = requests.get(url, timeout=120); r.raise_for_status()
            open(out + ".part", "w").write(r.text); os.rename(out + ".part", out); return out, r.text.count("\n") - 2
        except Exception as e: err = str(e)[:120]; time.sleep(5)
    return out, "FAILED " + err
with ThreadPoolExecutor(4) as p:
    for o, n in p.map(get, [(r, y) for y in range(2026, 1984, -1) for r in C]): print(os.path.basename(o), n, flush=True)
