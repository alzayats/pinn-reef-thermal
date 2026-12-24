"""Data for 16 more AIMS reefs -> data/new_reefs/.  usage: exp35_download.py sat|era5|daily   (each resumes; existing files are kept)"""
import json, os, sys, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/data/new_reefs/"
W = "East Cay,Raine Island,Tydeman Cay,Turner Cay,Sand Bank No7,Lagoon Reef,Havannah Island,Geoffrey Bay,Pandora Reef,One Tree Island,North Keppel Island,John Brewer,Peak Island,Pelican Island,Snapper Island North,Shute and Tancred Islands".split(",")
P = pd.DataFrame(json.load(open(O + "deployments.json"))); P = P[P.site.isin(W) & (P.parameter == "Water Temperature")]; P["key"] = P.site.str.lower().str.replace(" ", "_")
G = P.groupby("key").agg(lat=("lat", "median"), lon=("lon", "median"), a=("time_coverage_start", "min"), b=("time_coverage_end", "max")); G.to_csv(O + "reefs.csv"); assert len(G) == 16
def save(f, txt): open(f + ".part", "w").write(txt); os.replace(f + ".part", f)
def tries(fn, name, n=6, wait=10):
    for k in range(n):
        try: return fn()
        except Exception as e: err = str(e)[:140]; time.sleep(wait)
    print("FAILED", name, err, flush=True)
def sat(a):   # NOAA Pacific Islands mirror of CoralTemp v3.1 + DHW v3.1 (checked identical to the PacIOOS copy used for the first four reefs)
    r, v, y = a; f = f"{O}sat/{r}_{v[:4]}_{y}.csv"; g = G.loc[r]; ds = {"analysed_sst": "CRW_sst_v3_1", "degree_heating_week": "CRW_dhw_v1_0"}[v]
    if os.path.exists(f): return
    i = f"%5B({max(f'{y}-01-01', '1985-03-25')}T12:00:00Z):1:({'last' if y >= 2020 else f'{y+6}-12-31T12:00:00Z'})%5D%5B({g.lat})%5D%5B({g.lon})%5D"
    def go(): q = requests.get(f"https://oceanwatch.pifsc.noaa.gov/erddap/griddap/{ds}.csv?{v}{i}", timeout=180); q.raise_for_status(); save(f, q.text)
    tries(go, f)
def era5(r):
    g = G.loc[r]
    for y in range(int(g.a[:4]) - 1, int(g.b[:4]) + 1):
        f = f"{O}era5/{r}_{y}.csv"
        if os.path.exists(f): continue
        def go():
            q = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params=dict(latitude=g.lat, longitude=g.lon, start_date=f"{y}-01-01", end_date=min(f"{y}-12-31", "2026-12-15"), hourly="wind_speed_10m,wind_direction_10m,shortwave_radiation,temperature_2m", models="era5", wind_speed_unit="ms", timezone="GMT"))
            q.raise_for_status(); j = q.json(); d = pd.DataFrame(j["hourly"]); d["glat"], d["glon"] = j["latitude"], j["longitude"]; save(f, d.to_csv(index=False)); time.sleep(1)
        tries(go, f, 10, 65)
def daily(s):
    f = f"{O}daily/{s.replace('/', '_').replace(' ', '_')}.csv"
    if os.path.exists(f): return
    rows, u, q = [], "https://api.aims.gov.au/data-v2.0/10.25845/5b4eb0f9bb848/data/daily", dict(series=s, size=1000)
    while True:
        def go(): x = requests.get(u, params=q, timeout=90); x.raise_for_status(); return x.json()
        j = tries(go, s)
        if j is None: return
        rows += j["results"]
        if len(j["results"]) < 1000 or not j.get("cursor"): break
        q = dict(series=s, size=1000, cursor=f"{j['cursor']['deployment_id']}!{j['cursor']['date_time']}")
    d = pd.DataFrame(rows); d.to_csv(f + ".part", index=False); os.replace(f + ".part", f); print(s, len(d), "dup", int(d.daily_data_id.duplicated().sum()) if len(d) else 0, flush=True)
if __name__ == "__main__":
    m = sys.argv[1]; J = {"sat": (sat, [(r, v, y) for y in range(1985, 2026, 7) for r in G.index for v in ("analysed_sst", "degree_heating_week")], 4), "era5": (era5, list(G.index), 3), "daily": (daily, sorted(P.series.unique()), 4)}[m]
    with ThreadPoolExecutor(J[2]) as ex: list(ex.map(J[0], J[1]))
    print(m, "finished; files:", len(os.listdir(O + m)), "of jobs", len(J[1]), flush=True)
