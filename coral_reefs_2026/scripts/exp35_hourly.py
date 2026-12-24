"""Full-resolution AIMS readings for the 16 new reefs, saved as hourly means of good readings (qc_flag 1), one file per series and year.
Key is read from ~/.aims_api_key and never printed. Resumes. Development reefs first, locked reefs last."""
import os, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/data/new_reefs/"; H = {"x-api-key": open(os.path.expanduser("~/.aims_api_key")).read().strip()}; U = "https://api.aims.gov.au/data-v2.0/10.25845/5b4eb0f9bb848/data"
LOCK = ["East Cay", "Sand Bank No7", "Tydeman Cay", "Geoffrey Bay", "North Keppel Island", "Pelican Island", "Snapper Island North"]
P = pd.read_csv(O + "depths.csv"); P = P[P.depth.between(.5, 30)]   # blank depths filled by exp35_depths.py
J = sorted({(r.site in LOCK, r.site, r.series, y) for r in P.itertuples() for y in range(int(r.time_coverage_start[:4]), int(r.time_coverage_end[:4]) + 1)})
def get(q):
    for k in range(8):
        try: x = requests.get(U, params=q, headers=H, timeout=120); x.raise_for_status(); return x.json()
        except Exception as e: err = type(e).__name__ + str(getattr(getattr(e, "response", None), "status_code", "")); time.sleep(5 + 10 * k)
    raise RuntimeError(err)
def one(a):
    _, site, s, y = a; f = f"{O}hourly/{s.replace('/', '_').replace(' ', '_')}_{y}.csv"
    if os.path.exists(f): return
    try:
        q, rows = dict(series=s, from_date=f"{y}-01-01", thru_date=f"{y + 1}-01-01", size=5000), []; t = time.time()
        while True:
            j = get(q); v = j["results"]; rows += [(r["data_id"], r["deployment_id"], r["time"], r["qc_val"], r["qc_flag"], r["instrument_type"]) for r in v]
            if len(v) < 5000 or not j.get("cursor"): break
            q["cursor"] = f"{j['cursor']['deployment_id']}!{j['cursor']['date_time']}"
        d = pd.DataFrame(rows, columns=["id", "deployment_id", "time", "T", "flag", "instrument"]); n = len(d); d = d.drop_duplicates("id"); dup = n - len(d); d["time"] = pd.to_datetime(d.time, utc=True, format="ISO8601"); d = d[(d.time < f"{y + 1}-01-01") & (d.time >= f"{y}-01-01")]
        g = d[(d.flag == 1) & d["T"].between(10, 40)].groupby(["deployment_id", d.time.dt.floor("h")])["T"].agg(["mean", "size"]).reset_index(); g.columns = ["deployment_id", "time", "temperature", "n"]; g["site"], g["series"] = site, s
        g.to_csv(f + ".part", index=False); os.replace(f + ".part", f); print(site, s, y, "raw", len(d), "bad", int((d.flag != 1).sum()), "dup", dup, "hours", len(g), "%.0fs" % (time.time() - t), flush=True)
    except Exception as e: print("FAILED", s, y, str(e)[:80], flush=True)
print("jobs", len(J), "expected readings %.1fM" % (P.qc_obs.sum() / 1e6), flush=True)
with ThreadPoolExecutor(6) as ex: list(ex.map(one, J))
print("finished", len([f for f in os.listdir(O + "hourly") if f.endswith("csv")]), "of", len(J), flush=True)
