"""NOAA CoralTemp temperature by month at the satellite pixels of Great Detached and Tijou reefs, November 2012 to May 2016, and HotSpot for March 2016 (gives the maximum monthly mean) -> data/depth_evidence/bongaerts/sat/"""
import os, time, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
D = "data/depth_evidence/bongaerts/sat/"; os.makedirs(D, exist_ok=True); P = dict(grdet=(-11.7045, 144.068), tijou=(-13.0644, 143.951))
def go(a):
    k, m, v = a; f = f"{D}p_{k}_{m}_{v}.csv"; p = pd.Period(m)
    if os.path.exists(f): return
    u = f"https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km.csv?CRW_{v}%5B({p.start_time:%Y-%m-%d}T12:00:00Z):1:({p.end_time:%Y-%m-%d}T12:00:00Z)%5D" + "".join(f"%5B({x}):1:({x})%5D" for x in P[k])
    for _ in range(5):
        try: q = requests.get(u, timeout=60); q.raise_for_status(); open(f, "w").write(q.text); return
        except Exception as e: err = str(e)[:120]; time.sleep(5)
    print("FAILED", f, err)
with ThreadPoolExecutor(4) as ex: list(ex.map(go, [(k, str(m), "SST") for k in P for m in pd.period_range("2012-11", "2016-05", freq="M")] + [(k, "2016-03", "HOTSPOT") for k in P]))
print("files", len(os.listdir(D)))
