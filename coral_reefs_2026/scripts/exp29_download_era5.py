"""Hourly ERA5 wind, sunlight and air temperature at the four reefs (Open-Meteo archive, UTC). One CSV per reef-year; resumes."""
import os, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/outputs/exp29/era5"
C = {"davies": (-18.8316, 147.6345), "rib": (-18.473, 146.8774), "myrmidon": (-18.2660, 147.3830), "kelso": (-18.4317, 146.9883)}
V = "wind_speed_10m,wind_direction_10m,shortwave_radiation,temperature_2m"
def get(r):
    (la, lo), bad = C[r], 0
    for y in range(1987, 2027):
        f = f"{R}/{r}_{y}.csv"
        if os.path.exists(f): continue
        for k in range(8):
            try:
                q = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, params=dict(latitude=la, longitude=lo, start_date=f"{y}-01-01", end_date=min(f"{y}-12-31", "2026-12-15"), hourly=V, models="era5", wind_speed_unit="ms", timezone="GMT"))
                q.raise_for_status(); j = q.json(); d = pd.DataFrame(j["hourly"]); d["glat"], d["glon"] = j["latitude"], j["longitude"]; d.to_csv(f + ".part", index=False); os.replace(f + ".part", f); time.sleep(1); break
            except Exception as e: print(r, y, k, str(e)[:120], flush=True); time.sleep(65)
        else: bad += 1
    return bad
with ThreadPoolExecutor(4) as ex: print("done, failed files:", sum(ex.map(get, C)))
