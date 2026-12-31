"""NOAA CoralTemp SST and DHW at the six IMOS moorings and two mesophotic logger reefs (PacIOOS copy, identical to the source of exp35) -> data/depth_evidence/sat/"""
import os, time, requests, h5py
from concurrent.futures import ThreadPoolExecutor
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/data/depth_evidence/"; P = {"grdet": (-11.7045, 144.0682), "tijou": (-13.0644, 143.9508)}
for s in "GBRMYR GBRPPS GBRHIN GBRHIS GBROTE GBRCCH".split():
    with h5py.File(f"{D}imos/{s}.nc") as f: P[s] = tuple(float(f.attrs[k].item() if hasattr(f.attrs[k], "item") else f.attrs[k][0]) for k in ("geospatial_lat_min", "geospatial_lon_min"))
def go(a):   # December-April of one summer; short requests because the servers read one global file per day
    r, y, v = a; f = f"{D}sat/{r}_{v}_{y}.csv"
    if os.path.exists(f): return
    i = f"%5B({y-1}-12-01T12:00:00Z):1:({y}-04-30T12:00:00Z)%5D%5B({P[r][0]:.4f})%5D%5B({P[r][1]:.4f})%5D"; U = [f"https://pae-paha.pacioos.hawaii.edu/erddap/griddap/dhw_5km.csv?CRW_{v}{i}", f"https://oceanwatch.pifsc.noaa.gov/erddap/griddap/" + ("CRW_sst_v3_1.csv?analysed_sst" if v == "SST" else "CRW_dhw_v1_0.csv?degree_heating_week") + i]
    for k in range(8):
        try: q = requests.get(U[(k + len(r)) % 2], timeout=170); q.raise_for_status(); open(f, "w").write(q.text); print(r, v, y, "ok", flush=True); return
        except Exception as e: err = str(e)[:120]; time.sleep(10)
    print("FAILED", f, err, flush=True)
J = [(r, y, "SST") for r in ("GBRCCH", "tijou") for y in range(2008 if r == "GBRCCH" else 2013, 2027 if r == "GBRCCH" else 2017)] + [(r, y, "DHW") for r in ("GBRCCH", "tijou") for y in (2016, 2017, 2020, 2024)]
J += [(r, y, "SST") for r in P if r not in ("GBRCCH", "tijou") for y in range(2008, 2027) if not (r == "grdet" and not 2013 <= y <= 2016) and not (r == "GBRHIN" and y > 2013)] + [(r, y, "DHW") for r in P if r not in ("GBRCCH", "tijou") for y in (2016, 2017, 2020, 2024)]
with ThreadPoolExecutor(4) as ex: list(ex.map(go, J))
print("files", len(os.listdir(D + "sat")), "of", len(J))
