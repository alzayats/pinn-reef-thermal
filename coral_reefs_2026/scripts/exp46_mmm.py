"""NOAA CRW v3.1 maximum monthly mean at the mooring pixels and, as a check, at the 20 study reefs; reads only the needed blocks of NOAA's climatology file."""
import io, h5py, numpy as np, pandas as pd, requests
U = "https://www.star.nesdis.noaa.gov/pub/socd/mecb/crw/data/5km/v3.1_op/climatology/nc/ct5km_climatology_v3.1.nc"; S = requests.Session(); B = 1 << 18
class Web(io.RawIOBase):
    def __init__(s): s.n = int(S.head(U).headers["Content-Length"]); s.p = 0; s.c = {}
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = [0, s.p, s.n][w] + o; return s.p
    def readinto(s, b):
        n = min(len(b), s.n - s.p); a, z = s.p // B, (s.p + n - 1) // B
        for k in range(a, z + 1):
            if k not in s.c: r = S.get(U, headers={"Range": f"bytes={k*B}-{min((k+1)*B, s.n)-1}"}, timeout=60); assert r.status_code == 206; s.c[k] = r.content
        d = b"".join(s.c[k] for k in range(a, z + 1))[s.p - a * B:][:n]; b[:n] = d; s.p += n; return n
w = Web(); f = h5py.File(w); v = ["sst_clim_mmm"]; print(list(f), v); V = f[v[0]]; print(V.shape, V.chunks, dict((k, V.attrs[k]) for k in V.attrs if k in ("scale_factor", "add_offset", "_FillValue", "units"))); la, lo = f["lat"][:], f["lon"][:]
P = {"grdet": (-11.7045, 144.0682), "tijou": (-13.0644, 143.9508)}
for s in "GBRMYR GBRPPS GBRHIN GBRHIS GBROTE GBRCCH".split():
    with h5py.File(f"data/depth_evidence/imos/{s}.nc") as g: P[s] = tuple(float(np.ravel(g.attrs[k])[0]) for k in ("geospatial_lat_min", "geospatial_lon_min"))
T = pd.read_csv("outputs/exp39/table1.csv").set_index("reef"); P.update({r: (t.lat, t.lon) for r, t in T.iterrows()}); sc, of = (float(np.ravel(V.attrs.get(k, d))[0]) for k, d in (("scale_factor", 1), ("add_offset", 0)))
R = []
for r, (a, o) in P.items(): i, j = abs(la - a).argmin(), abs(lo - o).argmin(); R.append(dict(site=r, lat=la[i], lon=lo[j], mmm=float(V[(0,) * (V.ndim - 2) + (i, j)]) * sc + of, ours=T.MMM.get(r, np.nan)))
f.close(); R = pd.DataFrame(R); R["mmm"] = R.mmm.round(2)   # stored as 28.42999...; unrounded, days exactly at the MMM would be misplaced
R.to_csv("outputs/exp46/mmm.csv", index=False); print(R.round(3).to_string()); print("downloaded MB", len(w.c) * B / 1e6)
