"""Build a per-deployment hourly archive from all AIMS logger CSVs (full record).

Output: outputs/exp17/hourly.pkl with [reef, site, file, depth, time(UTC), temperature]
Deployments are kept separate so that sites, instruments and windows are never mixed.
"""
import glob, os, re, sys
from multiprocessing import Pool
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from data_loader_v2 import ALZ_DIR, _identify_reef, _read_file

def one(f):
    name = os.path.basename(f)
    reef = _identify_reef(name)
    if reef is None or name.startswith("crw_sst"):
        return None
    rec = os.path.join(ROOT, "data/recovered", name)      # salvaged copy of a disk-damaged file
    df = _read_file(rec if os.path.exists(rec) else f)
    if df is None or df.empty:
        return (name, None)
    n = len(df)
    df = df[df.qc_ok]
    if df.empty:
        return (name, None)
    med = df.depth.median()
    h = df.set_index("time").temperature.resample("h").mean().dropna().reset_index()
    site = re.sub(r"^.*?Reef\s+", "", name).split(" Water")[0]
    h = h.assign(reef=reef, site=site, file=name, depth=med,
                 depth_min=df.depth.min(), depth_max=df.depth.max(), nraw=n)
    return (name, h)

if __name__ == "__main__":
    fs = sorted(glob.glob(os.path.join(ALZ_DIR, "*.csv")))
    with Pool(12) as p:
        out = [r for r in p.map(one, fs, chunksize=2) if r is not None]
    print("unreadable/empty:", [n for n, h in out if h is None])
    H = pd.concat([h for _, h in out if h is not None], ignore_index=True)
    H.to_pickle(os.path.join(ROOT, "outputs/exp17/hourly.pkl"))
    g = H.groupby(["reef", "site", "file"]).agg(d=("depth", "first"), dmin=("depth_min", "first"),
        dmax=("depth_max", "first"), t0=("time", "min"), t1=("time", "max"), n=("time", "size"),
        nraw=("nraw", "first"), Tmin=("temperature", "min"), Tmax=("temperature", "max")).reset_index()
    g.to_csv(os.path.join(ROOT, "outputs/exp17/deployments.csv"), index=False)
    print(len(H), "hourly rows", g.nraw.sum(), "raw good+bad rows,", len(g), "files")
