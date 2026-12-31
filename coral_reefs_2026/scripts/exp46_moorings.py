"""Independent test of the shallow-deep result (exp39 B, exp40): IMOS moorings beside reefs (2007-2026) and loggers at 10 and 40 m on two outer reefs (2012-2016).
Same definitions as the paper: Dec-Apr, heat-stress day SST >= MMM+1, ordinary day SST <= MMM, at least 5 days of each per summer."""
import glob, numpy as np, pandas as pd, h5py
D = "data/depth_evidence/"; pd.set_option("display.width", 220); MOOR = "GBRMYR GBRPPS GBRHIN GBRHIS GBROTE GBRCCH".split()
MMM = pd.read_csv("outputs/exp46/mmm.csv").set_index("site").mmm
def sat(r):   # daily CoralTemp at the pixel of the site; MMM from NOAA's climatology file (exp46_mmm.py)
    s = pd.concat([pd.read_csv(x, skiprows=[1]).iloc[:, [0, -1]].set_axis(["time", "sst"], axis=1) for x in sorted(glob.glob(f"{D}sat/{r}_SST_*.csv"))]).assign(day=lambda d: pd.to_datetime(d.time.str[:10])).drop_duplicates("day").set_index("day")[["sst"]].sort_index(); s["mmm"] = MMM[r]; return s
def mooring(s):
    with h5py.File(f"{D}imos/{s}.nc") as f: T, z, t = f["TEMP"][:], f["DEPTH"][:], f["TIME"][:]
    T = T if T.shape[0] == len(t) else T.T; d = pd.DataFrame(np.where(T > 100, np.nan, T), columns=[int(k) for k in z]); d["day"] = (pd.Timestamp("1950-01-01") + pd.to_timedelta(t, unit="D") + pd.Timedelta(hours=10)).floor("D"); g = d.groupby("day"); return g.mean().where(g.count() >= 20)
def meso(r):
    d = pd.read_csv(f"{D}bongaerts/gbr_{r}.csv", encoding="utf-8-sig", low_memory=False); c = {k: int(k.split("_")[1][:-1]) for k in d if k.endswith("m") and "_" in k and k.split("_")[1][:-1].isdigit()}; d["day"] = pd.to_datetime(d.Date, format="%d-%b-%y"); g = d.rename(columns=c).groupby("day")[list(c.values())]; return g.mean().where(g.count() >= 80)
def table(T, s, a, b):   # a, b: depths; a = "sst" for the satellite
    x = T.join(s, how="inner"); x = x[x.index.month.isin([12, 1, 2, 3, 4])]; x["hs"] = x.sst - x.mmm; x["c"] = x[a] - x[b]; x = x.dropna(subset=["c", "hs"]); x["summer"] = x.index.year + (x.index.month >= 7); x["h"] = np.select([x.hs >= 1, x.hs <= 0], ["heat", "none"], ""); x = x[x.h != ""]
    if x.h.nunique() < 2: return None
    y = x.groupby(["summer", "h"]).c.agg(["mean", "size"]).unstack()
    y = y[(y["size"]["heat"] >= 5) & (y["size"]["none"] >= 5)]["mean"]; return y.assign(extra=y.heat - y.none) if len(y) else None
if __name__ == "__main__":
    A = {}; S = {}
    for r in [k for k in MOOR + ["grdet", "tijou"] if glob.glob(f"{D}sat/{k}_SST_*")]: S[r] = sat(r); A[r] = mooring(r) if r in MOOR else meso(r)
    R = []
    for r in A:
        for a, b in ((10, 20), (10, 30), (10, 40), (20, 30), (20, 40), ("sst", 20), ("sst", 40)):
            if (a != "sst" and a not in A[r]) or b not in A[r]: continue
            y = table(A[r], S[r], a, b)
            if y is not None: R += [dict(site=r, pair=f"{a}-{b}", summer=k, ordinary=v.none, heat=v.heat, extra=v.extra) for k, v in y.iterrows()]
    R = pd.DataFrame(R); R.to_csv("outputs/exp46/moorings.csv", index=False); g = R.groupby(["pair", "site"]).agg(summers=("extra", "size"), ordinary=("ordinary", "mean"), heat=("heat", "mean"), extra=("extra", "mean"), positive=("extra", lambda v: int((v > 0).sum()))); print(g.round(2).to_string())
    import sys; sys.path.insert(0, "scripts"); H = pd.read_pickle("outputs/exp39/daily.pkl"); H = H[H.depth <= 6].groupby(["reef", "day"])["T"].mean(); print("\nshallow reef loggers minus mooring at depth, satellite pixel of the mooring")
    for r, m in (("rib_reef", "GBRPPS"), ("kelso_reef", "GBRPPS"), ("myrmidon_reef", "GBRMYR"), ("myrmidon_reef", "GBRPPS"), ("one_tree_island", "GBROTE")):
        if m not in A: continue
        for z in (20, 30, 40):
            if z not in A[m]: continue
            y = table(A[m].join(H[r].rename("reef")), S[m], "reef", z)
            if y is not None: print(f"{r:16s} {m} {z} m: ordinary {y.none.mean():.2f} heat {y.heat.mean():.2f} extra {y.extra.mean():.2f}, larger in {(y.extra > 0).sum()}/{len(y)}, summers {list(y.index)}")
    pd.to_pickle((A, S), "outputs/exp46/moorings.pkl")
