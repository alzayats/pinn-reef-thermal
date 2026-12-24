"""Deployment-level QC against the full CRW record, then the empirical results the editor asked for.
QC rule (fixed before looking at depth results): split each file into 90-day blocks of (daily logger - SST).
A block fails if its median departs from the reef's all-logger median for the same quarter by > 0.75 C;
a file fails entirely if > 25 % of its blocks fail. Quarters with < 3 loggers use the reef's seasonal median."""
import glob, os, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = R + "/outputs/exp20/"; os.makedirs(O, exist_ok=True)
pd.set_option("display.width", 230, "display.max_rows", 400, "display.max_colwidth", 90)
S = []
for r in ["davies_reef", "myrmidon_reef", "rib_reef", "kelso_reef"]:
    s = pd.concat([pd.read_csv(f, skiprows=[1]) for f in glob.glob(f"{R}/data/crw_full/all_{r}_*.csv")])
    s["day"] = pd.to_datetime(s.time.str[:10]); s = s.drop_duplicates("day").sort_values("day").assign(reef=r)
    mmm = (s.CRW_SST - s.CRW_HOTSPOT).dropna(); print(r, "SST days", s.CRW_SST.notna().sum(), s.day.min().date(), s.day.max().date(), "MMM %.2f (sd %.3f)" % (mmm.median(), mmm.std()))
    s["MMM"] = mmm.median(); S.append(s)
S = pd.concat(S)[["reef", "day", "CRW_SST", "CRW_HOTSPOT", "CRW_DHW", "MMM"]]; S.to_csv(O + "crw.csv", index=False)
H = pd.read_pickle(R + "/outputs/exp17/hourly.pkl"); H["day"] = (H.time + pd.Timedelta(hours=10)).dt.tz_localize(None).dt.floor("D")
D = H.groupby(["reef", "site", "file", "depth", "day"]).temperature.agg(T="mean", X="max", n="size").reset_index(); D = D[D.n >= 20]; g = D.groupby("file").day; D = D[(D.day - g.transform("min") >= pd.Timedelta(days=2)) & (g.transform("max") - D.day >= pd.Timedelta(days=2))]  # drop deployment ends: loggers on deck
D = D.merge(S, on=["reef", "day"])
D["e"] = D["T"] - D.CRW_SST; D["q"] = D.day.dt.to_period("Q"); D["b"] = D.groupby("file").day.transform(lambda x: (x - x.min()).dt.days // 90)
qm = D.groupby(["reef", "q", "file"]).e.median().groupby(level=[0, 1]).agg(["median", "size"]); sm = D.groupby(["reef", D.q.dt.quarter.rename("k")]).e.median()
D["ref"] = [qm.at[(r, q), "median"] if qm.at[(r, q), "size"] >= 3 else sm[(r, q.quarter)] for r, q in zip(D.reef, D.q)]
B = D.groupby(["reef", "site", "file", "b"]).agg(z=("depth", "first"), dev=("e", "median"), ref=("ref", "median"), n=("e", "size"), t=("day", "min")).reset_index()
B["bad"] = (B.dev - B.ref).abs() > .75; f = B.groupby(["reef", "site", "file"]).agg(z=("z", "first"), blocks=("bad", "size"), frac=("bad", "mean"), worst=("dev", lambda x: x.loc[x.abs().idxmax()])).reset_index()
B.to_csv(O + "qc_blocks.csv", index=False); f["reject"] = f.frac > .25; f.to_csv(O + "qc_files.csv", index=False)
print("\nfiles with any failed block\n", f[f.frac > 0].round(2).assign(file=lambda x: x.file.str[-60:]).to_string(index=False))
D = D.merge(B[["file", "b", "bad"]], on=["file", "b"]).merge(f[["file", "reject"]], on="file"); G = D[~D.bad & ~D.reject & ~((D.reef == "davies_reef") & (D.site == "Weather Station") & (D.depth >= 15) & D.day.between("2021-02-28", "2021-03-01"))].copy()  # last term: 2-day sensor spike
print("\ndaily rows kept", len(G), "of", len(D))
G.drop(columns=["q", "ref", "bad", "reject"]).to_pickle(O + "daily_qc.pkl")
Z = [0, 3, 6, 10, 15, 24]; ZL = ["0-3", "3-6", "6-10", "10-15", "15-23"]; G["bin"] = pd.cut(G.depth, Z, labels=ZL).astype(str)
A = G.groupby(["reef", "bin", "day"]).agg(T=("T", "mean"), X=("X", "mean"), z=("depth", "mean"), SST=("CRW_SST", "first"), DHW=("CRW_DHW", "first"), HS=("CRW_HOTSPOT", "first")).reset_index(); A["e"] = A["T"] - A.SST; A.to_pickle(O + "binned.pkl")
m = A.day.dt.month; hot = A.HS >= 1
t = A.groupby(["reef", "bin"]).agg(z=("z", "mean"), days=("e", "size"), mean=("e", "mean"), sd=("e", "std"))
t["DJF"] = A[m.isin([12, 1, 2])].groupby(["reef", "bin"]).e.mean(); t["JJA"] = A[m.isin([6, 7, 8])].groupby(["reef", "bin"]).e.mean(); t["hotspot>=1"] = A[hot].groupby(["reef", "bin"]).e.mean(); t["n_hot"] = A[hot].groupby(["reef", "bin"]).size()
print("\nlogger minus SST by depth (C)\n", t.round(2).to_string()); t.to_csv(O + "logger_minus_sst.csv")
P = A.pivot_table(index=["reef", "day"], columns="bin", values="T").reset_index(); P = P.merge(S, on=["reef", "day"]); rows = []
for r, p in P.groupby("reef"):
    for sh in ["0-3", "3-6"]:
        for dp in ["6-10", "10-15", "15-23"]:
            q = p.dropna(subset=[c for c in (sh, dp) if c in p]); 
            if len(q) < 200: continue
            c = q[sh] - q[dp]; k = q.day.dt.month; jfm = k.isin([1, 2, 3]); lvl = [q.CRW_HOTSPOT <= 0, (q.CRW_HOTSPOT > 0) & (q.CRW_HOTSPOT < 1), q.CRW_HOTSPOT >= 1]
            rows.append(dict(reef=r, shallow=sh, deep=dp, days=len(q), mean=c.mean(), p5=c.quantile(.05), p95=c.quantile(.95), JFM=c[jfm].mean(), JFM_noheat=c[jfm & lvl[0]].mean(), JFM_warm=c[jfm & lvl[1]].mean(), JFM_heat=c[jfm & lvl[2]].mean(), n_heat=int((jfm & lvl[2]).sum()), DHW4=c[q.CRW_DHW >= 4].mean(), n_DHW4=int((q.CRW_DHW >= 4).sum())))
t = pd.DataFrame(rows).round(2); t.to_csv(O + "contrast.csv", index=False); print("\nshallow minus deep by satellite heat-stress level (C)\n", t.to_string(index=False))
