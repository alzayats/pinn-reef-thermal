"""Measured data only, 20 reefs (cleaned as exp36_data.py). Questions answered:
A logger minus satellite by depth and season;  B shallow-deep gap against heat-stress intensity, and in mass-bleaching vs other summers;
C are satellite heat anomalies the same at every depth? each depth against its OWN climatology;  D degree heating weeks by depth, NOAA threshold and depth-adjusted threshold.
Ranges resample reefs, then summers within reefs (days in a summer are not independent)."""
import contextlib, io, os, sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import exp36_data as e; OUT = e.R + "/outputs/exp39/"; MASS = [1998, 2002, 2016, 2017, 2020, 2022, 2024, 2025]; rng = np.random.default_rng(0); pd.set_option("display.width", 220)
BIN, LAB = [0, 3, 6, 10, 15, 27], ["0-3", "3-6", "6-10", "10-15", "15-26"]
def one(r):
    with contextlib.redirect_stdout(io.StringIO()):
        if r in e.OLD: h, S = e.original(); h = h[h.reef == r]; s = S[S.reef == r]
        else: s = e.sat(r); h, _ = e.loggers(r, s)
    h = h.assign(day=(h.time + pd.Timedelta(hours=10)).dt.tz_localize(None).dt.floor("D")); D = h.groupby(["depth", "day"]).temperature.agg(T="mean", n="size").reset_index(); return D[D.n >= 20].merge(s[["day", "CRW_SST", "CRW_DHW", "MMM"]].dropna(subset=["CRW_SST"]), on="day").assign(reef=r)
# constant offsets that the block rule cannot see (exp46_winter_screen.py): > 0.6 C from at least two other loggers in winter, or > 1 C from the reef's usual difference from the satellite for a season (all three Kelso loggers read 1.5 C high between two service visits)
BAD = [("east_cay", 21.0, "2001-08-18", "2002-08-12"), ("davies_reef", 8.0, "2009-03-06", "2009-12-07"), *[("kelso_reef", z, "2005-01-05", "2006-07-12") for z in (2.0, 7.0, 19.0)], ("geoffrey_bay", 6.0, "2005-10-01", "2005-12-31")]
def drop_bad(D):
    for r, z, a, b in BAD: D = D[~((D.reef == r) & (D.depth == z) & D.day.between(a, b))]
    return D
def data():
    f = OUT + "daily.pkl"
    if not os.path.exists(f):
        e.original()
        with ProcessPoolExecutor(7) as ex: D = pd.concat(ex.map(one, e.OLD + e.DEV + e.LOCK), ignore_index=True)
        D["hs"] = D.CRW_SST - D.MMM; D["summer"] = D.day.dt.year + (D.day.dt.month >= 7); D["bin"] = pd.cut(D.depth, BIN, labels=LAB).astype(str); D["hot"] = D.day.dt.month.isin([12, 1, 2, 3, 4]); D = drop_bad(D); D.to_pickle(f)
    return pd.read_pickle(f)
def boot(d, v, n=3000):
    """d: one value v per reef and summer -> mean of reef means, 95 % range, reefs, summers"""
    A = [g[v].to_numpy() for _, g in d.groupby("reef")]; b = [np.mean([rng.choice(A[j], len(A[j])).mean() for j in rng.integers(0, len(A), len(A))]) for _ in range(n)]; return dict(mean=np.mean([a.mean() for a in A]), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), reefs=len(A), summers=len(d))
def gap(D, a, b):   # same-day difference, upper minus lower group of depths
    g = np.select([D.depth.between(*a), D.depth.between(*b)], ["up", "lo"], ""); P = D[g != ""].assign(g=g[g != ""]).pivot_table(index=["reef", "summer", "day", "hs"], columns="g", values="T").dropna().reset_index(); P["c"] = P.up - P.lo; return P
def main():
    D = data(); S = D[D.hot]; print("reefs", D.reef.nunique(), "logger-days", len(D), D.day.min().date(), D.day.max().date(), "depths", D.depth.min(), D.depth.max())
    print("\nA. logger minus satellite, mean of reefs"); R = []; x = D.assign(d=D["T"] - D.CRW_SST)
    for n, q in (("whole year", x.day.notna()), ("Dec-Feb", x.day.dt.month.isin([12, 1, 2])), ("Jun-Aug", x.day.dt.month.isin([6, 7, 8])), ("Dec-Apr, SST<=MMM", x.hot & (x.hs <= 0)), ("Dec-Apr, SST>=MMM+1", x.hot & (x.hs >= 1))):
        k = x[q].groupby(["bin", "reef", "summer"]).d.agg(["mean", "size"]).reset_index(); k = k[k["size"] >= 5]; R += [dict(when=n, bin=b, **boot(g, "mean")) for b, g in k.groupby("bin") if g.reef.nunique() >= 3]
    R = pd.DataFrame(R); R.to_csv(OUT + "A_logger_minus_sst.csv", index=False); print(R.assign(v=R.apply(lambda r: f"{r['mean']:.2f} [{r.lo:.2f},{r.hi:.2f}] n{r.reefs}", axis=1)).pivot(index="when", columns="bin", values="v")[["0-3", "3-6", "6-10", "15-26"]].to_string())
    print("\nB. gap between shallow and deep loggers, same days, Dec-Apr"); R = []
    for n, a, b in (("0-6 vs 15-26 m", (0, 6), (15, 27)), ("0-4 vs 6-10 m", (0, 4), (6, 10))):
        P = gap(S, a, b); P["cl"] = pd.cut(P.hs, [-9, 0, 1, 1.5, 9], labels=["<=0", "0-1", "1-1.5", ">=1.5"], right=True).astype(str); k = P.groupby(["cl", "reef", "summer"]).c.agg(["mean", "size"]).reset_index(); k = k[k["size"] >= 3]
        R += [dict(pair=n, group="SST-MMM " + c, **boot(g, "mean")) for c, g in k.groupby("cl")]; w = k.pivot_table(index=["reef", "summer"], columns="cl", values="mean")
        for c in ("0-1", "1-1.5", ">=1.5"): q = (w[c] - w["<=0"]).dropna().rename("v").reset_index(); R.append(dict(pair=n, group=f"extra {c} vs <=0, same summer", **boot(q, "v")))
        q = (w[">=1.5"] - w["1-1.5"]).dropna().rename("v").reset_index(); R.append(dict(pair=n, group="extra >=1.5 vs 1-1.5, same summer", **boot(q, "v")))
        j = P[P.day.dt.month.isin([1, 2, 3])].groupby(["reef", "summer"]).agg(c=("c", "mean"), n=("c", "size"), mx=("hs", "max")).reset_index(); j = j[j.n >= 45]; j["mass"] = j.summer.isin(MASS)
        R += [dict(pair=n, group="Jan-Mar, " + ("mass bleaching summers" if m else "other summers"), **boot(g, "c")) for m, g in j.groupby("mass")]; both = j.groupby("reef").mass.nunique(); z = j[j.reef.isin(both[both == 2].index)].groupby(["reef", "mass"]).c.mean().unstack(); z["d"] = z[True] - z[False]; bs = [rng.choice(z.d, len(z)).mean() for _ in range(3000)]
        R.append(dict(pair=n, group="mass minus other, reefs with both", mean=z.d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), reefs=len(z), summers=int(j.reef.isin(z.index).sum()))); P.to_pickle(OUT + ("gap_deep.pkl" if b[0] == 15 else "gap_mid.pkl"))
    R = pd.DataFrame(R); R.to_csv(OUT + "B_gap.csv", index=False); print(R.round(2).to_string(index=False))
    print("\nC. warm anomaly at depth per 1 C of satellite anomaly (28-day means, Dec-Apr, each series against its own month-by-month mean over the same days)"); R = []; x = S.groupby(["reef", "bin", "summer", "day"]).agg(T=("T", "mean"), s=("CRW_SST", "first")).reset_index(); m = [x.reef, x.bin, x.day.dt.month]; x["Ta"], x["sa"] = x["T"] - x["T"].groupby(m).transform("mean"), x.s - x.s.groupby(m).transform("mean")
    x["w"] = (x.day - pd.to_datetime((x.summer - 1).astype(str) + "-12-01")).dt.days // 28; w = x.groupby(["reef", "bin", "summer", "w"]).agg(Ta=("Ta", "mean"), sa=("sa", "mean"), n=("sa", "size")).reset_index(); w = w[w.n >= 20]; w.to_pickle(OUT + "C_anomalies.pkl")
    for b, g in w.groupby("bin"):
        A = {r: [k[["sa", "Ta"]].to_numpy() for _, k in q.groupby("summer")] for r, q in g.groupby("reef") if q.summer.nunique() >= 5}
        if len(A) < 3: continue
        sl = lambda L: (lambda v: np.polyfit(v[:, 0], v[:, 1], 1)[0])(np.concatenate(L)); K = list(A); bb = [np.mean([sl([A[K[j]][i] for i in rng.integers(0, len(A[K[j]]), len(A[K[j]]))]) for j in rng.integers(0, len(K), len(K))]) for _ in range(1000)]; hot = g[(g.sa >= .75) & g.reef.isin(K)]
        R.append(dict(bin=b, slope=np.mean([sl(A[r]) for r in K]), lo=np.percentile(bb, 2.5), hi=np.percentile(bb, 97.5), r=np.mean([np.corrcoef(np.concatenate(A[r]).T)[0, 1] for r in K]), reefs=len(K), warm_sat=hot.sa.mean(), warm_logger=hot.Ta.mean(), warm_n=len(hot)))
    R = pd.DataFrame(R); R.to_csv(OUT + "C_slopes.csv", index=False); print(R.round(2).to_string(index=False)); q = w.pivot_table(index=["reef", "summer", "w"], columns="bin", values=["Ta", "sa"])
    print("\nD. peak degree heating weeks per summer, same days at every depth, 9 reefs"); g = np.select([S.depth <= 6, S.depth >= 15], ["sh", "dp"], ""); P = S[g != ""].assign(g=g[g != ""]).pivot_table(index=["reef", "summer", "day", "CRW_SST", "MMM"], columns="g", values="T").dropna().reset_index(); base = P[P.CRW_SST <= P.MMM].groupby("reef"); off = {k: base.apply(lambda p, k=k: (p[k] - p.CRW_SST).mean(), include_groups=False) for k in ("sh", "dp")}
    def dhw(T, thr, d): h = (T - thr).where(T - thr >= 1, 0); h.index = pd.DatetimeIndex(d); return h.asfreq("D").fillna(0).rolling(84, min_periods=1).sum().max() / 7
    R = []
    for (r, s), p in P.groupby(["reef", "summer"]):
        if len(p) < 135: continue
        M = p.MMM.iloc[0]; R.append(dict(reef=r, summer=s, days=len(p), sat=dhw(p.CRW_SST, M, p.day), sh=dhw(p.sh, M, p.day), dp=dhw(p.dp, M, p.day), sh_adj=dhw(p.sh, M + off["sh"][r], p.day), dp_adj=dhw(p.dp, M + off["dp"][r], p.day)))
    R = pd.DataFrame(R); R.to_csv(OUT + "D_dhw.csv", index=False); h = R[R["sat"] >= 1]; c = ["sat", "sh", "dp", "sh_adj", "dp_adj"]; print("offsets", {k: v.round(2).to_dict() for k, v in off.items()}); print("reef-summers", len(R), "with satellite DHW >= 1:", len(h), "reefs", h.reef.nunique()); print("mean of reefs", h.groupby("reef")[c].mean().mean().round(2).to_dict(), "\n>=4:", (h[c] >= 4).sum().to_dict(), "\ndeep<shallow fixed", (h.dp < h.sh).sum(), "adjusted", (h.dp_adj < h.sh_adj).sum()); print(h.round(1).to_string(index=False))
if __name__ == "__main__": main()
