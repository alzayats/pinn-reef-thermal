"""Further numbers for the text (all from outputs/exp39). usage: exp47_revision_numbers.py A|B|C"""
import sys, os, numpy as np, pandas as pd; from scipy import stats
I = "outputs/exp39/"; rng = np.random.default_rng(0); pd.set_option("display.width", 200); MASS = [1998, 2002, 2016, 2017, 2020, 2022, 2024, 2025]
def tr(v): v = np.asarray(v, float); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v)**.5; return f"mean {v.mean():.2f} t[{v.mean()-h:.2f}, {v.mean()+h:.2f}] median {np.median(v):.2f} reefs {len(v)} (+{(v > 0).sum()})"
def boot(d, v="v", n=3000): A = [g[v].to_numpy() for _, g in d.groupby("reef")]; b = [np.mean([rng.choice(A[j], len(A[j])).mean() for j in rng.integers(0, len(A), len(A))]) for _ in range(n)]; return "[%.2f, %.2f]" % tuple(np.percentile(b, [2.5, 97.5]))
def rep(n, q): m = q.groupby("reef").v.mean(); print(f"{n:52s} {tr(m)} boot {boot(q)} summers {(q.v > 0).sum()}/{len(q)}"); return m
def dhw(T, thr, d): h = (T - thr).where(T - thr >= 1, 0); h.index = pd.DatetimeIndex(d); return h.asfreq("D").fillna(0).rolling(84, min_periods=1).sum().max() / 7
def pairs(D): g = np.select([D.depth <= 6, D.depth >= 15], ["sh", "dp"], ""); return D[g != ""].assign(g=g[g != ""]).pivot_table(index=["reef", "summer", "day", "CRW_SST", "MMM", "hs"], columns="g", values="T").dropna().reset_index()
def ext(P, v="c", hot=None, n=5):
    h = np.select([P.hs >= 1, P.hs <= 0], ["heat", "none"], "") if hot is None else hot; y = P.assign(h=h)[h != ""].groupby(["reef", "summer", "h"])[v].agg(["mean", "size"]).unstack(); y = y[(y["size"]["heat"] >= n) & (y["size"]["none"] >= n)]["mean"]; return (y.heat - y.none).rename("v").reset_index()
if __name__ == "__main__":
    D = pd.read_pickle(I + "daily.pkl"); H = D[D.hot]; P = pairs(H); P["c"] = P.sh - P.dp; W = sys.argv[1]
    if W == "A":
        q = ext(P); m = rep("extra shallow-deep, heat minus ordinary", q); print(m.round(2).to_dict(), "leave one out", {r: round(m.drop(r).mean(), 2) for r in m.index}, "without Rib", tr(m.drop("rib_reef")), "Wilcoxon p", round(stats.wilcoxon(m).pvalue, 4)); print("summers per reef", q.groupby("reef").size().to_dict())
        for a in ("sh", "dp", "CRW_SST"): rep(f"{a} itself, heat minus ordinary", ext(P, a))
        P["mid"] = (P.sh + P.dp) / 2   # who chooses the hot days: same number of hottest / coolest days per summer as in the main analysis
        for a, n in (("CRW_SST", "satellite"), ("sh", "shallow logger"), ("mid", "mean of shallow and deep"), ("dp", "deep logger")):
            h = pd.Series("", P.index)
            for _, g in P.groupby(["reef", "summer"]):
                nh, no = (g.hs >= 1).sum(), (g.hs <= 0).sum()
                if nh >= 5 and no >= 5: r = g[a].rank(method="first"); h[g.index[r > len(g) - nh]] = "heat"; h[g.index[r <= no]] = "none"
            rep("hottest and coolest days ranked by " + n, ext(P, hot=h.to_numpy()))
        X = H.assign(v=H["T"] - H.CRW_SST); k = X[X.hs >= 1].groupby(["bin", "reef", "summer"]).v.agg(["mean", "size"]).reset_index(); k = k[k["size"] >= 5]; t = k.groupby(["reef", "bin"])["mean"].mean().unstack()[["0-3", "6-10", "15-26"]].dropna(); print("same reefs in each band, heat days", len(t), t.mean().round(2).to_dict())
        R = []
        for (r, s), p in P.groupby(["reef", "summer"]):
            p = p.set_index("day").asfreq("D"); w = p.c >= .5; i = (w != w.shift()).cumsum(); R += [dict(reef=r, n=int(z.sum())) for _, z in w.groupby(i) if z.any()]
        R = pd.DataFrame(R); print("runs of days with deep >= 0.5 C cooler than shallow: n", len(R), "median", R.n.median(), "90%", R.n.quantile(.9), "max", R.n.max()); g = P[P.hs >= 1]; print("heat days: deep >= 0.5 C cooler than shallow", (g.c >= .5).groupby(g.reef).mean().mean().round(2), "deep >= MMM+1", (g.dp >= g.MMM + 1).groupby(g.reef).mean().mean().round(2), "shallow >= MMM+1", (g.sh >= g.MMM + 1).groupby(g.reef).mean().mean().round(2), "deep above MMM", (g.dp > g.MMM).groupby(g.reef).mean().mean().round(2)); print((g.dp >= g.MMM + 1).groupby(g.reef).mean().round(2).to_dict())
        j = P[P.day.dt.month.isin([1, 2, 3])].groupby(["reef", "summer"]).c.agg(["mean", "size"]).reset_index(); j = j[j["size"] >= 45]; j["m"] = j.summer.isin(MASS); w = j.groupby(["reef", "m"])["mean"].mean().unstack().dropna(); print("bleaching minus other summers, same reefs", tr(w[True] - w[False]))
    if W == "B":   # degree heating weeks
        full = [(r, s) for (r, s), p in P.groupby(["reef", "summer"]) if len(p) >= 135 and dhw(p.CRW_SST, p.MMM.iloc[0], p.day) >= 1]; mo = P.day.dt.month; V = {"satellite threshold at all depths": None, "ordinary days, all months": P.hs <= 0, "ordinary days, January-March": (P.hs <= 0) & mo.isin([1, 2, 3]), "all days, January-March": mo.isin([1, 2, 3]), "all days, February": mo == 2}; out = []
        for n, q in V.items():
            o = {a: ((P[a] - P.CRW_SST)[q]).groupby(P.reef).mean() if q is not None else {} for a in ("sh", "dp")}; R = pd.DataFrame([dict(reef=r, summer=s, sat=dhw(p.CRW_SST, p.MMM.iloc[0], p.day), **{a: dhw(p[a], p.MMM.iloc[0] + (o[a][r] if q is not None else 0), p.day) for a in ("sh", "dp")}) for (r, s), p in P.groupby(["reef", "summer"]) if (r, s) in full]); a = R.groupby("reef")[["sat", "sh", "dp"]].mean().mean(); print(f"{n:36s} sat {a['sat']:.1f} shallow {a.sh:.1f} deep {a.dp:.1f}; reaching 4: {(R['sat'] >= 4).sum()} {(R.sh >= 4).sum()} {(R.dp >= 4).sum()}; deep < shallow {(R.dp < R.sh).sum()}; deep >= sat {(R.dp >= R['sat']).sum()} of {len(R)};", {f"{r} {s}": "%.1f/%.1f" % tuple(R.set_index(["reef", "summer"]).loc[(r, s), ["sh", "dp"]]) for r, s in (("east_cay", 2024), ("myrmidon_reef", 2024), ("davies_reef", 2020), ("davies_reef", 2022), ("east_cay", 2020)) if (r, s) in full})
        sh = H[H.depth <= 6].groupby(["reef", "summer", "day"]).agg(T=("T", "mean"), sst=("CRW_SST", "first"), M=("MMM", "first")).reset_index(); R = pd.DataFrame([dict(reef=r, summer=s, sat=dhw(p.sst, p.M.iloc[0], p.day), log=dhw(p["T"], p.M.iloc[0], p.day)) for (r, s), p in sh.groupby(["reef", "summer"]) if len(p) >= 135]); R["era"] = pd.cut(R.summer, [0, 2002, 2015, 2030], labels=["to 2002", "2003-15", "2016-26"]).astype(str); R["nine"] = R.reef.isin(P.reef.unique()); R["case"] = [(r, s) in full for r, s in zip(R.reef, R.summer)]; R.to_csv("outputs/exp46/dhw_shallow_all.csv", index=False)
        for n, q in (("satellite", R["sat"] >= 1), ("logger", R["log"] >= 1), ("either", (R["sat"] >= 1) | (R["log"] >= 1))):
            for nm, z in (("20 reefs", R.reef != ""), ("nine deep-logger reefs, all shallow days", R.nine), ("nine, the paper's cases", R.case), ("eleven other reefs", ~R.nine)): x = R[q & z]; a = x.groupby("reef")[["sat", "log"]].mean().mean(); print(f"summers with >=1 by {n:9s} {nm:42s} satellite {a['sat']:.1f} logger {a['log']:.1f} n {len(x)} reefs {x.reef.nunique()} logger higher {(x['log'] > x['sat']).sum()}")
            x = R[q]; print("     by era", {e: "sat %.1f log %.1f n%d" % (g["sat"].mean(), g["log"].mean(), len(g)) for e, g in x.groupby("era")})
        x = R[(R["sat"] >= 1) | (R["log"] >= 1)]; print("rank correlation of summers within reefs", round(np.mean([stats.spearmanr(g["sat"], g["log"])[0] for _, g in R.groupby("reef") if len(g) >= 8 and g["sat"].max() > 0 and g["log"].max() > 0]), 2)); print("reef means of logger/satellite", x.groupby("reef")[["sat", "log"]].mean().round(1).T.to_string())
    if W == "C":   # stored predictions of the final test, broken down; no model is run
        O = "outputs/exp37/FINAL_"; F = pd.read_pickle(O + "rows.pkl").reset_index(drop=True); L = lambda p: np.load(O + p + ".npy").astype(float); F["PINN"] = F.lin + (L("pinn_old") + L("pinn_all")) / 2; F["trees"] = F.lin + L("trees"); F["ridge"] = F.lin + L("ridge"); F = F.rename(columns=dict(sst="satellite", lin="line")); M = ["satellite", "line", "ridge", "trees", "PINN"]; hot = F.anom >= 1; deep = F.z >= 15
        for n, q in (("all", hot | ~hot), ("heat-stress hours", hot), ("hidden logger >=15 m", deep), ("hidden >=15 m, heat-stress hours", deep & hot)):
            for lev in ("all", "2", "1"): x = F[q & (F.lev == lev)]; e = pd.DataFrame({m: np.sqrt(((x[m] - x.y)**2).groupby(x.reef).mean()) for m in M}); b = (x.PINN - x.y).groupby(x.reef).mean().mean(); print(f"{n:34s} loggers {lev:3s} reefs {len(e)}", e.mean().round(2).to_dict(), "PINN bias %.2f sat bias %.2f" % (b, (x.satellite - x.y).groupby(x.reef).mean().mean()))
        x = F[deep & hot & (F.lev == "1")]; print(np.sqrt(((x[["satellite", "line", "PINN"]].sub(x.y, axis=0))**2).groupby(x.reef).mean()).round(2).to_string())
        F["day"] = pd.to_datetime(F.t + 36000, unit="s").dt.floor("D"); s = pd.read_pickle(I + "sst.pkl")[["reef", "day", "MMM"]].drop_duplicates("reef").set_index("reef").MMM; F["s"] = F.day.dt.year + (F.day.dt.month >= 7); F = F[F.day.dt.month.isin([12, 1, 2, 3, 4])]; R = []
        for lev in ("all", "1"):
            d = F[F.lev == lev].groupby(["reef", "z", "s", "day"])[["y"] + M].agg("mean").reset_index(); n = F[F.lev == lev].groupby(["reef", "z", "s", "day"]).size().to_numpy(); d = d[n >= 3]
            for (r, z, yr), g in d.groupby(["reef", "z", "s"]):
                if len(g) >= 135: R.append(dict(lev=lev, reef=r, z=z, s=yr, **{m: dhw(g[m], s[r], g.day) for m in ["y"] + M}))
        R = pd.DataFrame(R); R.to_csv("outputs/exp46/dhw_hidden.csv", index=False)
        for lev in ("all", "1"):
            for n, q in (("all depths", R.z > 0), (">=15 m", R.z >= 15)): x = R[(R.lev == lev) & q & ((R.y >= 1) | (R.satellite >= 1))]; print(f"degree heating weeks at hidden loggers, loggers {lev}, {n}: cases {len(x)} reefs {x.reef.nunique()}", "mean", x[["y"] + M].mean().round(1).to_dict(), "mean abs error", {m: round((x[m] - x.y).abs().mean(), 1) for m in M})
