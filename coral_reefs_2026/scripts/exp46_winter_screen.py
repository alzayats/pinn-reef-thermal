"""Constant-offset check the block rule cannot see: median Jun-Aug difference of each deployment (kept data only) from the median of the other loggers at the reef on the same days."""
import numpy as np, pandas as pd
x = pd.read_pickle("outputs/exp46/series_daily.pkl"); x = x[x.kept]; w = x[x.day.dt.month.isin([6, 7, 8])]; R = []
for r, g in w.groupby("reef"):
    P = g.pivot_table(index="day", columns="file", values="T"); z = g.groupby("file").depth.first(); s = g.groupby("file").series.first()
    for c in P:
        o = P.drop(columns=c); m = o.notna().sum(axis=1) >= 2; d = (P[c] - o.median(axis=1))[m].dropna()
        if len(d) >= 30: R.append(dict(reef=r, file=str(c), series=s[c], depth=z[c], n=len(d), others=int(o.loc[d.index].notna().sum(axis=1).median()), dev=d.median()))
R = pd.DataFrame(R); R.to_csv("outputs/exp46/winter_screen.csv", index=False); sd = 1.4826 * (R.dev - R.dev.median()).abs().median(); print(len(R), "deployments with >=2 others in winter; robust sd %.3f; sd %.3f" % (sd, R.dev.std()), {t: int((R.dev.abs() > t).sum()) for t in (.3, .4, .5, .6)}); print(R[R.dev.abs() > .3].sort_values("dev").round(2).to_string())
H = x[(x.summer > 0) & x.day.dt.month.isin([12, 1, 2, 3, 4])]
def main(bad):
    d = H[~H.file.astype(str).isin(bad)]; k = ["reef", "day"]; a, b = (d[d.depth.between(*q)].groupby(k)["T"].mean() for q in ((0, 6), (15, 27))); p = (a - b).dropna().rename("c").reset_index().merge(d[k + ["hs", "summer"]].drop_duplicates(k), on=k); p["h"] = np.select([p.hs >= 1, p.hs <= 0], ["heat", "none"], ""); y = p[p.h != ""].groupby(["reef", "summer", "h"]).c.agg(["mean", "size"]).unstack(); y = y[(y["size"].heat >= 5) & (y["size"].none >= 5)]["mean"]; v = y.heat - y.none; m = v.groupby("reef").mean(); return f"mean {m.mean():.3f} median {m.median():.3f} reefs {len(m)} (positive {(m > 0).sum()}) summers {(v > 0).sum()}/{len(v)}; " + str(m.round(2).to_dict())
print("as is", main([]))
for t in (.6, .5, .4, .3): print("reject >", t, main(set(R.file[R.dev.abs() > t])))
