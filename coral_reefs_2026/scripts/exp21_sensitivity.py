"""Is the larger shallow-deep difference on heat-stress days robust? Vary the QC rule, drop known drifters, list it summer by summer,
and bootstrap whole summers (days within a summer are not independent). Shallow = 0-6 m, deep = 15-24 m, Dec-Apr, same-day pairs."""
import os, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = R + "/outputs/exp20/"
pd.set_option("display.width", 220, "display.max_rows", 500)
S = pd.read_csv(O + "crw.csv", parse_dates=["day"]); H = pd.read_pickle(R + "/outputs/exp17/hourly.pkl"); H["day"] = (H.time + pd.Timedelta(hours=10)).dt.tz_localize(None).dt.floor("D")
D = H.groupby(["reef", "site", "file", "depth", "day"]).temperature.agg(T="mean", n="size").reset_index(); D = D[D.n >= 20]; g = D.groupby("file").day; D = D[(D.day - g.transform("min") >= pd.Timedelta(days=2)) & (g.transform("max") - D.day >= pd.Timedelta(days=2))]  # drop deployment ends: loggers on deck

D["b"] = D.groupby("file").day.transform(lambda x: (x - x.min()).dt.days // 90); D = D.merge(pd.read_csv(O + "qc_blocks.csv")[["file", "b", "dev", "ref"]], on=["file", "b"]).merge(S, on=["reef", "day"])
drift = ((D.reef == "myrmidon_reef") & (D.site == "Weather Station")) | (D.site == "RIBCHS6M")
swap = (D.reef == "rib_reef") & D.site.isin(["RIBFL1", "RIBSL1"]) & D.day.between("2024-02-01", "2024-06-30")
spike = (D.reef == "davies_reef") & (D.site == "Weather Station") & (D.depth >= 15) & D.day.between("2021-02-28", "2021-03-01")  # 20 m sensor warmer than every shallower logger for 2 days
def rule(th, extra=False):
    bad = (D.dev - D.ref).abs() > th; fr = D.assign(bad=bad).groupby(["file", "b"]).bad.first().groupby("file").mean()
    k = ~bad & (D.file.map(fr) <= .25) & ~swap & ~spike
    return D[k & ~drift] if extra else D[k]
rng = np.random.default_rng(0)
def pairs(G):
    G = G.assign(g=np.where(G.depth <= 6, "sh", np.where(G.depth >= 15, "dp", "mid"))); G = G[G.g != "mid"]
    P = G.groupby(["reef", "day", "g"])["T"].mean().unstack().dropna(); P["c"] = P.sh - P.dp; P = P.reset_index().merge(S, on=["reef", "day"])
    P["summer"] = P.day.dt.year + (P.day.dt.month >= 7); return P[P.day.dt.month.isin([12, 1, 2, 3, 4])]
def boot(P):  # difference heat minus no-heat within the summers that have heat days, resampling summers
    y = P.assign(h=np.where(P.CRW_HOTSPOT >= 1, "heat", np.where(P.CRW_HOTSPOT <= 0, "none", "warm"))).groupby(["reef", "summer", "h"]).c.agg(["mean", "size"]).unstack()
    y = y[(y["size"].get("heat", 0) >= 5) & (y["size"]["none"] >= 5)]["mean"]; d = (y.heat - y.none).values
    bs = [rng.choice(d, len(d)).mean() for _ in range(5000)] if len(d) > 1 else [np.nan]
    return len(d), d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (d > 0).sum()
V = {"no QC (swap removed)": rule(99), "0.5": rule(.5), "0.75 (preset)": rule(.75), "1.0": rule(1.), "1.5": rule(1.5), "0.75 + drop drifters": rule(.75, True), "no QC + drop drifters": rule(99, True)}
rows = []
for k, G in V.items():
    P = pairs(G)
    for r, p in [("ALL", P)] + list(P.groupby("reef")):
        h = p[p.CRW_HOTSPOT >= 1]; n = p[p.CRW_HOTSPOT <= 0]; b = boot(p)
        rows.append([k, r, len(n), n.c.mean(), len(h), h.c.mean(), h.c.median(), (h.c >= 1).mean() * 100, *b])
t = pd.DataFrame(rows, columns=["qc", "reef", "n_none", "c_none", "n_heat", "c_heat", "med_heat", "%days>=1C", "summers", "diff", "lo", "hi", "n_pos"]).round(2); print(t.to_string(index=False)); t.to_csv(O + "sensitivity.csv", index=False)
P = pairs(V["0.75 + drop drifters"]); P.to_pickle(O + "pairs_clean.pkl")
y = P.groupby(["reef", "summer"]).apply(lambda p: pd.Series(dict(days=len(p), heat=(p.CRW_HOTSPOT >= 1).sum(), maxDHW=p.CRW_DHW.max(), c_none=p.c[p.CRW_HOTSPOT <= 0].mean(), c_warm=p.c[(p.CRW_HOTSPOT > 0) & (p.CRW_HOTSPOT < 1)].mean(), c_heat=p.c[p.CRW_HOTSPOT >= 1].mean(), max=p.c.max())), include_groups=False).round(2)
print("\nsummers with heat days, drifters dropped\n", y[y.heat > 0].to_string()); y.to_csv(O + "by_summer.csv")
