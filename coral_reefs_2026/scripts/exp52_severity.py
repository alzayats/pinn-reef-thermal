"""Aerial bleaching severity (Hughes et al. 2021, CC BY 4.0) at the study reefs against peak degree heating weeks from satellite, shallow and deep loggers.
Rule set before looking at results: nearest reef scored that year within 4 km of the loggers; categories 4 and 5 (2020 only) are both >60 % bleached and are merged."""
import numpy as np, pandas as pd; from scipy import stats
D = "data/depth_evidence/hughes2021/data/"; S = pd.read_csv("outputs/exp46/coast.csv").set_index("reef"); L = []
for y in (1998, 2002, 2016, 2017, 2020):
    d = pd.read_csv(f"{D}bleach_{y}.csv", encoding="latin1"); lon = np.degrees(np.arctan2(d.Y, d.X)); lat = -np.degrees(np.arccos(np.hypot(d.X, d.Y) / 6371))
    for r, s in S.iterrows():
        km = np.hypot((lat - s.lat) * 111.2, (lon - s.lon) * 111.2 * np.cos(np.radians(s.lat))); i = km.idxmin()
        if km[i] <= 4: L.append(dict(reef=r, summer=y, id=d.ReefID[i].strip(), km=km[i], score=min(d.score[i], 4)))
B = pd.DataFrame(L); X = pd.read_csv("outputs/exp46/dhw_shallow_all.csv")[["reef", "summer", "sat", "log"]]; P = pd.read_csv("outputs/exp39/D_dhw.csv").rename(columns={"sat": "sat2"})
Q = B.merge(X, how="left").merge(P[["reef", "summer", "dp", "sh"]], how="left").merge(S.coast_km.rename("coast").reset_index()); Q.to_csv("outputs/exp46/severity.csv", index=False)
print("scored reef-summers", len(Q), "with shallow loggers", Q["log"].notna().sum(), "with deep", Q.dp.notna().sum()); q = Q.dropna(subset=["log"]).copy(); print(q.round(1).to_string())
print(q.assign(c=q.score).groupby("c")[["sat", "log"]].agg(["mean", "median", "size"]).round(1).to_string())
def rho(d, k): return stats.spearmanr(d[k], d.score)[0]
def auc(d, k): a = d[d.score >= 3][k].to_numpy(); b = d[d.score < 3][k].to_numpy(); return np.mean((a[:, None] > b) + .5 * (a[:, None] == b))
rng = np.random.default_rng(0); R = q.reef.unique(); G = {r: g for r, g in q.groupby("reef")}
for f in (rho, auc):
    b = np.array([[f(z, "sat"), f(z, "log")] for z in (pd.concat([G[r] for r in rng.choice(R, len(R))]) for _ in range(1000))]); ci = lambda v: np.nanpercentile(v, [2.5, 97.5]).round(2); print(f.__name__, "sat %.2f" % f(q, "sat"), ci(b[:, 0]), "log %.2f" % f(q, "log"), ci(b[:, 1]), "log-sat", ci(b[:, 1] - b[:, 0]))
for y, g in q.groupby("summer"): print(y, len(g), "rho sat %.2f log %.2f" % (rho(g, "sat"), rho(g, "log")))
for n, g in (("<15 km", q[q.coast < 15]), (">=15 km", q[q.coast >= 15])): print(n, len(g), "rho sat %.2f log %.2f" % (rho(g, "sat"), rho(g, "log")), g.groupby(g.score >= 3)[["sat", "log"]].mean().round(1).to_dict())
for t in (4,): print("severe cases (>30 %):", (q.score >= 3).sum(), "satellite >=4:", ((q.score >= 3) & (q["sat"] >= t)).sum(), "logger >=4:", ((q.score >= 3) & (q["log"] >= t)).sum(), "| not severe:", (q.score < 3).sum(), "satellite >=4:", ((q.score < 3) & (q["sat"] >= t)).sum(), "logger >=4:", ((q.score < 3) & (q["log"] >= t)).sum())
d = Q.dropna(subset=["dp"]); print("\ndeep\n", d[["reef", "summer", "score", "sat", "sh", "dp"]].round(1).to_string())
# within-event comparison: ranks inside each event, pooled; reefs resampled, plus a permutation test of scores within events
def wy(d): z = d.groupby("summer")[["sat", "log", "score"]].rank(pct=True) - d.groupby("summer")[["sat", "log", "score"]].rank(pct=True).groupby(d.summer).transform("mean"); return np.array([np.corrcoef(z[k], z.score)[0, 1] for k in ("sat", "log")])
q = q.reset_index(drop=True); w = wy(q); b = np.array([wy(pd.concat([G[r] for r in rng.choice(R, len(R))], ignore_index=True)) for _ in range(1000)]); print("\nwithin event: sat %.2f %s log %.2f %s log-sat %.2f %s" % (w[0], np.nanpercentile(b[:, 0], [2.5, 97.5]).round(2), w[1], np.nanpercentile(b[:, 1], [2.5, 97.5]).round(2), w[1] - w[0], np.nanpercentile(b[:, 1] - b[:, 0], [2.5, 97.5]).round(2)))
p = np.array([wy(q.assign(score=q.groupby("summer").score.transform(lambda v: rng.permutation(v.to_numpy())))) for _ in range(1000)]); print("permutation P: sat %.3f log %.3f" % tuple((np.abs(p) >= np.abs(w)).mean(0)))
for n, k in (("without Sand Bank and Tydeman", ~q.reef.isin(["sand_bank_no7", "tydeman_cay"])), ("same reef only, <=2.5 km", q.km <= 2.5), ("without 1998, 2002", q.summer > 2002), ("offshore", q.coast >= 15)): print(n, k.sum(), wy(q[k].reset_index(drop=True)).round(2), "overall", round(rho(q[k], "sat"), 2), round(rho(q[k], "log"), 2))
# context: NOAA satellite heat stress published with the scores, all surveyed reefs, and at our reefs
A = []
for y in (1998, 2002, 2016, 2017, 2020): d = pd.read_csv(f"{D}bleach_{y}.csv", encoding="latin1"); d["dhw"] = d[[k for k in ("DHW_5km_max", "DHW_25km_max") if k in d][0]]; d["id"] = d.ReefID.str.strip(); A.append(d[["id", "score", "dhw"]].assign(summer=y))
A = pd.concat(A); print("\nall surveyed reefs", len(A), {y: round(stats.spearmanr(g.dhw, g.score, nan_policy="omit")[0], 2) for y, g in A.groupby("summer")}); z = q.merge(A.drop_duplicates(["id", "summer"])[["id", "summer", "dhw"]]); print("our reefs, satellite value published with the scores", len(z), "within event %.2f" % wy(z.drop(columns="sat").rename(columns={"dhw": "sat"}))[0], "overall %.2f" % rho(z, "dhw"))
