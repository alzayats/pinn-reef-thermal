"""Further numbers for the text; final-test estimates are the stored ones."""
import numpy as np, pandas as pd, sys; sys.path.insert(0, "scripts")
O = "outputs/exp37/FINAL_"; F = pd.read_pickle(O + "rows.pkl").reset_index(drop=True); L = lambda p: np.load(O + p + ".npy").astype(float); F["PINN"] = F.lin + (L("pinn_old") + L("pinn_all")) / 2; F["ridge"] = F.lin + L("ridge"); F = F.rename(columns=dict(sst="satellite", lin="line")); hot = F.anom >= 1
print("mean estimate minus measured, heat-stress hours, by hidden depth (equal weight per reef)")
for n, k in (("0-3", F.z <= 3), ("3-6", (F.z > 3) & (F.z <= 6)), ("6-10", (F.z > 6) & (F.z <= 10)), (">=15", F.z >= 15)):
    g = F[k & hot]; b = pd.DataFrame({m: (g[m] - g.y).groupby(g.reef).mean() for m in ("satellite", "line", "ridge", "PINN")}); print(n, len(b), b.mean().round(3).to_dict(), "PINN range", b.PINN.min().round(2), b.PINN.max().round(2))
H = pd.read_csv("outputs/exp46/dhw_hidden.csv"); print(H.columns.tolist()); print(H.head(3).to_string())
G = pd.read_pickle("outputs/exp46/gap_wind.pkl"); print(G.columns.tolist(), len(G))
A = H[(H.lev == "one") if "one" in set(H.lev) else (H.lev == H.lev.unique()[-1])]; print(H.lev.unique())
for lv in H.lev.unique():
    for n, k in (("0-6 m", H.z <= 6), ("6-10 m", (H.z > 6) & (H.z <= 10)), (">=15 m", H.z >= 15)):
        g = H[(H.lev == lv) & k & ((H.y >= 1) | (H.satellite >= 1))]; print(lv, n, "cases", len(g), "reefs", g.reef.nunique(), "measured %.1f" % g.groupby("reef").y.mean().mean(), "signed error", {m: round((g[m] - g.y).groupby(g.reef).mean().mean(), 2) for m in ("satellite", "line", "ridge", "PINN")})
G = G.sort_values(["reef", "summer", "day"]); W = pd.cut(G.wind, [0, 4, 6, 8, 99], labels=["<4", "4-6", "6-8", ">8"])
for n, k in (("ordinary", G.hs <= 0), ("heat", G.hs >= 1)): t = G[k].groupby(["reef", W[k]], observed=True).c.agg(["mean", "size"]); t = t[t["size"] >= 5]["mean"].unstack(); print("wind x", n, t.mean().round(2).to_dict(), "reefs", t.notna().sum().to_dict())
q = G[["reef", "summer", "day", "c"]].copy(); q["on"] = q.c >= .5; new = (q.reef != q.reef.shift()) | (q.day.diff() != pd.Timedelta(days=1)) | (q.on != q.on.shift()); q["run"] = new.cumsum(); r = q[q.on].groupby("run").size(); print("relief periods", len(r), "<=2 d %.2f" % (r <= 2).mean(), ">7 d %.2f" % (r > 7).mean(), "share of relief days in >7 d periods %.2f" % (r[r > 7].sum() / r.sum()), "max", r.max(), "median", r.median())
