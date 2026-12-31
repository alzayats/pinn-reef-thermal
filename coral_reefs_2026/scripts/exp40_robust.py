"""Does the wider shallow-deep gap on heat-stress days survive other choices? Same-summer difference heat (SST >= MMM+1) minus ordinary (SST <= MMM), 0-6 vs >= 15 m, Dec-Apr."""
import contextlib, io, os, sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import exp36_data as e, exp39_bleaching_depth as x
NINE = ["davies_reef", "kelso_reef", "myrmidon_reef", "rib_reef", "lagoon_reef", "raine_island", "turner_cay", "east_cay", "sand_bank_no7"]
def night(r):
    with contextlib.redirect_stdout(io.StringIO()):
        if r in e.OLD: h, S = e.original(); h = h[h.reef == r]
        else: h, _ = e.loggers(r, e.sat(r))
    t = h.time + pd.Timedelta(hours=10); h = h.assign(day=t.dt.tz_localize(None).dt.floor("D"))[t.dt.hour < 6]; return x.drop_bad(h.groupby(["depth", "day"]).temperature.agg(T="mean", n="size").reset_index().query("n >= 5").assign(reef=r))
def raw(r):   # no quality rule at all: AIMS's own flags only
    P = pd.read_csv(e.N + "depths.csv"); P = P[(P.key == r) & P.depth.between(.5, 30)]; import glob; nm = lambda s: s.replace("/", "_").replace(" ", "_"); H = pd.concat([pd.read_csv(f) for s in P.series.unique() for f in glob.glob(f"{e.N}hourly/{nm(s)}_[12]*.csv")]).merge(P[["deployment_id", "depth"]], on="deployment_id"); H["day"] = (pd.to_datetime(H.time, utc=True) + pd.Timedelta(hours=10)).dt.tz_localize(None).dt.floor("D"); return H.groupby(["depth", "day"]).temperature.agg(T="mean", n="size").reset_index().query("n >= 20").assign(reef=r)
def extra(P, hot=None, months=False):
    h = np.select([P.hs >= 1, P.hs <= 0], ["heat", "none"], "") if hot is None else hot; k = ["reef", "summer"] + (["mo"] if months else []); y = P.assign(h=h, mo=P.day.dt.month)[h != ""].groupby(k + ["h"]).c.agg(["mean", "size"]).unstack(); n = 3 if months else 5; y = y[(y["size"]["heat"] >= n) & (y["size"]["none"] >= n)]["mean"]; return (y.heat - y.none).groupby(["reef", "summer"]).mean().rename("v").reset_index()
if __name__ == "__main__":
    D = x.data(); D = D[D.hot & D.reef.isin(NINE)]; G = lambda d: x.gap(d, (0, 6), (15, 27)); B = G(D); s = D[["reef", "day", "hs", "summer"]].drop_duplicates(["reef", "day"]); show = lambda n, q: print(f"{n:38s}", {k: round(float(v), 2) for k, v in x.boot(q, "v").items()}, "positive", int((q.v > 0).sum())); show("main", extra(B))
    with ProcessPoolExecutor(7) as ex: N = pd.concat(ex.map(night, NINE)); W = pd.concat(ex.map(raw, NINE[4:]))
    show("night only (0-6 h)", extra(G(N.merge(s, on=["reef", "day"])))); show("5 new reefs, only AIMS flags", extra(G(W.merge(s, on=["reef", "day"])))); show("5 new reefs, main", extra(B[B.reef.isin(NINE[4:])])); show("same month and summer", extra(B, months=True)); show("without Rib", extra(B[B.reef != "rib_reef"]))
    for z in (3, 5): show(f"shallow only {'0-3' if z == 3 else '4-6'} m", extra(x.gap(D, (0, 3) if z == 3 else (4, 6), (15, 27))))
    q = extra(B); yrs = {k: v.v.to_numpy() for k, v in q.groupby("summer")}; K = list(yrs); b = [np.concatenate([yrs[k] for k in x.rng.choice(K, len(K))]).mean() for _ in range(4000)]; print("resampling calendar years: mean %.2f [%.2f, %.2f], years %d" % (q.v.mean(), *np.percentile(b, [2.5, 97.5]), len(K)))
    # selection check: SST noise on the day itself cannot pick heat days if they are chosen from SST 7 days earlier
    A = x.data(); u = A[["reef", "day", "hs"]].drop_duplicates(["reef", "day"]); u = u.assign(day=u.day + pd.Timedelta(days=7)).rename(columns={"hs": "h7"}); M = A[A.hot].merge(u, on=["reef", "day"]); M["d"] = M["T"] - M.CRW_SST
    for n, c in (("same-day SST", "hs"), ("SST 7 days earlier", "h7")):
        k = M[M[c] >= 1].groupby(["bin", "reef", "summer"]).d.agg(["mean", "size"]).reset_index(); k = k[k["size"] >= 5]; print("logger minus satellite on heat days chosen by", n, {b: round(float(x.boot(g, "mean", 200)["mean"]), 2) for b, g in k.groupby("bin") if g.reef.nunique() >= 3})
    P = B.merge(u, on=["reef", "day"]); show("heat days chosen by SST 7 days earlier", extra(P, np.select([P.h7 >= 1, P.h7 <= 0], ["heat", "none"], "")))
