"""Development reefs only: do our hourly means agree with AIMS's own daily means, is the clock UTC, and is any logger-year missing?"""
import glob, json, os, sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/data/new_reefs/"; DEV = ["Lagoon Reef", "Raine Island", "Turner Cay", "Havannah Island", "John Brewer", "One Tree Island", "Pandora Reef", "Peak Island", "Shute and Tancred Islands"]
def rd(f): return pd.read_csv(f)
if __name__ == "__main__":
    P = pd.read_csv(O + "depths.csv"); P = P[P.site.isin(DEV)]; nm = lambda s: s.replace("/", "_").replace(" ", "_")
    F = [f for s in P.series.unique() for f in glob.glob(f"{O}hourly/{nm(s)}_[12]*.csv")]
    with ProcessPoolExecutor(8) as ex: H = pd.concat(ex.map(rd, F)); C = pd.concat(ex.map(rd, [f for s in P.series.unique() for f in glob.glob(f"{O}daily/{nm(s)}.csv")]))
    H["time"] = pd.to_datetime(H.time, utc=True); H = H.merge(P[["deployment_id", "depth"]].drop_duplicates("deployment_id"), on="deployment_id"); print("hourly rows", len(H), "duplicates", H.duplicated(["deployment_id", "time"]).sum())
    C["day"] = pd.to_datetime(C.time); C = C[C.qc_count > 0]
    for off in (0, 10):
        d = H.assign(day=(H.time + pd.Timedelta(hours=off)).dt.tz_localize(None).dt.floor("D")).groupby(["deployment_id", "day"]).apply(lambda x: pd.Series(dict(T=np.average(x.temperature, weights=x.n), n=x.n.sum())), include_groups=False).reset_index() if False else None
        X = H.assign(day=(H.time + pd.Timedelta(hours=off)).dt.tz_localize(None).dt.floor("D"), s=H.temperature * H.n).groupby(["deployment_id", "day"])[["s", "n"]].sum().reset_index(); q = C.merge(X, on=["deployment_id", "day"], how="left"); e = q.s / q.n - q.qc_val
        print(f"day = UTC+{off}: daily rows {len(q)}, no hourly match {q.n.isna().sum()}, |diff| median {e.abs().median():.4f} p99 {e.abs().quantile(.99):.3f} max {e.abs().max():.2f}, count equal {(q.n == q.qc_count).mean():.3f}")
        if off == 0: m = q[q.n.isna()].groupby(["site", "series", q.day.dt.year]).size(); print(m.sort_values(ascending=False).head(15).to_string())
    h = H.assign(hr=(H.time.dt.hour + 10) % 24, a=H.temperature - H.groupby(["deployment_id", H.time.dt.floor("D")]).temperature.transform("mean")); t = h[h.depth <= 6].groupby(["site", "hr"]).a.mean().unstack(0); print("local hour of daily maximum\n", t.idxmax().to_string())
    H.to_pickle(O + "hourly_dev.pkl")
