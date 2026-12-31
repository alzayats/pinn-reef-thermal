"""Loggers at 10 and 40 m at Great Detached and Tijou reefs (Frade et al. 2018; github.com/pimbongaerts/monitoring) by satellite heat stress, using the rules of the main analysis."""
import glob, numpy as np, pandas as pd
D = "data/depth_evidence/bongaerts/"; pd.set_option("display.width", 200); O = []
for k, n in (("grdet", "Great Detached"), ("tijou", "Tijou")):
    r = lambda v: pd.concat([pd.read_csv(f, skiprows=[1]) for f in sorted(glob.glob(D + f"sat/p_{k}_*_{v}.csv"))]); s = r("SST").merge(r("HOTSPOT"), how="left"); s["day"] = pd.to_datetime(s.time).dt.tz_localize(None).dt.normalize(); s = s.set_index("day"); h = (s.CRW_SST - s.CRW_HOTSPOT).dropna(); mmm = h.median(); print("\n", n, s.latitude.iloc[0], s.longitude.iloc[0], "MMM %.2f" % mmm, "spread %.3f" % h.std(), "days", len(s), s.CRW_SST.isna().sum())
    d = pd.read_csv(D + f"gbr_{k}.csv", encoding="utf-8-sig", low_memory=False); d["day"] = pd.to_datetime(d.Date, format="%d-%b-%y"); c = [x for x in d if x.endswith("m") and "_" in x and x[0].isupper() and x.split("_")[-1][:-1].isdigit()]; d["h"] = (d.Hour_in_year - 1) % 24
    p = d[d.day.between("2013-01-10", "2013-02-10")].dropna(subset=[c[0]]); print("records per day", d.groupby("day").size().median(), "first/last valid", {x: (str(d.day[d[x].notna()].min().date()), str(d.day[d[x].notna()].max().date())) for x in c if d[x].notna().any()}, "warmest record of the day (index)", p.groupby("day")[c[0]].apply(lambda v: v.to_numpy().argmax()).median())
    g = d.groupby("day")[c]; T = g.mean().where(g.count() >= 80); T["sst"] = s.CRW_SST; T = T.dropna(subset=["sst"]); T["summer"] = T.index.year + (T.index.month == 12); a, b = c[:2]; T["d"] = T[a] - T[b]; T["hs"] = T.sst - mmm
    w = T[T.index.month.isin([6, 7, 8])]; print("winter logger minus satellite", (w[a] - w.sst).mean().round(2), (w[b] - w.sst).mean().round(2), "10 minus 40", w.d.mean().round(2), w.d.count())
    q = T[T.index.month.isin([12, 1, 2, 3, 4])].dropna(subset=["d"])
    for y, x in q.groupby("summer"):
        o, h = x[x.hs <= 0], x[x.hs >= 1]; len(o) >= 5 and len(h) >= 5 and O.append(f"{n} Reef, 10 and 40\\,m & {y} & {o.d.mean():.2f} ({len(o)}) & {h.d.mean():.2f} ({len(h)}) & {h.d.mean() - o.d.mean():.2f} \\\\"); print(y, "days", len(x), "ordinary %d %.2f  heat %d %.2f  increase %.2f" % (len(o), o.d.mean(), len(h), h.d.mean(), h.d.mean() - o.d.mean()), "| on heat days logger-sat 10 m %.2f, 40 m %.2f; days at level 10 m %d 40 m %d of all" % ((h[a] - h.sst).mean(), (h[b] - h.sst).mean(), (x[a] >= mmm + 1).sum(), (x[b] >= mmm + 1).sum()))
    x = q[q.summer == 2016]; print(x.groupby(x.index.month)[[a, b, "sst", "d"]].mean().round(2).to_string())
    f = T[(T.index >= "2015-12-01") & (T.index <= "2016-05-18")]
    for v in ("sst", a, b): e = (f[v] - mmm).where(f[v] - mmm >= 1, 0); r = e.asfreq("D").fillna(0).rolling(84, min_periods=1).sum() / 7; print("  peak DHW", v, round(r.max(), 1), r.idxmax().date(), "missing days", int(f.asfreq("D")[v].isna().sum()))
    x = q[(q.summer == 2016)]; z = x[x[b] >= mmm + 1]; print("  days when 40 m at heat-stress level", len(z), "difference then", round(z.d.mean(), 2), "from", z.index.min(), "to", z.index.max())
open("outputs/tables/tabXC.tex", "w").write("\n".join(O))
