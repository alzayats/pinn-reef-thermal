"""Hidden-logger rows for the 13 development reefs (or the 7 locked ones, opened once): same QC and same row builder as exp20/21/32, any reef.
usage: exp36_data.py dev|LOCKED [reef keys...]  -> outputs/exp36/{dev,LOCKED}_{rows,grids}.pkl, qc_{...}.csv"""
import contextlib, glob, io, os, runpy, sys, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); N = R + "/data/new_reefs/"; O = R + "/outputs/exp36/"; CAP = int(os.getenv("CAP", 20000))
DEV = ["lagoon_reef", "raine_island", "turner_cay", "havannah_island", "john_brewer", "one_tree_island", "pandora_reef", "peak_island", "shute_and_tancred_islands"]; OLD = ["davies_reef", "kelso_reef", "myrmidon_reef", "rib_reef"]
LOCK = ["east_cay", "sand_bank_no7", "tydeman_cay", "geoffrey_bay", "north_keppel_island", "pelican_island", "snapper_island_north"]
def sat(r):
    """daily SST, DHW and the summer maximum (MMM) derived from days on which DHW leaves zero: DHW = (SST - MMM) / 7"""
    f = lambda k, v: pd.concat([pd.read_csv(x, skiprows=[1]) for x in sorted(glob.glob(f"{N}sat/{r}_{k}_*.csv"))]).assign(day=lambda d: pd.to_datetime(d.time.str[:10])).drop_duplicates("day").set_index("day")[v]
    s = pd.concat([f("anal", "analysed_sst").rename("CRW_SST"), f("degr", "degree_heating_week").rename("CRW_DHW")], axis=1).sort_index(); s = s.asfreq("D"); m = (s.CRW_SST - 7 * s.CRW_DHW)[(s.CRW_DHW > 0) & (s.CRW_DHW.shift(1) == 0)]
    print(f"{r}: SST days {s.CRW_SST.notna().sum()} {s.index.min().date()}..{s.index.max().date()} missing {s.CRW_SST.isna().sum()} | MMM {m.median():.2f} (sd {m.std():.3f}, n {len(m)})"); return s.assign(MMM=m.median(), reef=r).reset_index()
def loggers(r, S):
    """hourly means after the QC rule of the four original reefs (90-day blocks vs the reef's other loggers, 0.75 C, whole deployment out if > 25 % of blocks fail)"""
    P = pd.read_csv(N + "depths.csv"); P = P[(P.key == r) & P.depth.between(.5, 30)]; nm = lambda s: s.replace("/", "_").replace(" ", "_")
    H = pd.concat([pd.read_csv(f) for s in P.series.unique() for f in glob.glob(f"{N}hourly/{nm(s)}_[12]*.csv")]); H["time"] = pd.to_datetime(H.time, utc=True); H = H.merge(P[["deployment_id", "depth"]], on="deployment_id").rename(columns={"deployment_id": "file"})
    H["day"] = (H.time + pd.Timedelta(hours=10)).dt.tz_localize(None).dt.floor("D"); D = H.groupby(["file", "series", "depth", "day"]).temperature.agg(T="mean", n="size").reset_index(); D = D[D.n >= 20]; g = D.groupby("file").day; D = D[(D.day - g.transform("min") >= pd.Timedelta(days=2)) & (g.transform("max") - D.day >= pd.Timedelta(days=2))]
    D = D.merge(S[["day", "CRW_SST"]].dropna(), on="day"); D["e"] = D["T"] - D.CRW_SST; D["q"] = D.day.dt.to_period("Q"); D["b"] = D.groupby("file").day.transform(lambda x: (x - x.min()).dt.days // 90)
    qm = D.groupby(["q", "file"]).e.median().groupby("q").agg(["median", "size"]); sm = D.groupby(D.q.dt.quarter).e.median(); D["ref"] = [qm.at[q, "median"] if qm.at[q, "size"] >= 3 else sm[q.quarter] for q in D.q]
    B = D.groupby(["series", "file", "b"]).agg(z=("depth", "first"), start=("day", "min"), dev=("e", "median"), ref=("ref", "median")).reset_index(); B["bad"] = (B.dev - B.ref).abs() > .75; B["reject"] = B.groupby("file").bad.transform("mean") > .25; B.insert(0, "reef", r)
    G = D.merge(B[["file", "b", "bad", "reject"]], on=["file", "b"]); G = G[~G.bad & ~G.reject]; print(f"   days {len(D)} kept {len(G)} ({100 * len(G) / len(D):.1f} %), deployments {B.file.nunique()} rejected {B[B.reject].file.nunique()}"); return H.merge(G[["file", "day"]], on=["file", "day"]), B
def weather(r):
    w = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{N}era5/{r}_*.csv") or glob.glob(f"{R}/outputs/exp29/era5/{r.split('_')[0]}_*.csv"))]).drop_duplicates("time"); w["t"] = pd.to_datetime(w.time).astype("datetime64[s]").astype("int64"); return w.reset_index(drop=True)
def trailing(w):   # same trailing means as exp29_model.weather()
    s = w.wind_speed_10m; to = np.deg2rad(w.wind_direction_10m + 180); al, cr = s * np.cos(to - np.deg2rad(140)), s * np.cos(to - np.deg2rad(230)); m = lambda x, d: x.rolling(24 * d, min_periods=12 * d).mean()
    return pd.DataFrame(dict(t=w.t, al1=m(al, 1) / 5, al3=m(al, 3) / 5, al7=m(al, 7) / 5, dal=(m(al, 3) - m(al, 3).shift(72)) / 5, cr3=m(cr, 3) / 5, sp1=m(s, 1) / 5, sp7=m(s, 7) / 5, sp3c=m(s**3, 3) / 500, sw1=m(w.shortwave_radiation, 1) / 250, sw3=m(w.shortwave_radiation, 3) / 250, air=m(w.temperature_2m, 1)))
def rows(r, h, s, w, rng):
    """one row = one hour, one hidden depth, nearest loggers above/below (more than 1 m away), for all / 2 / 1 loggers available (exp32_data.py)"""
    P = h.assign(z=(h.depth * 2).round() / 2).pivot_table(index="time", columns="z", values="temperature").asfreq("h"); A = P.to_numpy(); Z = P.columns.to_numpy(float); idx = P.index; hh = idx.as_unit("s").asi8; out = []
    ts = (pd.to_datetime(s.day).dt.tz_localize("UTC") + pd.Timedelta(hours=12)).dt.as_unit("s").astype("int64"); sst = np.interp(hh, ts, s.CRW_SST.interpolate()); dhw = np.interp(hh, ts, s.CRW_DHW.ffill().fillna(0)); M = s.MMM.iloc[0]; tw = w.t.to_numpy(); to = np.deg2rad(w.wind_direction_10m + 180); gi = lambda v: np.interp(hh, tw, v)
    off = pd.DataFrame(A - sst[:, None]).interpolate(limit_direction="both").to_numpy()   # gaps: carry the logger-satellite difference
    grid = dict(T=(off + sst[:, None]).astype("f4"), Z=Z, sst=sst.astype("f4"), wind=gi(w.wind_speed_10m).astype("f4"), al=gi(w.wind_speed_10m * np.cos(to - np.deg2rad(140))).astype("f4"), sw=gi(w.shortwave_radiation).astype("f4"), ta=gi(w.temperature_2m).astype("f4"), hour=((hh // 3600 + 10) % 24).astype("f4"))
    d = lambda x, k: (np.roll(x, -k, 0) - np.roll(x, k, 0)) / (2 * k); roll = P.rolling(25, center=True, min_periods=13).mean().to_numpy(); d3, d12 = d(A, 3), d(A, 12); sd = d(sst, 12); s7 = sst - np.roll(sst, 168); loc = idx + pd.Timedelta(hours=10); hr = loc.hour.to_numpy(); doy = loc.dayofyear.to_numpy(); yr = loc.year.to_numpy() + (loc.month.to_numpy() >= 7)
    for j, z in enumerate(Z):
        far = np.abs(Z - z) > 1.0; t = np.where(~np.isnan(A[:, j]))[0]; t = t[(t > 200) & (t < len(A) - 13) & (hh[t] > tw[0] + 8 * 86400) & (hh[t] < tw[-1])]; t = rng.choice(t, min(len(t), CAP), replace=False)
        for lev in ("all", "2", "1"):
            C = ~np.isnan(A[t]) & far
            if lev != "all": q = np.where(C, rng.random(C.shape), 9); C &= q <= np.sort(q, 1)[:, [min(int(lev), len(Z)) - 1]]
            ok = C.any(1); c, i = C[ok], t[ok]
            if not len(i): continue
            up = np.where(c & (Z < z), Z, -1).argmax(1); hu = (c & (Z < z)).any(1); lo = np.where(c & (Z > z), Z, 99).argmin(1); hl = (c & (Z > z)).any(1); g = lambda X, k, has, alt: np.where(has, X[i, k], alt); n = np.arange(len(i))
            cu = c & (Z < z); cu[n, up] = False; cl = c & (Z > z); cl[n, lo] = False; u2 = np.where(cu, Z, -1).argmax(1); l2 = np.where(cl, Z, 99).argmin(1); h2, k2 = cu.any(1), cl.any(1)
            out.append(pd.DataFrame(dict(reef=r, t=hh[i], i=i, cu=np.where(hu, up, -1), cl=np.where(hl, lo, -1), gu=np.where(h2, (A[i, up] - A[i, u2]) / (Z[up] - Z[u2] + 1e-9), 0.), h2=h2, gl=np.where(k2, (A[i, l2] - A[i, lo]) / (Z[l2] - Z[lo] + 1e-9), 0.), k2=k2, yr=yr[i], lev=lev, z=z, y=A[i, j], hu=hu, hl=hl, za=np.where(hu, Z[up], 0.), Ta=g(A, up, hu, sst[i]), a3=g(d3, up, hu, sd[i]), a12=g(d12, up, hu, sd[i]), ar=g(A - roll, up, hu, 0.),
                zb=np.where(hl, Z[lo], 30.), Tb=g(A, lo, hl, np.nan), b3=g(d3, lo, hl, np.nan), b12=g(d12, lo, hl, np.nan), br=g(A - roll, lo, hl, np.nan), sst=sst[i], sd=sd[i], s7=s7[i], dhw=dhw[i], anom=sst[i] - M, hr=hr[i], doy=doy[i])))
    D = pd.concat(out); D["lin"] = np.where(D.hl, D.Ta + (D.Tb - D.Ta) * (D.z - D.za) / (D.zb - D.za), D.Ta); D = D[~D[["a3", "a12", "ar"]].isna().any(axis=1) & ~(D.hl & D[["b3", "b12", "br"]].isna().any(axis=1))]
    D = D.merge(trailing(w), on="t", how="left"); D["dTa"] = (D.air - D.sst) / 3; n0 = len(D); D = D.drop(columns="air").dropna(subset=["al7", "dal", "sp7", "sw3", "dTa"]); print(f"   rows {len(D)} (no weather: {n0 - len(D)}), depths {list(Z)}"); return D, grid
def original():
    """the four original reefs, already cleaned with the same rule plus the named drifters (exp21)"""
    c = O + "original_hourly.pkl"
    if not os.path.exists(c):
        with contextlib.redirect_stdout(io.StringIO()): m = runpy.run_path(R + "/scripts/exp21_sensitivity.py")
        pd.to_pickle((m["H"].merge(m["V"]["0.75 + drop drifters"][["file", "day"]].drop_duplicates(), on=["file", "day"])[["reef", "time", "depth", "temperature"]], m["S"]), c)
    return pd.read_pickle(c)
if __name__ == "__main__":
    what = sys.argv[1]; assert what in ("dev", "LOCKED"); assert not (what == "LOCKED" and os.path.exists(O + "LOCKED_rows.pkl")), "locked reefs already opened"; keys = sys.argv[2:] or (OLD + DEV if what == "dev" else LOCK); assert what == "LOCKED" or not set(keys) & set(LOCK)
    out, grids, Q = [], {}, []
    for r in keys:
        if r in OLD: h, S = original(); h, s = h[h.reef == r], S[S.reef == r].sort_values("day"); print(r)
        else: s = sat(r); h, B = loggers(r, s); Q.append(B)
        D, grids[r] = rows(r, h, s, weather(r), np.random.default_rng(0)); out.append(D)
    D = pd.concat(out).reset_index(drop=True); D.to_pickle(O + what + "_rows.pkl"); pd.to_pickle(grids, O + what + "_grids.pkl"); 
    if Q: pd.concat(Q).to_csv(O + f"qc_{what}.csv", index=False)
    D["case"] = np.where(~D.hl, "below", np.where(D.hu, "between", "above")); print(D.groupby(["reef", "case"]).size().unstack(fill_value=0).to_string()); print("line RMSE\n", ((D.y - D.lin) ** 2).groupby([D.reef, D.case]).mean().pow(.5).unstack().round(3).to_string())
