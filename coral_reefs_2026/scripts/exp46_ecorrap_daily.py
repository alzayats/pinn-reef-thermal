"""Daily mean temperature of the EcoRRAP loggers (AIMS; NetCDF files in data/depth_evidence/ecorrap) -> outputs/exp46/ecorrap_daily.pkl"""
import glob, re, h5py, numpy as np, pandas as pd
R = []
for f in sorted(glob.glob("data/depth_evidence/ecorrap/*.nc")):
    with h5py.File(f) as h:
        t = h["TIME"][:]; T = h["TEMP"][:].ravel(); q = h["TEMP_quality_control"][:].ravel() if "TEMP_quality_control" in h else np.ones(len(T)); g = lambda n: float(np.ravel(h[n][()])[0]) if n in h else np.nan
        s = re.search(r"_([A-Z]{4})_([A-Z0-9]+)_FV01_(.+?)_END", f); d = pd.Series(np.where((T > 10) & (T < 40) & (q <= 2), T, np.nan), index=pd.Timestamp("1950-01-01") + pd.to_timedelta(t, unit="D")); d = d[d.index > "2000"].dropna()
        day = (d.index + pd.Timedelta(hours=10)).floor("D"); n = d.groupby(day).size(); m = d.groupby(day).mean()[n >= .8 * n.median()]   # local days with at least 80 % of the usual readings
        R.append(m.rename("T").rename_axis("day").reset_index().assign(site=s[1] + "_" + s[2], inst=s[3], nom=g("NOMINAL_DEPTH"), lat=g("LATITUDE"), lon=g("LONGITUDE")))
pd.concat(R).to_pickle("outputs/exp46/ecorrap_daily.pkl")
