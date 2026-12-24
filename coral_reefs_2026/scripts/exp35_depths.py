"""Blank AIMS depths, all 16 reefs, metadata only: use the depth in the series name (JBRCHS9M = 9 m), else the median of the series' other deployments if those agree within 1 m; otherwise the deployment stays out."""
import json, os, re, pandas as pd
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/data/new_reefs/"; keys = set(pd.read_csv(O + "reefs.csv").key)
P = pd.DataFrame(json.load(open(O + "deployments.json"))); P["key"] = P.site.str.lower().str.replace(" ", "_"); P = P[P.key.isin(keys) & (P.parameter == "Water Temperature") & (P.qc_obs > 0)].copy()
def fill(r):
    if pd.notna(r.depth): return r.depth, "given"
    m = re.search(r"(\d+(?:\.\d+)?)M$", r.series)
    if m: return float(m[1]), "name"
    k = P[(P.series == r.series) & P.depth.notna()].depth
    return (k.median(), "series") if len(k) and k.max() - k.min() <= 1 else (float("nan"), "unknown")
P[["depth", "source"]] = [fill(r) for r in P.itertuples()]; P.to_csv(O + "depths.csv", index=False)
if __name__ == "__main__":
    print(P.groupby("source").agg(deployments=("depth", "size"), readings=("qc_obs", "sum"))); print(P[P.source != "given"][["site", "series", "deployment_id", "time_coverage_start", "time_coverage_end", "depth", "source", "qc_obs"]].to_string(index=False))
    q = P[P.depth.notna() & (P.source == "given") & P.series.str.contains(r"\d+M$")]; print("name vs given depth, max gap", (q.depth - q.series.str.extract(r"(\d+)M$")[0].astype(float)).abs().max(), "n", len(q))
