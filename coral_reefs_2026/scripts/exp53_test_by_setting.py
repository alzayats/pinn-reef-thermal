"""Final test, stored estimates only (nothing refitted): typical error by reef and by setting."""
import numpy as np, pandas as pd
O = "outputs/exp37/FINAL_"; F = pd.read_pickle(O + "rows.pkl").reset_index(drop=True); L = lambda p: np.load(O + p + ".npy").astype(float); F["pinn"] = F.lin + (L("pinn_old") + L("pinn_all")) / 2; C = pd.read_csv("outputs/exp46/coast.csv").set_index("reef").coast_km; F["km"] = F.reef.map(C); M = {"sst": "satellite", "lin": "line", "pinn": "pinn"}
for k in M: F["e_" + k] = (F[k] - F.y) ** 2
hot = F.anom >= 1; e = ["e_" + k for k in M]; rm = lambda g: np.sqrt(g[e].mean())
T = F.groupby("reef")[e].mean().pow(.5).join(F[hot].groupby("reef")[e].mean().pow(.5), rsuffix="_hot").join(F.groupby("reef").agg(n=("y", "size"), zmin=("z", "min"), zmax=("z", "max"), summers=("yr", "nunique"), km=("km", "first"))); print(T.sort_values("km").round(2).to_string())
for n, k in (("inshore <15 km", F.km < 15), ("offshore", F.km >= 15), ("hidden 0-3 m", F.z <= 3), ("hidden 3-10 m", (F.z > 3) & (F.z <= 10)), ("hidden >=15 m", F.z >= 15)):
    for h, j in (("all", k), ("hot", k & hot)): a = F[j].groupby("reef")[e].mean().pow(.5); print(f"{n:16s}{h:4s} reefs {len(a)} ", a.mean().round(3).to_dict(), "PINN best at", int((a.idxmin(axis=1) == "e_pinn").sum()))
