"""ESM tables: 4-6 against 13-15 m loggers (tabX9), bleaching severity (tabXA), final test by reef (tabXB)."""
import numpy as np, pandas as pd, sys; sys.path.insert(0, "scripts"); import exp42_figures as F
M = "outputs/tables/"; NM = F.NM; w = lambda n, L: open(M + n + ".tex", "w").write("\n".join(L).replace("-0.0", "$-$0.0").replace("$-$0.00", "0.00"))
E = pd.read_pickle("outputs/exp46/ecorrap_daily.pkl"); D = pd.read_pickle("outputs/exp39/daily.pkl"); Q = E[~E.inst.str.contains("FR1D-RBR")].pivot_table(index="day", columns="site", values="T"); L = []; V = []
for a, c, n, r in (("OCDA_FR1S", "OCDA_FR1D", "Davies front slope 1, 4 and 13\\,m", "davies_reef"), ("OCDA_BA1S", "OCDA_BA1D", "Davies back reef 1, 5 and 15\\,m", "davies_reef"), ("PAPE_BA1S", "PAPE_BA1D", "Pelorus back reef 1, 6 and 14\\,m", "pandora_reef"), ("CBHE_FR2S", "CBHE_FR2D", "Heron front slope 2", "one_tree_island")):
    s = D[D.reef == r].drop_duplicates("day").set_index("day"); d = pd.DataFrame(dict(c=Q[a] - Q[c], hs=s.CRW_SST - s.MMM)).dropna(); d = d[d.index.month.isin([12, 1, 2, 3, 4])]; d["s"] = d.index.year + (d.index.month >= 7)
    for k, g in d.groupby("s"):
        o, h = g.c[g.hs <= 0], g.c[g.hs >= 1]
        if min(len(o), len(h)) >= 5: V.append((r, k, h.mean() - o.mean())); L.append(f"{n} & {k} & {o.mean():.2f} ({len(o)}) & {h.mean():.2f} ({len(h)}) & {h.mean() - o.mean():.2f} \\\\")
w("tabX9", L); print("\n".join(L)); print(E[E.site.isin(["CBHE_FR2S", "CBHE_FR2D", "PAPE_BA1S", "PAPE_BA1D", "OCDA_FR1S", "OCDA_FR1D", "OCDA_BA1S", "OCDA_BA1D"])].inst.unique())
q = pd.read_csv("outputs/exp46/severity.csv").dropna(subset=["log"]); q["o"] = q.reef.map({r: i for i, r in enumerate(F.T.index)}); C = ["$<$1", "1--10", "10--30", "30--60", "$>$60"]
w("tabXA", [f"{NM[t.reef]} & {t.summer} & {C[int(t.score)]} & {t['sat']:.1f} & {t['log']:.1f} \\\\" for _, t in q.sort_values(["summer", "o"]).iterrows()])
P = "outputs/exp37/FINAL_"; X = pd.read_pickle(P + "rows.pkl").reset_index(drop=True); l = lambda p: np.load(P + p + ".npy").astype(float); X["pinn"] = X.lin + (l("pinn_old") + l("pinn_all")) / 2; hot = X.anom >= 1; K = pd.read_csv("outputs/exp46/coast.csv").set_index("reef").coast_km; rm = lambda g: [np.sqrt(((g[k] - g.y) ** 2).mean()) for k in ("sst", "lin", "pinn")]; L = []
for r in K.loc[X.reef.unique()].sort_values().index: g = X[X.reef == r]; L.append(f"{NM[r]} & {'$<$5' if K[r] < 5 else round(K[r])} & " + " & ".join(f"{v:.2f}" for v in rm(g) + rm(g[g.anom >= 1])) + r" \\")
L.append(r"\midrule")
for n, k in (("Within 15\\,km of the mainland (4 reefs)", X.reef.map(K) < 15), ("Farther offshore (3 reefs)", X.reef.map(K) >= 15), ("Hidden logger at 0--3\\,m (6 reefs)", X.z <= 3), ("Hidden logger at 3--10\\,m (7 reefs)", (X.z > 3) & (X.z <= 10)), ("Hidden logger at $\\geq$15\\,m (3 reefs)", X.z >= 15)): L.append(f"{n} & & " + " & ".join(f"{v:.2f}" for j in (k, k & hot) for v in np.mean([rm(g) for _, g in X[j].groupby("reef")], axis=0)) + r" \\")
w("tabXB", L); print("\n".join(L))
