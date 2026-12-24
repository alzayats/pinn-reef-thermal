"""Development comparison on whole reefs left out (5 groups of reefs x 3 groups of years: tested reefs AND years are never trained on).
usage: [env settings] exp36_run.py MODE SEED [SEED...]   MODE = mem|anch|ridge|gb   settings: exp32_model's (FE DROP SHR WD STEPS TAG), ALPHA (ridge), IT LF MS (trees)
Score = 100 * (1 - mean over reefs of RMSE / mean over reefs of the line's RMSE); every reef counts the same."""
import os, sys, time, importlib.util, numpy as np, pandas as pd, torch
for k, v in dict(FE="old", DROP=".3", SHR=".05", WD="16", STEPS="1000").items(): os.environ.setdefault(k, v)   # settings of the current final model
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = R + "/outputs/exp36/"; sp = importlib.util.spec_from_file_location("m36", R + "/scripts/exp36_model.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
GROUPS = [["davies_reef", "havannah_island", "turner_cay"], ["kelso_reef", "pandora_reef", "one_tree_island"], ["myrmidon_reef", "peak_island", "john_brewer"], ["rib_reef", "shute_and_tancred_islands", "lagoon_reef"], ["raine_island"]]   # deep and shallow reefs spread over the groups
E = lambda k, d: type(d)(os.getenv(k, d))
def tabo(mode, seed, X, y, case, w, tr, te, g):
    """same instrument-offset treatment for the rivals: fit, take shrunken mean residual per layout and summer out of the target, refit (3 rounds)"""
    k = E("OFF", 0.); y2 = y.copy()
    if k:
        for _ in range(2):
            sub = np.random.default_rng(9).choice(tr, min(len(tr), 400000), replace=False); e = pd.Series(y[sub] - tab(mode, seed, X, y2, case, w, tr, sub)).groupby(g[sub]).mean() / (1 + 2 * k); y2 = y.copy(); y2[tr] -= pd.Series(g[tr]).map(e).fillna(0).to_numpy()   # same shrinkage as penalty k in the network's loss
    return tab(mode, seed, X, y2, case, w, tr, te)
def tab(mode, seed, X, y, case, w, tr, te):
    from sklearn.linear_model import Ridge; from sklearn.preprocessing import StandardScaler; from sklearn.ensemble import HistGradientBoostingRegressor as GB
    if mode == "ridge":
        p = np.zeros(len(te))
        for c in range(3):
            a, b = tr[case[tr] == c], case[te] == c
            if b.any(): sc = StandardScaler().fit(X[a]); p[b] = Ridge(E("ALPHA", 1.)).fit(sc.transform(X[a]), y[a], w[a] / w[a].mean()).predict(sc.transform(X[te][b]))
        return p
    i = np.random.default_rng(seed).choice(tr, 400000, p=w[tr] / w[tr].sum()); return GB(max_iter=E("IT", 100), learning_rate=.06, max_leaf_nodes=E("LF", 15), min_samples_leaf=E("MS", 300), l2_regularization=5., random_state=seed).fit(X[i], y[i]).predict(X[te])
def score(D, y, P, name):
    reef = D.reef.to_numpy(); rs = np.unique(reef); rm = lambda e, q: np.sqrt((e[q] ** 2).mean()); case = np.where(~D.hl, "below", np.where(D.hu, "between", "above")); lev = D.lev.to_numpy()
    def g(q): k = [(reef == r) & q for r in rs]; k = [a for a in k if a.sum() >= 500]; return 100 * (1 - np.mean([rm(y - P, a) for a in k]) / np.mean([rm(y, a) for a in k])) if k else np.nan
    print(f"{name}: all {g(True):.1f} | " + " ".join(f"{c} {g(case == c):.1f}" for c in ("above", "between", "below")) + f" | 1 logger {g(lev == '1'):.1f} 2 {g(lev == '2'):.1f} all {g(lev == 'all'):.1f} | heat {g(D.anom.to_numpy() >= 1):.1f} |", {r[:5]: round(float(100 * (1 - rm(y - P, reef == r) / rm(y, reef == r))), 1) for r in rs}, flush=True)
if __name__ == "__main__":
    mode, seeds = sys.argv[1], [int(x) for x in sys.argv[2:]] or [0]; t0 = time.time(); torch.set_num_threads(4); D = pd.read_pickle(O + "dev_rows.pkl"); D = D.sample(frac=1 / 3, random_state=0).sort_index().reset_index(drop=True) if E("FAST", 1) else D; X, d, S = m.prep(D); y = (D.y - D.lin).to_numpy(); reef, fold = D.reef.to_numpy(), D.yr.to_numpy() % 3; case = np.where(~D.hl, 2, np.where(D.hu, 1, 0)); Q = np.zeros(len(D))
    for seed in seeds:
        P = np.zeros(len(D))
        for G in GROUPS:
            for k in range(3):
                te = np.where(np.isin(reef, G) & (fold == k))[0]; tr = np.where(~np.isin(reef, G) & (fold != k))[0]
                if not len(te): continue
                w = np.zeros(len(D)); n = pd.Series(reef[tr]); w[tr] = 1 / n.map(n.value_counts()).to_numpy()
                if mode in ("ridge", "gb"): P[te] = tabo(mode, seed, X, y, case, w, tr, te, d["g"].cpu().numpy())
                else: i = np.random.default_rng(seed).choice(tr, 700000, p=w[tr] / w[tr].sum()); P[te] = m.apply(m.fit(mode, seed, d, S, torch.tensor(i, device="cuda")), d, torch.tensor(te, device="cuda"))
        np.save(f"{O}dev_{mode}{m.TAG}_{seed}.npy", P.astype("f4")); Q += P / len(seeds); score(D, y, P, f"{mode}{m.TAG} seed {seed} ({time.time() - t0:.0f} s)")
    if len(seeds) > 1: score(D, y, Q, f"{mode}{m.TAG} mean of {len(seeds)}")
