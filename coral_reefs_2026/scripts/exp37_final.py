"""One-time test on the 7 locked reefs (rules: paper/revision/new_reef_test_protocol.md).   exp37_final.py PART rehearse|FINAL     PART = pinn_old|pinn_all|current|net_old|net_all|trees|ridge
Trained on the 13 development reefs only; for each third of the summers, only the other two thirds are used, so tested reefs AND summers are unseen. 5 runs averaged.
rehearse: three development reefs (group 0) play the locked ones. Each PART writes outputs/exp37/{what}_{PART}.npy and refuses to overwrite a FINAL file."""
import os, sys, time; part, what = sys.argv[1], sys.argv[2]
CFG = dict(pinn_old=("mem", dict(DROP=".1", OFF=".1", FE="old")), pinn_all=("mem", dict(DROP=".1", OFF=".1", FE="all")), current=("mem", dict(DROP=".3", FE="old")), net_old=("anch", dict(DROP=".1", OFF=".1", FE="old")), net_all=("anch", dict(DROP=".1", OFF=".1", FE="all")),
           trees=("gb", dict(OFF=".03", LF="31", FE="old")), ridge=("ridge", dict(OFF=".1", ALPHA="1e5", FE="all")))
mode, env = CFG[part]; os.environ.update(env, GRIDS=what)
import numpy as np, pandas as pd, torch, exp36_run as r36
m, O, OUT = r36.m, r36.O, r36.R + "/outputs/exp37/"; os.makedirs(OUT, exist_ok=True); f = f"{OUT}{what}_{part}.npy"; assert not (what == "FINAL" and os.path.exists(f)), "already run"
D = pd.read_pickle(O + "dev_rows.pkl")
if what == "FINAL": T = pd.read_pickle(O + "LOCKED_rows.pkl"); assert not set(T.reef) & set(D.reef); D["test"], T["test"] = False, True; D = pd.concat([D, T]).reset_index(drop=True)
else: D["test"] = D.reef.isin(r36.GROUPS[0])
t0 = time.time(); torch.set_num_threads(4); X, d, S = m.prep(D); y = (D.y - D.lin).to_numpy(); reef, fold, test = D.reef.to_numpy(), D.yr.to_numpy() % 3, D.test.to_numpy(); case = np.where(~D.hl, 2, np.where(D.hu, 1, 0)); P = np.zeros(len(D)); g = d["g"].cpu().numpy(); d["y"][torch.tensor(test, device="cuda")] = float("nan")   # answers of the tested reefs are not available to training
yt = np.where(test, np.nan, y); seeds = [0] if mode == "ridge" else range(5)
for k in range(3):
    tr, te = np.where(~test & (fold != k))[0], np.where(test & (fold == k))[0]; n = pd.Series(reef[tr]); w = np.zeros(len(D)); w[tr] = 1 / n.map(n.value_counts()).to_numpy(); ti = torch.tensor(te, device="cuda")
    for s in seeds:
        if mode in ("gb", "ridge"): P[te] += r36.tabo(mode, s, X, yt, case, w, tr, te, g) / len(seeds)
        else: i = np.random.default_rng(s).choice(tr, 700000, p=w[tr] / w[tr].sum()); P[te] += m.apply(m.fit(mode, s, d, S, torch.tensor(i, device="cuda")), d, ti) / len(seeds)
    print(part, "third", k, "%.0f s" % (time.time() - t0), flush=True)
assert np.isfinite(P).all(); np.save(f, P[test].astype("f4")); print("saved", f, int(test.sum()))
if what == "FINAL" and part == "pinn_old": D.loc[test].to_pickle(OUT + "FINAL_rows.pkl")
if what == "rehearse" and part == "pinn_old": D.loc[test].to_pickle(OUT + "rehearse_rows.pkl")
