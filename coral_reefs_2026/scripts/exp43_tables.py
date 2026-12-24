"""Manuscript Table 1 and supplement tables, written directly from result files."""
import os, numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); M = R + "/outputs/tables/"; X = R + "/outputs/exp39/"; import importlib.util, sys; sys.path.insert(0, R + "/scripts")
import exp42_figures as F
T = F.T; SET = dict(raine_island="Outer", lagoon_reef="Mid", sand_bank_no7="Mid"); n = lambda v: f"{v:,.0f}".replace(",", "\\,"); D = pd.read_pickle(X + "daily.pkl"); nz = D.groupby("reef").depth.nunique(); hd = D[D.hot & (D.hs >= 1)].groupby("reef").day.nunique()
L = [r"\begin{table}[!t]", r"\caption{Study reefs, from north to south. Days are those with at least one good logger record; heat-stress days are December--April days with satellite temperature at least 1\dg\ above the maximum monthly mean. Asterisks mark the seven reefs kept for the final test of the model}\label{tab:reefs}", r"\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}rlcccccc@{}}", r"\toprule", r" & Reef & Lat. ($^{\circ}$S) & Long. ($^{\circ}$E) & Record & Depths (m) & Days & \shortstack{Heat-stress\\days} \\", r"\midrule"]
for i, (r, t) in enumerate(T.iterrows()): L.append(f"{i + 1} & {F.NM[r]}{'*' if t.use == 'test' else ''} & {-t.lat:.2f} & {t.lon:.2f} & {t['first'][:4]}--{t['last'][:4]} & {t.zmin:.1f}--{t.zmax:.1f} & {n(t.days)} & {hd.get(r, 0)} \\\\")
open(M + "table1.tex", "w").write("\n".join(L + [r"\botrule", r"\end{tabular}", r"\end{table}"]))
q = pd.concat([pd.read_csv(R + f"/outputs/exp36/qc_{k}.csv") for k in ("dev", "LOCKED")]); g = q.groupby("file").agg(reef=("reef", "first"), rej=("reject", "first")).groupby("reef").rej.agg(["size", "sum"]); o = pd.read_csv(R + "/outputs/exp20/qc_files.csv").groupby("reef").reject.agg(["size", "sum"]); g = pd.concat([g, o]).loc[T.index]
open(M + "tabS1.tex", "w").write("\n".join(f"{F.NM[r]} & {a['size']} & {a['sum']} & {n(T.logger_days[r])} & {T.MMM[r]:.2f} \\\\" for r, a in g.iterrows()) + f"\n\\midrule Total & {g['size'].sum()} & {g['sum'].sum()} & {n(T.logger_days.sum())} & \\\\")
d = pd.read_csv(X + "D_dhw.csv"); d = d[d["sat"] >= 1]; d["o"] = d.reef.map({r: i for i, r in enumerate(T.index)}); open(M + "tabS3.tex", "w").write("\n".join(f"{F.NM[t.reef]} & {t.summer} & {t['sat']:.1f} & {t.sh:.1f} & {t.dp:.1f} & {t.sh_adj:.1f} & {t.dp_adj:.1f} \\\\" for _, t in d.sort_values(["o", "summer"]).iterrows()))
b = pd.read_csv(X + "B_gap.csv"); lab = {"SST-MMM <=0": r"SST $\leq$ MMM", "SST-MMM 0-1": "0--1", "SST-MMM 1-1.5": "1--1.5", "SST-MMM >=1.5": r"$\geq$1.5", "extra 0-1 vs <=0, same summer": r"Same summer: 0--1 minus ordinary", "extra 1-1.5 vs <=0, same summer": "Same summer: 1--1.5 minus ordinary", "extra >=1.5 vs <=0, same summer": r"Same summer: $\geq$1.5 minus ordinary", "extra >=1.5 vs 1-1.5, same summer": r"Same summer: $\geq$1.5 minus 1--1.5", "Jan-Mar, other summers": "January--March, other summers", "Jan-Mar, mass bleaching summers": "January--March, mass-bleaching summers", "mass minus other, reefs with both": "Mass-bleaching minus other, same reefs"}; f = lambda t: f"{t['mean']:.2f} [{t.lo:.2f}, {t.hi:.2f}] & {t.reefs} & {t.summers}"; P = {p: k.set_index("group") for p, k in b.groupby("pair")}
open(M + "tabS2a.tex", "w").write("\n".join(f"{v} & {f(P['0-6 vs 15-26 m'].loc[k])} & {f(P['0-4 vs 6-10 m'].loc[k])} \\\\" for k, v in lab.items()))
S = open(R + "/outputs/exp37/FINAL_scores.txt").read().split("\n\n"); out = []
for s in S:
    s = s.strip("\n").split("\n"); h = s[0].split(":")[0]; out.append(r"\midrule\multicolumn{4}{l}{\textit{" + {"ALL": "All tests (7 reefs)", "above top logger": "Above the top logger (7 reefs)", "between loggers": "Between two loggers (3 reefs)", "below deepest logger": "Below the deepest logger (7 reefs)", "heat-stress hours": "Heat-stress hours (7 reefs)"}[h] + r"}}\\"); import re
    V = {}
    for l in s:
        m = re.match(r"\s*(.+?) over (.+?): (-?[\d.]+ \[.*\])", l); 
        if m: V[m[1], m[2]] = m[3]
    for a, nm in (("satellite alone", "Satellite alone"), ("straight line", "Straight line"), ("ridge", "Ridge regression"), ("same net, no physics", "Network without physics"), ("trees", "Boosted trees"), ("PINN", "PINN"), ("PINN+trees", "Mean of PINN and trees")):
        l = next(x for x in s if x.startswith(a + "  ")); m = re.match(re.escape(a) + r"\s+([\d.]+)\s+(-?[\d.]+ \[[^\]]*\])", l); out.append(f"{nm} & {float(m[1]):.3f} & {'--' if a == 'straight line' else m[2]} & {V.get(('PINN', a), '--')} \\\\")
open(M + "tabS5.tex", "w").write("\n".join(out).replace("-", "$-$").replace("$-$$-$", "--").replace("Heat$-$stress", "Heat-stress"))
print(open(M + "table1.tex").read()[-1700:]); print(open(M + "tabS1.tex").read()[-200:]); print("\n".join(out[:9]))
for t in ("tabS2a", "tabS5"):   # proper minus signs, no "-0.0"
    s = open(M + t + ".tex").read(); s = re.sub(r"(?:-|\$-\$)(0\.0+)(?!\d)", r"\1", s); open(M + t + ".tex", "w").write(re.sub(r"(?<=[\[ ])-(?=\d)", "$-$", s))
