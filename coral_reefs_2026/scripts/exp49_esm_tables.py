"""Supplement tables: heat stress thresholds, satellite against shallow loggers, moorings, bleaching pairs, number of loggers -> outputs/tables/tabX*.tex"""
import numpy as np, pandas as pd, re, exp47_revision_numbers as x, exp42_figures as F, exp39_bleaching_depth as e
M = "outputs/tables/"; m = lambda v, n=2: f"{v:.{n}f}".replace("-", "$-$"); w = lambda f, L: open(M + f + ".tex", "w").write("\n".join(L)); NM = F.NM
L = [];
for l in open("outputs/exp46/rev_B.txt"):
    q = re.match(r"(.+?)\s+sat ([\d.]+) shallow ([\d.]+) deep ([\d.]+); reaching 4: (\d+) (\d+) (\d+); deep < shallow (\d+); deep >= sat (\d+)", l)
    if q: g = q.groups(); L.append(" & ".join([g[0].replace("satellite threshold at all depths", "Same threshold at all depths (NOAA)").replace("ordinary days, all months", "Adjusted: ordinary days, December--April").replace("ordinary days, January-March", "Adjusted: ordinary days, January--March").replace("all days, January-March", "Adjusted: all days, January--March").replace("all days, February", "Adjusted: all days, February"), g[2], g[3], g[5], g[6], g[7], g[8]]) + r" \\")
w("tabX1", L)
C = pd.read_csv("outputs/exp46/coast.csv").set_index("reef").coast_km; R = pd.read_csv("outputs/exp46/dhw_shallow_all.csv"); R = R[(R["sat"] >= 1) | (R["log"] >= 1)]; L = []
for r in C.sort_values().index: k = R[R.reef == r]; L.append(f"{NM[r]} & {'$<$5' if C[r] < 5 else round(C[r])} & {len(k)} & {k['sat'].mean():.1f} & {k['log'].mean():.1f} & {(k['log'] > k['sat']).sum()} \\\\")
w("tabX2", L)
P = pd.read_csv("outputs/exp46/moorings.csv"); L = []; T = open("outputs/exp46/moorings.txt").read()
for r, s, km in (("rib_reef", "GBRPPS", 33), ("kelso_reef", "GBRPPS", 21), ("myrmidon_reef", "GBRMYR", None), ("one_tree_island", "GBROTE", None)):
    for z in (20, 30, 40):
        q = re.search(rf"{r}\s+{s} {z} m: ordinary (\S+) heat (\S+) extra (\S+), larger in (\d+)/(\d+)", T)
        if q: a, b, c, u, v = q.groups(); L.append(f"{NM[r]} loggers (0--6\\,m) minus {dict(GBRPPS='Palm Passage', GBRMYR='Myrmidon', GBROTE='One Tree')[s]} mooring at {z}\\,m & {m(float(a) + 0)} & {m(float(b))} & {m(float(c))} & {v} ({u}) \\\\")
L.append(r"\midrule")
for s, n in (("GBRPPS", "Palm Passage"), ("GBRMYR", "Myrmidon"), ("GBRCCH", "Capricorn Channel"), ("GBRHIS", "Heron Island South"), ("GBROTE", "One Tree")): k = P[(P.site == s) & (P.pair == "20-40")]; L.append(f"{n} mooring, 20\\,m minus 40\\,m & {m(k.ordinary.mean())} & {m(k.heat.mean())} & {m(k.extra.mean())} & {len(k)} ({(k.extra > 0).sum()}) \\\\")
w("tabX3", [l.replace("$-$0.00", "0.00") for l in L])
b = pd.read_csv("data/depth_evidence/aims2022/bleaching_data.csv"); b["any"] = b.Bleaching > 1; g = b.groupby("Site")["any"].agg(["mean", "size"]); E = pd.read_pickle("outputs/exp46/ecorrap_daily.pkl"); E = E[~E.inst.str.contains("FR1D-RBR") & E.day.between("2022-01-24", "2022-03-28")]; L = []; H = {}
for s, n in (("OCDA_FR1", "Davies, front slope 1"), ("OCDA_FR2", "Davies, front slope 2"), ("OCDA_BA1", "Davies, back reef 1"), ("OCDA_BA2", "Davies, back reef 2"), ("OCDA_FL1", "Davies, flank"), ("PAOR_FL1", "Orpheus, flank"), ("PAPE_FR1", "Pelorus, front slope"), ("PAPE_BA1", "Pelorus, back reef 1"), ("PAPE_BA2", "Pelorus, back reef 2")):
    t = {}
    for z in "SD": k = E[E.site == s + z].sort_values("day"); t[z] = f"{k['T'].mean():.2f} / {k['T'].max():.2f}" if len(k) >= 60 else "--"
    u = b[b.Site.isin([s + "S", s + "D"])].groupby(["Taxa", "Zone"])["any"].agg(["mean", "size"]).unstack().dropna(); ws = u["size"].S * u["size"].D / u["size"].sum(axis=1); L.append(f"{n} & {100*g.loc[s+'S','mean']:.0f} ({g.loc[s+'S','size']}) & {100*g.loc[s+'D','mean']:.0f} ({g.loc[s+'D','size']}) & {m(100*((u['mean'].D-u['mean'].S)*ws).sum()/ws.sum(), 0)} & {t['S']} & {t['D']} \\\\")
w("tabX4", [l.replace("$-$0 ", "0 ") for l in L])
L = []
for n, k in (("All tests", "all"), ("Heat-stress hours", "heat-stress hours"), (r"Hidden logger at $\geq$15\,m", "hidden logger >=15 m"), (r"Hidden logger at $\geq$15\,m, heat-stress hours", "hidden >=15 m, heat-stress hours")):
    for lev, ln in (("all", "All"), ("2", "Two"), ("1", "One")): q = re.search(rf"^{re.escape(k)}\s+loggers {lev}\s+reefs (\d+) (\{{.*?\}})", open("outputs/exp46/rev_C.txt").read(), re.M); d = eval(q[2]); L.append(f"{n if lev == 'all' else ''} & {ln} & {q[1]} & " + " & ".join(f"{d[c]:.2f}" for c in ("satellite", "line", "ridge", "trees", "PINN")) + r" \\")
w("tabX5", L); D = e.data(); S = pd.read_csv("outputs/exp46/winter_screen.csv"); print(S[S.dev.abs() > .3][["reef", "series", "depth", "dev"]].round(2).to_string())
for t in "12345": print(f"--X{t}"); print(open(M + f"tabX{t}.tex").read())
