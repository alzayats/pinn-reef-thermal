"""exp32_model.py for the 13 development reefs, plus two options.  OFF > 0: each logger layout and summer has its own unknown constant offset during training (instrument error; penalty OFF; dropped when predicting).
GAP = p: the free correction between loggers shrinks with their distance, (L / 10 m)^p, as a curvature effect must. Run through exp36_run.py.
Memory PINN: solves  T_t = k(t) T_zz + S(z,t)  through the previous 4 days between the loggers (sine modes, exact exponential steps of 2 h),
driven by the measured anchor histories, wind and sunlight. Upper/lower loggers are met exactly; zero flux at 30 m if none below.
k(t), absorbed light and Kd come from a small network of wind, light, stratification; a second small network gives what a 1D column cannot know:
satellite surface error dS, net advection R between loggers, deep gradient G. All rivals get the same inputs, including the histories.
usage: exp32_model.py mem|inst|anch|ridge|gb|gbs SEED [SEED...]   (inst = same model without memory; DEV years, reef and years unseen)"""
import os, sys, time, math, numpy as np, pandas as pd, torch, torch.nn as nn, importlib.util
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp = importlib.util.spec_from_file_location("e28", R + "/scripts/exp28_model.py"); e28 = importlib.util.module_from_spec(sp); sp.loader.exec_module(e28); dev = "cuda"
W = ["al1", "al3", "al7", "dal", "cr3", "sp1", "sp7", "sp3c", "sw1", "sw3", "dTa"]; WD, STEPS, NM, J = int(os.getenv("WD", 16)), int(os.getenv("STEPS", 1000)), 6, 48; TAG = os.getenv("TAG", ""); FE = os.getenv("FE", "all"); DROP, REX, SHR = (float(os.getenv(k, 0)) for k in ("DROP", "REX", "SHR")); CAL = float(os.getenv("CAL", 0))   # CAL: start the satellite error from the windy-day calibration
# inputs of the correction network / rivals: all 59; "old" 35 of exp29; "core" = layout, logger-satellite differences, season, hour, wind speed, light, second-logger gradients
COLS = {"all": list(range(59)), "old": list(range(35)), "oldcal": list(range(35)) + [59, 60, 61, 62], "corecal": [0, 1, 2, 3, 4, 5, 6, 7, 14, 17, 18, 19, 20, 21, 25, 29, 32, 34, 55, 56, 57, 58, 59, 60, 61, 62], "core": [0, 1, 2, 3, 4, 5, 6, 7, 14, 17, 18, 19, 20, 21, 25, 29, 32, 34, 55, 56, 57, 58]}[FE]
def prep(D):
    """features shared by every model, plus tensors for the column solver"""
    g = pd.read_pickle(R + "/outputs/exp36/" + os.getenv("GRIDS", "dev") + "_grids.pkl"); lags = [6, 12, 24, 48, 96, -6, -12]; F = np.zeros((len(D), 24), "f4"); C = np.zeros((len(D), 4), "f4"); Z = {}; off = 0; ser = {k: [] for k in ("sst", "wind", "al", "sw", "ta")}; TT = []; base = np.zeros(len(D), "i8"); nz = max(v["T"].shape[1] for v in g.values())
    for r, v in g.items():
        q = (D.reef == r).to_numpy(); i, cu, cl = D.i.to_numpy()[q], D.cu.to_numpy()[q], D.cl.to_numpy()[q]; n = len(v["sst"]); base[q] = i + off; off += n
        for k in ser: ser[k].append(v[k])
        TT.append(np.pad(v["T"], ((0, 0), (0, nz - v["T"].shape[1])))); T = v["T"]; A = lambda j: np.where(cu >= 0, T[j, np.maximum(cu, 0)], v["sst"][j]); B = lambda j: np.where(cl >= 0, T[j, np.maximum(cl, 0)], 0.)
        df = pd.DataFrame(T - v["sst"][:, None]); windy = pd.Series(v["wind"]).rolling(24, min_periods=1).mean().to_numpy() > 7.5   # mixed column: logger minus satellite = satellite error
        cw = df.mul(np.where(windy, 1., np.nan), axis=0).iloc[::3].rolling(960, center=True, min_periods=60).mean().ffill().bfill().to_numpy(); ca = df.iloc[::3].rolling(480, center=True, min_periods=60).mean().ffill().bfill().to_numpy()   # +-60 d windy hours, +-30 d all hours
        C[q] = np.nan_to_num(np.column_stack([np.where(cu >= 0, m[i // 3, np.maximum(cu, 0)], 0) for m in (cw, ca)] + [np.where(cl >= 0, m[i // 3, np.maximum(cl, 0)], 0) for m in (cw, ca)]))
        cs = pd.DataFrame(T).rolling(25, center=True, min_periods=13); sd = cs.std().to_numpy(); m7 = pd.DataFrame(T).rolling(168, min_periods=84).mean().to_numpy(); f = [A(i - k) - A(i) if i.max() - k < n else A(np.minimum(i - k, n - 1)) - A(i) for k in lags] + [B(np.minimum(i - k, n - 1)) - B(i) for k in lags]
        f += [np.where(cu >= 0, sd[i, np.maximum(cu, 0)], 0), np.where(cl >= 0, sd[i, np.maximum(cl, 0)], 0), np.where(cu >= 0, m7[i, np.maximum(cu, 0)] - A(i), 0), np.where(cl >= 0, m7[i, np.maximum(cl, 0)] - B(i), 0), v["wind"][i] / 5, v["sw"][i] / 250]
        F[q] = np.nan_to_num(np.column_stack(f + [10 * D[c].to_numpy()[q] for c in ("gu", "gl")] + [D[c].to_numpy()[q] for c in ("h2", "k2")]))
    c = lambda x, t="f4": torch.tensor(np.asarray(x).astype(t), device=dev); doy = 2 * np.pi * D.doy.to_numpy() / 365.25; X = np.column_stack([e28.feats(D), D[W].to_numpy("f4"), F, C])
    X = X[:, COLS]; HB = D.reef.map({r: float(v["Z"].max()) for r, v in g.items()}).to_numpy("f4") if BOT else np.full(len(D), 30., "f4")
    if BOT: X = np.column_stack([X, HB])   # BOT: deepest logger ever placed at the reef (metadata) stands in for the sea floor; every method gets it
    return X, dict(x=c(X), y=c(D.y - D.lin), H=c(HB + (2 if BOT else 0)), z=c(D.z), a=c(D.za), b=c(D.zb), hu=c(D.hu), hl=c(D.hl), cu=c(D.cu.clip(lower=0), "i8"), cl=c(D.cl.clip(lower=0), "i8"), i=c(base, "i8"), r=c(pd.factorize(D.reef)[0], "i8"), cal=c(C[:, 2]), s=c(np.sin(doy)), c=c(np.cos(doy)), g=c(D.groupby(["reef", "z", "za", "zb", "yr"]).ngroup(), "i8")), dict(T=c(np.concatenate(TT))) | {k: c(np.concatenate(v)) for k, v in ser.items()}
BOT, OFF, GAP, GMAX = (float(os.getenv(k, v)) for k, v in (("BOT", 0), ("OFF", 0), ("GAP", 0), ("GMAX", 1)))
def mlp(i, o): f = nn.Sequential(nn.Linear(i, WD), nn.Tanh(), nn.Linear(WD, WD), nn.Tanh(), nn.Linear(WD, WD // 2), nn.Tanh(), nn.Linear(WD // 2, o)); nn.init.zeros_(f[-1].weight); nn.init.zeros_(f[-1].bias); return f
class Net(nn.Module):
    def __init__(s, mode, mu, sd, S): super().__init__(); s.mode, s.mu, s.sd, s.S = mode, mu, sd, S; s.f = mlp(len(mu), 3); s.k = mlp(12, 3)
    def column(s, d):
        S = s.S; ii = d["i"][:, None] - 2 * torch.arange(J, -1, -1, device=dev)[None]; up = d["hu"][:, None] > 0; lo = d["hl"][:, None] > 0
        sst = S["sst"][ii]; Ta = torch.where(up, S["T"][ii, d["cu"][:, None]], sst); Tb = torch.where(lo, S["T"][ii, d["cl"][:, None]], Ta); o1 = torch.ones_like(Ta); e = lambda v: d[v][:, None] * o1
        o = s.k(torch.stack([S["wind"][ii] / 7 - 1, S["al"][ii] / 5, S["sw"][ii] / 250 - 1, Ta - Tb, (S["ta"][ii] - sst) / 3, e("s"), e("c"), e("a") / 10, e("b") / 10 - 2, e("hu"), e("hl"), Ta - sst], -1))[:, 1:]
        K = 10 ** (-2.5 + 1.5 * torch.tanh(o[..., 0])); Q = S["sw"][ii][:, 1:] / 4.1e6 * torch.sigmoid(o[..., 1]); Kd = .1 * torch.exp(torch.tanh(o[..., 2])); return Ta, Tb, K, Q, Kd
    def forward(s, d):
        a, hl, H = d["a"], d["hl"], torch.where(d["hl"] > 0, d["b"], d["H"]); L = H - a; x = (d["z"] - a) / L; gap = ((L / 10) ** GAP).clamp(max=GMAX); X = ((d["x"] - s.mu) / s.sd).clone()
        if s.training and DROP: X = X * (torch.rand_like(X) > DROP)   # random input masking
        if s.mode == "anch": o = s.f(X); return torch.where(hl > 0, 4 * x * (1 - x) * gap, x) * o[:, 0] + (1 - d["hu"]) * torch.where(hl > 0, 1 - x, 1 + 0 * x) * o[:, 1]
        X[:, 0] = 0; o = s.f(X); o = torch.cat([o[:, :1] + CAL * d["cal"][:, None] * hl[:, None], o[:, 1:]], 1); u = (1 - d["hu"]) * torch.where(hl > 0, 1 - x, 1 + 0 * x) * o[:, 0] + torch.where(hl > 0, 4 * x * (1 - x) * gap * o[:, 1], .05 * o[:, 2] * L * x)
        Ta, Tb, K, Q, Kd = s.column(d); dt = 7200.; n = torch.arange(1, NM + 1, device=dev, dtype=torch.float32); k = math.pi * torch.where(hl[:, None] > 0, n, n - .5); lam = (k / L[:, None]) ** 2   # (B, N)
        da, db = Ta.diff(dim=1) / dt, Tb.diff(dim=1) / dt; ka = k[:, None]; sg = torch.where(n % 2 == 1, 1., -1.); h = hl[:, None, None]; mu = (Kd * L[:, None])[..., None]
        line = h * 2 / ka * (da[..., None] + sg * db[..., None]) + (1 - h) * 2 / ka * da[..., None]; sun = (Q * Kd * torch.exp(-Kd * a[:, None]))[..., None] * 2 * (ka - torch.exp(-mu) * (mu * torch.sin(ka) + ka * torch.cos(ka))) / (mu**2 + ka**2)
        if s.mode == "inst": return u + ((sun - line)[:, -1] / (lam * K[:, -1:]) * torch.sin(k * x[:, None])).sum(1)   # settled column, no memory
        lk = lam[:, None] * K[..., None]; after = (K.sum(1, keepdim=True) - K.cumsum(1))[..., None] * lam[:, None] * dt; c = ((sun - line) * (1 - torch.exp(-lk * dt)) / lk * torch.exp(-after)).sum(1); return u + (c * torch.sin(k * x[:, None])).sum(1)
def fit(mode, seed, d, S, ix):
    torch.manual_seed(seed); g = torch.Generator(device=dev).manual_seed(seed); m = Net(mode, d["x"][ix].mean(0), d["x"][ix].std(0) + 1e-3, S).to(dev); of = nn.Parameter(torch.zeros(int(d["g"].max()) + 1, device=dev)); o = torch.optim.AdamW([dict(params=m.parameters(), weight_decay=1e-3)] + ([dict(params=[of], weight_decay=0.)] if OFF else []), 2e-3); sc = torch.optim.lr_scheduler.OneCycleLR(o, [4e-3] + ([4e-2] if OFF else []), STEPS)
    for _ in range(STEPS):
        i = ix[torch.randint(len(ix), (4096,), device=dev, generator=g)]; b = {k: v[i] for k, v in d.items()}; p = m(b); bo = of[b["g"]] if OFF else 0.; e = nn.functional.huber_loss(p + bo, b["y"], delta=.3, reduction="none"); l = e.mean() + SHR * (p**2).mean() + (OFF * (bo**2).mean() if OFF else 0)
        if REX: rl = torch.stack([e[b["r"] == q].mean() for q in b["r"].unique()]); l = l + REX * rl.var() / rl.mean().detach()   # equal skill on every training reef
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sc.step()
    return m
def apply(m, d, ix):
    m.eval()
    with torch.no_grad(): return torch.cat([m({k: v[i] for k, v in d.items()}) for i in ix.split(50000)]).cpu().numpy()
def tab(mode, seed, X, y, case, w, tr, te):
    from sklearn.linear_model import Ridge; from sklearn.preprocessing import StandardScaler; from sklearn.ensemble import HistGradientBoostingRegressor as GB
    if mode == "ridge":
        p = np.zeros(len(te))
        for c in range(3): a, b = tr[case[tr] == c], case[te] == c; s = StandardScaler().fit(X[a]); p[b] = Ridge(1.).fit(s.transform(X[a]), y[a], w[a] / w[a].mean()).predict(s.transform(X[te][b]))
        return p
    i = np.random.default_rng(seed).choice(tr, 400000, p=w[tr] / w[tr].sum()); return GB(max_iter=100, learning_rate=.06, max_leaf_nodes=15 if mode == "gb" else 8, min_samples_leaf=300 if mode == "gb" else 2000, l2_regularization=5., random_state=seed).fit(X[i], y[i]).predict(X[te])
