"""Straight-line-anchored PINN: T = line + u, where u solves k u_zz = dT/dt - S(z) exactly between the anchors (u = 0 at loggers), zero flux at 30 m if no logger below.
Network outputs only physical quantities: k (mixing), dS (satellite surface error), G (gradient below the deepest logger), Q and Kd (sunlight). k -> infinity gives the straight line.
usage: exp28_model.py {phys|free|gb} [seed]    trained on three reefs, tested on the fourth, DEV years only."""
import sys, os, numpy as np, pandas as pd, torch, torch.nn as nn
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); dev = "cuda"
def feats(D):
    w, h = 2 * np.pi * D.doy / 365.25, 2 * np.pi * D.hr / 24; n = lambda c: D[c].fillna(0)
    return np.column_stack([D.z / 10, D.za / 10, D.zb / 10, D.hu, D.hl, n("Tb") * D.hl - D.Ta * D.hl, D.Ta - D.sst, n("Tb") * D.hl - D.sst * D.hl, D.anom, D.sd * 24, D.s7, D.dhw / 4, D.a3 * 10, D.a12 * 24, D.ar * 3, n("b3") * 10, n("b12") * 24, n("br") * 3, np.sin(w), np.cos(w), np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h)]).astype("f4")
def tens(D):
    c = lambda x: torch.tensor(np.nan_to_num(np.asarray(x, "f4")), device=dev); hl = c(D.hl); f = torch.where(hl > 0, (c(D.z) - c(D.za)) / (c(D.zb) - c(D.za)), 0 * hl)
    q = (1 - f) * c(D.a3) + f * c(D.b3); hr = c(D.hr); return dict(x=c(feats(D)), y=c(D.y - D.lin), z=c(D.z), a=c(D.za), b=c(D.zb), hl=hl, hu=c(D.hu), f=f, q=q / 3600, sun=torch.clamp(torch.sin(np.pi * (hr - 6) / 12), min=0))
class Net(nn.Module):
    def __init__(s, mode, mu, sd):
        super().__init__(); s.mode = mode; s.mu, s.sd = mu, sd; k = 5 if mode == "phys" else 1
        s.f = nn.Sequential(nn.Linear(24, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, k)); nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)
    def forward(s, d):
        x = (d["x"] - s.mu) / s.sd
        if s.mode == "free": return s.f(x)[:, 0]
        # physical parameters must not depend on the queried depth: hide z from the network
        x = x.clone(); x[:, 0] = 0; o = s.f(x); K = 10 ** (-2.5 + 1.5 * torch.tanh(o[:, 0])); dS = o[:, 1]; G = .05 * o[:, 2]; Q = 250 * torch.sigmoid(o[:, 3]) * d["sun"] / 4.1e6; Kd = .1 * torch.exp(torch.tanh(o[:, 4])); z, a, b, hl, H = d["z"], d["a"], d["b"], d["hl"], 30.
        e = lambda v: torch.exp(-Kd * v); u_in = -(z - a) * (b - z) / 2 * d["q"] / K + Q / (K * Kd) * (-e(z) + (1 - d["f"]) * e(a) + d["f"] * e(b))
        u_dn = d["q"] / K * ((z**2 - a**2) / 2 - H * (z - a)) - Q / (K * Kd) * (e(z) - e(a)) - Q / K * e(torch.tensor(H, device=dev)) * (z - a) + G * (z - a)
        return hl * u_in + (1 - hl) * u_dn + (1 - d["hu"]) * (1 - d["f"]) * dS
def train(D, mode, seed, steps=5000):
    torch.manual_seed(seed); w = D.groupby("reef").y.transform("size"); D = D.sample(min(len(D), 900000), weights=1 / w, random_state=seed); d = tens(D); m = Net(mode, d["x"].mean(0), d["x"].std(0) + 1e-3).to(dev)
    o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3); sc = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, steps); g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(len(D), (4096,), device=dev, generator=g); b = {k: v[i] for k, v in d.items()}; l = nn.functional.huber_loss(m(b), b["y"], delta=.3); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sc.step()
    return m
def pred(m, D):
    with torch.no_grad(): return D.lin.to_numpy() + np.concatenate([m(tens(D.iloc[i:i + 200000])).cpu().numpy() for i in range(0, len(D), 200000)])
def gb(D, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor as GB
    w = 1 / D.groupby("reef").y.transform("size"); D = D.sample(400000, weights=w, random_state=seed); return GB(max_iter=200, learning_rate=.06, max_leaf_nodes=31, min_samples_leaf=300, l2_regularization=5., random_state=seed).fit(feats(D), D.y - D.lin)
if __name__ == "__main__":
    mode, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0; D = pd.read_pickle(R + "/outputs/exp28/dev.pkl"); D = D.sample(frac=.6, random_state=1); out = []
    for r in sorted(D.reef.unique()):
        tr, te = D[D.reef != r], D[D.reef == r].copy(); te["p"] = (te.lin + gb(tr, seed).predict(feats(te))) if mode == "gb" else pred(train(tr, mode, seed), te); out.append(te[["reef", "lev", "z", "hu", "hl", "yr", "y", "lin", "p", "anom"]])
    E = pd.concat(out); E.to_pickle(f"{R}/outputs/exp28/dev_{mode}_{seed}.pkl"); rm = lambda x: np.sqrt((x**2).mean()); E["el"], E["ep"] = E.y - E.lin, E.y - E.p; E["case"] = np.select([E.hu & E.hl, E.hl], ["between loggers", "above top logger"], "below deepest")
    f = lambda k: E.groupby(k).apply(lambda e: pd.Series(dict(line=rm(e.el), model=rm(e.ep), gain_pct=100 * (1 - rm(e.ep) / rm(e.el)), n=len(e))), include_groups=False).round(3); print(f"== {mode} seed {seed}\n", f(["reef", "case"]).to_string(), "\n", f(["reef", "lev"]).to_string(), "\n heat days\n", E[E.anom >= 1].groupby("reef").apply(lambda e: pd.Series(dict(line=rm(e.el), model=rm(e.ep))), include_groups=False).round(3).to_string())
