"""One MW* manifold across 55 decades: Planck-scale to galactic black holes. See PREREGISTRATION.json."""
import json, math, numpy as np, torch, torch.nn as nn
import pyro, pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
torch.set_num_threads(4)
NAMES = ["log M", "horizon r_s", "Hawking T", "entropy S", "Compton λ_C", "evaporation t", "foam δg"]
# true laws, Planck units: y = A + B*log10 M
A = np.array([math.log10(2), -math.log10(8 * math.pi), math.log10(4 * math.pi), 0.0, math.log10(5120 * math.pi), -math.log10(2)])
B = np.array([1.0, -1.0, 2.0, -1.0, 3.0, -1.0])
NOISE = 0.05

def make(lo, hi, n, rng):
    m = rng.uniform(lo, hi, n)
    y = A[None] + B[None] * m[:, None]
    return np.c_[m, y] + rng.normal(0, NOISE, (n, 7))

def truth(m): return A[None] + B[None] * np.asarray(m)[:, None]

class VAE(nn.Module):
    def __init__(s, law):
        super().__init__(); s.law = law; z = 2
        s.enc = nn.Sequential(nn.Linear(7, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2 * z))
        s.dec_mlp = nn.Sequential(nn.Linear(z, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 6))
        s.z = z; s.mu = s.sd = None
    def dec(s, z):
        # latent coordinate 0 IS normalized log10 M (tied); coordinate 1 is free
        m_n = z[:, :1]
        if s.law:   # law-structured: raw y = a + b*logM, plus a small residual
            m_raw = m_n * s.sd[0] + s.mu[0]
            y_raw = pyro.param("a") + pyro.param("b") * m_raw + 0.1 * torch.tanh(s.dec_mlp(z))
            y_n = (y_raw - s.mu[1:]) / s.sd[1:]
        else:
            y_n = s.dec_mlp(z)
        return torch.cat([m_n, y_n], 1)
    def model(s, x, mu, sd, lam):
        pyro.module("vae", s)
        a = pyro.param("a", torch.zeros(6)); b = pyro.param("b", torch.zeros(6)); s.mu, s.sd = mu, sd
        with pyro.plate("d", x.shape[0]):
            z = pyro.sample("z", dist.Normal(torch.zeros(s.z), 1.).to_event(1))
            xh = s.dec(z)
            pyro.sample("x", dist.Normal(xh, NOISE / sd).to_event(1), obs=x)
            if s.law:   # law priors: decoded state must obey y_i = a_i + b_i log M (constants learned)
                raw = xh * sd + mu
                r = raw[:, 1:] - (a + b * raw[:, :1])
                pyro.factor("laws", -lam * (r / NOISE).pow(2).sum(-1))
    def guide(s, x, mu, sd, lam):
        pyro.module("vae", s)
        with pyro.plate("d", x.shape[0]):
            h = s.enc(x); loc = torch.cat([x[:, :1], h[:, 1:s.z]], 1)
            sc = torch.cat([torch.full_like(x[:, :1], 1e-3), h[:, s.z + 1:].exp().clamp(1e-3)], 1)
            pyro.sample("z", dist.Normal(loc, sc).to_event(1))

def query(vae, m, mu, sd):
    """given log10 M only: find manifold point with that mass, read off the rest"""
    mt = torch.tensor((np.asarray(m) - mu[0]) / sd[0], dtype=torch.float32)
    z = torch.stack([mt, torch.zeros_like(mt)], 1)
    with torch.no_grad(): out = vae.dec(z).numpy() * sd + mu
    return out[:, 1:], z.detach().numpy()

def shadow_uas(logM_planck_pred_rs, D_m):  # predicted log10 r_s (Planck lengths) -> shadow diameter in micro-arcsec
    rs = 10 ** logM_planck_pred_rs * 1.616255e-35
    return math.sqrt(27) * rs / D_m * 206264.806e6

MSUN_P = 1.98847e30 / 2.176434e-8; KPC = 3.0857e19
EHT = {"Sgr A*": (4.297e6, 8.277 * KPC, 51.8, 2.3), "M87*": (6.6e9, 16.8e3 * KPC, 42.0, 3.0)}

def run(law, seed):
    rng = np.random.default_rng(seed); pyro.set_rng_seed(seed); pyro.clear_param_store()
    X = np.r_[make(0, 10, 200, rng), make(45, 55, 200, rng)]
    mu, sd = X.mean(0), X.std(0)
    xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    vae = VAE(law); svi = SVI(vae.model, vae.guide, Adam({"lr": 3e-3}), Trace_ELBO())
    mut, sdt = torch.tensor(mu, dtype=torch.float32), torch.tensor(sd, dtype=torch.float32)
    for it in range(4000):
        lam = min(1.0, it / 1000)
        svi.step(xt, mut, sdt, lam)
    vae.eval(); vae.mu, vae.sd = mut, sdt
    rt = np.random.default_rng(1000 + seed); mh = rt.uniform(10, 45, 2000)
    pred, _ = query(vae, mh, mu, sd); err = np.abs(pred - truth(mh))
    grid = np.linspace(0, 55, 221); pg, zg = query(vae, grid, mu, sd)
    res = {"arm": "mw" if law else "plain", "seed": seed, "heldout_median_err_dex": np.median(err, 0).round(4).tolist(),
           "heldout_max_median": float(np.median(err, 0).max()), "grid": grid.tolist(), "grid_pred": pg.tolist(),
           "grid_err": np.abs(pg - truth(grid)).max(1).tolist(), "latent": zg.tolist()}
    if law:
        res["a"] = pyro.param("a").detach().numpy().round(4).tolist(); res["b"] = pyro.param("b").detach().numpy().round(4).tolist()
    res["eht"] = {}
    for k, (msun, D, obs, sig) in EHT.items():
        lm = math.log10(msun * MSUN_P); p, _ = query(vae, [lm], mu, sd)
        th = shadow_uas(p[0, 0], D); res["eht"][k] = {"log10M_planck": round(lm, 3), "pred_uas": round(th, 2), "obs": obs, "sigma": sig,
                                                     "z": round((th - obs) / sig, 2), "in_heldout_band": 10 <= lm <= 45}
    print(res["arm"], seed, "held-out median err (dex)", res["heldout_median_err_dex"], "b", res.get("b"), {k: v["pred_uas"] for k, v in res["eht"].items()}, flush=True)
    return res

if __name__ == "__main__":
    out = [run(law, s) for law in (False, True) for s in (7, 19)]
    # referee baseline: ordinary least squares per feature on the same training data
    rng = np.random.default_rng(7); X = np.r_[make(0, 10, 200, rng), make(45, 55, 200, rng)]
    coef = np.linalg.lstsq(np.c_[np.ones(len(X)), X[:, 0]], X[:, 1:], rcond=None)[0]
    mh = np.random.default_rng(1007).uniform(10, 45, 2000)
    ols = np.median(np.abs(coef[0] + coef[1] * mh[:, None] - truth(mh)), 0)
    out.append({"arm": "ols_baseline", "heldout_median_err_dex": ols.round(4).tolist(), "b": coef[1].round(4).tolist()})
    json.dump(out, open("results_v3.json", "w"))
    print("OLS", ols.round(4), coef[1].round(4))
