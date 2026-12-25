"""Five-class mass-size test, see PREREGISTRATION_v2.json (Mc fixed from theory). Fit: Pyro NUTS on 20 training objects; predict 5 held-out."""
import json, math, numpy as np, torch, pyro, pyro.distributions as dist
from pyro.infer import MCMC, NUTS
torch.set_num_threads(4); pyro.set_rng_seed(0)
MSUN, RSUN, G, C, H = 1.98847e30, 6.957e8, 6.674e-11, 2.998e8, 6.62607e-34
ME, MP_, MN, MU, A0, ALPHA, MPL = 9.109e-31, 1.67262e-27, 1.67493e-27, 1.66054e-27, 5.29177e-11, 1/137.036, 2.176434e-8
# name, class, mass kg, radius m, mu_e, pressure fermion mass
D = [("proton","nuclei",1.6726e-27,0.8409e-15,0,0),("deuteron","nuclei",3.3436e-27,2.1421e-15,0,0),("He-4","nuclei",6.6447e-27,1.6755e-15,0,0),
     ("Fe-56","nuclei",9.288e-26,3.7377e-15,0,0),("Pb-208","nuclei",3.4517e-25,5.5012e-15,0,0),
     ("Ceres","planets",9.38e20,4.697e5,2.0,ME),("Moon","planets",7.342e22,1.7374e6,2.0,ME),("Earth","planets",5.9722e24,6.371e6,2.0,ME),
     ("Neptune","planets",1.0241e26,2.4622e7,1.8,ME),("Jupiter","planets",1.8982e27,6.9911e7,1.14,ME),
     ("Proxima","stars",0.122*MSUN,0.154*RSUN,0,0),("α Cen B","stars",0.909*MSUN,0.8591*RSUN,0,0),("Sun","stars",MSUN,RSUN,0,0),
     ("α Cen A","stars",1.079*MSUN,1.2175*RSUN,0,0),("Sirius A","stars",2.063*MSUN,1.711*RSUN,0,0),
     ("40 Eri B","white dwarfs",0.573*MSUN,0.01308*RSUN,2.0,ME),("Procyon B","white dwarfs",0.592*MSUN,0.01234*RSUN,2.0,ME),
     ("Sirius B","white dwarfs",1.018*MSUN,0.0084*RSUN,2.0,ME),("PSR J0030","neutron stars",1.44*MSUN,13.02e3,MN/MU,MN),
     ("PSR J0740","neutron stars",2.08*MSUN,12.35e3,MN/MU,MN)]
D += [(n,"black holes",m*MSUN,2*G*m*MSUN/C**2,0,0) for n,m in [("Cyg X-1",21.2),("GW150914",62),("GW190521",142),("Sgr A*",4.297e6),("M87*",6.5e9)]]
HELD = {"white dwarfs", "neutron stars"}
lg = math.log10
A_PRIOR = lg((3 / (4 * math.pi * MP_ / A0**3)) ** (1 / 3)); MC_PRIOR = lg(ALPHA**1.5 * MPL**3 / MP_**2)

def cold(lM, la, lmc, s):  # log10 R = log A + lM/3 - log10(1 + s (M/Mc)^(2/3))
    return la + lM / 3 - torch.log10(1 + s * 10 ** ((lM - lmc) * 2 / 3))

def model(rows, y=None):
    la = pyro.sample("logA", dist.Normal(A_PRIOR, 1.)); lmc = torch.tensor(MC_PRIOR)  # v2: fixed from theory
    lr0 = pyro.sample("log_r0", dist.Normal(lg(1.2e-15), 1.)); lk = pyro.sample("log_kstar", dist.Normal(lg(RSUN), 1.))
    b = pyro.sample("b_star", dist.Normal(0.8, 0.5)); lq = pyro.sample("log_qBH", dist.Normal(0., 1.))
    sig = pyro.sample("sigma", dist.HalfNormal(0.2))
    mu = []
    for (_, c, m, _, mue, mf) in rows:
        lM = torch.tensor(lg(m))
        if c == "nuclei": mu.append(lr0 + (lM - lg(MU)) / 3)
        elif c == "stars": mu.append(lk + b * (lM - lg(MSUN)))
        elif c == "black holes": mu.append(lq + lM + lg(2 * G / C**2))
        else: mu.append(cold(lM, la, lmc, mue ** (5 / 3) * mf / ME))
    with pyro.plate("obj", len(rows)):
        pyro.sample("logR", dist.Normal(torch.stack(mu), sig), obs=y)

tr = [r for r in D if r[1] not in HELD]; te = [r for r in D if r[1] in HELD]
y = torch.tensor([lg(r[3]) for r in tr])
mc = MCMC(NUTS(model), num_samples=2000, warmup_steps=1000, num_chains=1, disable_progbar=True); mc.run(tr, y)
P = {k: v.numpy() for k, v in mc.get_samples().items()}
def mw_pred(r):
    s = r[4] ** (5 / 3) * r[5] / ME; lM = lg(r[2])
    return P["logA"] + lM / 3 - np.log10(1 + s * 10 ** ((lM - MC_PRIOR) * 2 / 3)) + np.random.default_rng(0).normal(0, 1, len(P["logA"])) * P["sigma"]
def textbook(r):  # Chandrasekhar non-relativistic degenerate sphere
    return lg(0.114 * H**2 / (G * r[5]) * (r[4] * MU) ** (-5 / 3) * r[2] ** (-1 / 3))
X = np.array([lg(r[2]) for r in tr]); Y = y.numpy()
p1, p3 = np.polyfit(X, Y, 1), np.polyfit(X, Y, 3)
out = {"posterior_mean": {k: float(v.mean()) for k, v in P.items()}, "priors": {"logA": A_PRIOR, "logMc": MC_PRIOR}, "held_out": []}
for r in te:
    t = lg(r[3]); s = mw_pred(r); q5, q50, q95 = np.percentile(s, [5, 50, 95])
    row = {"name": r[0], "true_log10R": t, "mw_p50": q50, "mw_p5": q5, "mw_p95": q95, "mw_err": abs(q50 - t), "inside90": bool(q5 <= t <= q95),
           "line_err": abs(np.polyval(p1, lg(r[2])) - t), "cubic_err": abs(np.polyval(p3, lg(r[2])) - t), "textbook_err": abs(textbook(r) - t)}
    out["held_out"].append({k: (round(float(v), 4) if not isinstance(v, (str, bool)) else v) for k, v in row.items()})
    print(f"{r[0]:<10} true {t:6.2f}  MW* {q50:6.2f} [{q5:5.2f},{q95:5.2f}] err {abs(q50-t):.2f} | line {row['line_err']:.2f} cubic {row['cubic_err']:.2f} textbook {row['textbook_err']:.2f}")
H_ = out["held_out"]; med = lambda k: float(np.median([h[k] for h in H_]))
g = {"G1": med("mw_err") < 0.15 and max(h["mw_err"] for h in H_) < 0.3, "G2": med("mw_err") < min(med("line_err"), med("cubic_err")),
     "G3": med("mw_err") <= med("textbook_err"), "G4": sum(h["inside90"] for h in H_) >= 4}
out["medians"] = {k: med(k) for k in ("mw_err", "line_err", "cubic_err", "textbook_err")}; out["gates"] = g
out["train"] = [{"name": r[0], "cls": r[1], "log10M": lg(r[2]), "log10R": lg(r[3]), "mue": r[4], "mf": r[5]} for r in D]
out["poly1"], out["poly3"] = p1.tolist(), p3.tolist()
out["samples"] = {k: P[k][::10].tolist() for k in ("logA", "sigma")}
json.dump(out, open("results_v2.json", "w"), indent=1)
print("medians", {k: round(v, 3) for k, v in out["medians"].items()}); print("gates", g)
print("posterior", {k: round(v, 3) for k, v in out["posterior_mean"].items()}, "priors", round(A_PRIOR, 3), round(MC_PRIOR, 3))
