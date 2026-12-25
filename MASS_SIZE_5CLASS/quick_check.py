"""Quick feasibility check for the 5-class mass-size test: can mass alone predict the held-out compact class?"""
import numpy as np
MP, LP, MSUN, RSUN = 2.176434e-8, 1.616255e-35, 1.98847e30, 6.957e8
G, C = 6.674e-11, 2.998e8
# (name, mass kg, radius m) — published values; nuclei = rms charge radius, black holes = r_s = 2GM/c^2
cls = {
 "nuclei": [("proton",1.6726e-27,0.8409e-15),("deuteron",3.3436e-27,2.1421e-15),("He-4",6.6447e-27,1.6755e-15),("Fe-56",9.288e-26,3.7377e-15),("Pb-208",3.4517e-25,5.5012e-15)],
 "planets": [("Ceres",9.38e20,4.697e5),("Moon",7.342e22,1.7374e6),("Earth",5.9722e24,6.371e6),("Neptune",1.0241e26,2.4622e7),("Jupiter",1.8982e27,6.9911e7)],
 "stars": [("Proxima",0.122*MSUN,0.154*RSUN),("aCen B",0.909*MSUN,0.8591*RSUN),("Sun",MSUN,RSUN),("aCen A",1.079*MSUN,1.2175*RSUN),("Sirius A",2.063*MSUN,1.711*RSUN)],
 "compact (HELD OUT)": [("40 Eri B",0.573*MSUN,0.01308*RSUN),("Procyon B",0.592*MSUN,0.01234*RSUN),("Sirius B",1.018*MSUN,0.0084*RSUN),("PSR J0030",1.44*MSUN,13.02e3),("PSR J0740",2.08*MSUN,12.35e3)],
 "black holes": [(n, m*MSUN, 2*G*m*MSUN/C**2) for n, m in [("Cyg X-1",21.2),("GW150914",62),("GW190521",142),("Sgr A*",4.297e6),("M87*",6.5e9)]],
}
lm = lambda m: np.log10(m / MP); lr = lambda r: np.log10(r / LP)
tr = [(lm(m), lr(r)) for k, v in cls.items() if "HELD" not in k for _, m, r in v]
te = [(n, lm(m), lr(r)) for n, m, r in cls["compact (HELD OUT)"]]
X, Y = np.array(tr).T
print(f"mass span: {X.min():.1f} .. {X.max():.1f} log10 Planck masses ({X.max()-X.min():.0f} decades)")
for deg in (1, 3):
    p = np.polyfit(X, Y, deg)
    errs = [abs(np.polyval(p, x) - y) for _, x, y in te]
    print(f"poly deg {deg}: held-out errors (dex)", [f"{n} {e:.2f}" for (n, _, _), e in zip(te, errs)])
sun = [x for k in cls for n, m, r in cls[k] if n == "Sun" for x in (lm(m), lr(r))]
sb = [(lm(m), lr(r)) for n, m, r in cls["compact (HELD OUT)"] if n == "Sirius B"][0]
print(f"Sun vs Sirius B: mass differs {abs(sun[0]-sb[0]):.3f} dex, radius differs {abs(sun[1]-sb[1]):.2f} dex")
