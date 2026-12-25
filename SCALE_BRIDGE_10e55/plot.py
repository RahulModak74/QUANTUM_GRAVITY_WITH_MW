import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r1 = json.load(open("results_prereg_v1.json")); r2 = json.load(open("results_v2_exploratory.json"))
BLUE, ORANGE, AQUA, INK, INK2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
TRUE_B = [1, -1, 2, -1, 3, -1]; LAWS = ["horizon r_s\n∝ M", "Hawking T\n∝ 1/M", "entropy S\n∝ M²", "Compton λ\n∝ 1/M", "evaporation\n∝ M³", "foam δg\n∝ 1/M"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.1, 1.4, 0.9]})
# (a) learned law exponents
a = ax[0]; x = np.arange(6)
for i, (r, lab, c) in enumerate([(r1, "MW* pre-registered", BLUE), (r2, "MW* stronger priors (exploratory)", ORANGE)]):
    mw = [q for q in r if q["arm"] == "mw"]
    dev = np.array([np.array(q["b"]) - TRUE_B for q in mw]) * 1000
    a.bar(x + (i - 0.5) * 0.36, np.abs(dev).max(0), 0.32, color=c, label=lab, edgecolor="white", linewidth=2)
a.axhline(10, color=INK2, ls="--", lw=1); a.text(5.45, 10.4, "gate: 0.010", ha="right", color=INK2, fontsize=9)
a.set_xticks(x, LAWS, fontsize=8); a.set_ylabel("worst |learned − true exponent| × 10⁻³ (2 seeds)")
a.set_title("(a) Law constants learned across 55 decades", loc="left", color=INK, fontweight="bold"); a.legend(frameon=False, fontsize=8)
# (b) error along the mass axis
a = ax[1]; g = np.array(r1[0]["grid"])
a.axvspan(0, 10, color="#eeeeee"); a.axvspan(45, 55, color="#eeeeee")
a.text(5, 2.6, "trained\nPlanck end", ha="center", color=INK2, fontsize=8); a.text(50, 2.6, "trained\ngalactic end", ha="center", color=INK2, fontsize=8)
a.text(27.5, 2.6, "35 decades never seen", ha="center", color=INK2, fontsize=8)
for arm, c, lab in [("plain", ORANGE, "plain VAE"), ("mw", BLUE, "MW* VAE (pre-registered)")]:
    for k, q in enumerate([q for q in r1 if q["arm"] == arm]):
        a.plot(g, q["grid_err"], color=c, lw=2, alpha=1 if k == 0 else 0.5, label=lab if k == 0 else None)
ols = max(r1[-1]["heldout_median_err_dex"]); a.axhline(ols, color=AQUA, lw=2, label=f"straight-line fit in log space ({ols:.3f} dex)")
a.axhline(0.05, color=INK2, ls="--", lw=1); a.text(54.5, 0.058, "gate 0.05 dex", ha="right", color=INK2, fontsize=8)
a.set_yscale("log"); a.set_ylim(1e-3, 5); a.set_xlim(0, 55)
a.set_xlabel("log₁₀ black-hole mass (Planck masses)   ·   Sgr A* = 44.6, M87* = 47.8"); a.set_ylabel("worst error over 6 quantities (dex)")
a.set_title("(b) Reading the manifold along 10⁵⁵", loc="left", color=INK, fontweight="bold"); a.legend(frameon=False, fontsize=8, loc="lower center")
# (c) EHT shadows
a = ax[2]; names = ["Sgr A*", "M87*"]; y = np.arange(2)
for i, n in enumerate(names):
    obs, s = r1[0]["eht"][n]["obs"], r1[0]["eht"][n]["sigma"]
    a.add_patch(plt.Rectangle((obs - 2 * s, i - 0.32), 4 * s, 0.64, color="#e6e6e6", zorder=0))
    a.plot([obs, obs], [i - 0.32, i + 0.32], color=INK, lw=2)
    for j, q in enumerate([q for q in r1 if q["arm"] == "mw"]):
        a.plot(q["eht"][n]["pred_uas"], i - 0.12 + j * 0.24, "o", ms=9, color=BLUE, mec="white", mew=2)
    a.text(obs, i + 0.4, f"EHT {obs:.0f} ± {s:.1f} µas (grey = ±2σ)", ha="center", color=INK2, fontsize=8)
a.set_yticks(y, names); a.set_xlim(30, 60); a.set_ylim(-0.6, 1.7); a.set_xlabel("shadow diameter (µas); dots = MW* manifold, 2 seeds")
a.set_title("(c) Real telescopes at the galactic end", loc="left", color=INK, fontweight="bold")
for s in ax: s.spines[["top", "right"]].set_visible(False)
fig.suptitle("One MW* manifold, Planck to galactic black holes: the law constants span 10⁵⁵; the learned manifold does not yet", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
fig.text(0.01, 0.005, "*MW = Modak–Walawalkar.  Mode 1: relations known in form, constants learned; data = textbook relations + 0.05 dex noise.  Pre-registration SHA-256 06ae67ed…d600.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig("scale_bridge_10e55.png", dpi=150)
