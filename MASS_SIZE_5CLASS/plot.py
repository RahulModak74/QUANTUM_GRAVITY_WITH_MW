import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = json.load(open("results.json")); ME = 9.109e-31; MN = 1.67493e-27; MU = 1.66054e-27
BLUE, ORANGE, AQUA, YELLOW, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "xtick.color": INK2, "ytick.color": INK2})
fig, (a, b) = plt.subplots(1, 2, figsize=(17, 6.6), gridspec_kw={"width_ratios": [1.6, 1]})
mark = {"nuclei": "o", "planets": "s", "stars": "*", "black holes": "D", "white dwarfs": "o", "neutron stars": "o"}
for o in r["train"]:
    held = o["cls"] in ("white dwarfs", "neutron stars")
    a.scatter(o["log10M"], o["log10R"], s=90 if held else 55, marker=mark[o["cls"]], facecolor="white" if held else INK2,
              edgecolor=ORANGE if held else "white", linewidth=2, zorder=4)
lab = {"nuclei": (-24, -13.5), "planets": (21.5, 8.2), "stars": (29.5, 10.3), "black holes": (37, 14.5), "white dwarfs": (31.8, 6.0), "neutron stars": (30.9, 3.3)}
for k, (x, y) in lab.items():
    a.text(x, y, k + (" — held out" if k in ("white dwarfs", "neutron stars") else ""), fontsize=9, color=ORANGE if "held" in k or k in ("white dwarfs", "neutron stars") else INK2)
# MW* cold-matter law, posterior band, for white-dwarf and neutron-star composition
S = r["samples"]; la, lmc = np.array(S["logA"]), np.array(S["logMc"]); lM = np.linspace(19, 32, 200)
for s, lbl in [(2 ** (5 / 3), "MW* law with 90% band (white-dwarf and neutron matter)"), ((MN / MU) ** (5 / 3) * MN / ME, "MW* law, neutron matter")]:
    c = la[:, None] + lM[None] / 3 - np.log10(1 + s * 10 ** ((lM[None] - lmc[:, None]) * 2 / 3))
    lo, md, hi = np.percentile(c, [5, 50, 95], 0)
    a.fill_between(lM, lo, hi, color=BLUE, alpha=0.15, lw=0); a.plot(lM, md, color=BLUE, lw=2, label=lbl if s < 10 else None)
X = np.linspace(-28, 41, 10); a.plot(X, np.polyval(r["poly1"], X), color=AQUA, lw=2, ls="--", label="straight line (data only)")
a.set_xlabel("log₁₀ mass (kg)   ·   proton → M87*, 67 decades"); a.set_ylabel("log₁₀ radius (m)")
a.set_title("(a) Everything from protons to black holes; MW* learns from grey, predicts orange", loc="left", fontweight="bold", color=INK)
a.legend(frameon=False, loc="upper left", fontsize=9); a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
# (b) held-out errors
H = r["held_out"]; names = [h["name"] for h in H]; y = np.arange(len(H)); w = 0.2
for i, (k, c, l) in enumerate([("mw_err", BLUE, "MW* (learned from other classes)"), ("line_err", AQUA, "straight line"), ("cubic_err", "#9c9c9c", "cubic"), ("textbook_err", YELLOW, "textbook formula (Chandrasekhar 1931)")]):
    b.barh(y + (i - 1.5) * w, [max(h[k], 0.003) for h in H], w * 0.9, color=c, label=l, edgecolor="white", lw=1)
b.set_xscale("log"); b.set_yticks(y, names); b.invert_yaxis(); b.axvline(0.15, color=INK2, ls="--", lw=1)
b.text(0.155, -0.55, "gate 0.15 dex", color=INK2, fontsize=8)
b.set_xlabel("error in predicted radius (dex; 1 dex = 10×)"); b.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
b.set_title("(b) Held-out errors", loc="left", fontweight="bold", color=INK)
for s_ in (a, b): s_.spines[["top", "right"]].set_visible(False)
m = r["medians"]
fig.suptitle(f"Mass–size test: MW* predicts white dwarfs and neutron stars it never saw — 3–3,000× closer than data-only fits, ~2× further off than the textbook formula",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
fig.text(0.01, 0.01, f"Median held-out error: MW* {m['mw_err']:.2f} dex, straight line {m['line_err']:.2f}, cubic {m['cubic_err']:.2f}, textbook {m['textbook_err']:.2f}.  "
         "Gates: G1 fail, G2 pass, G3 fail, G4 pass (true radius inside MW* 90% range 5/5).  Pre-registration SHA-256 d8dd69a2…f1e9.  *MW = Modak–Walawalkar", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.94)); fig.savefig("mass_size_test.png", dpi=150)
