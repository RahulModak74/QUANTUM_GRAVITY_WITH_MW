# AGENT.md — QUANTUM_GRAVITY_WITH_MW

*For AI coding agents. Humans: see [README.md](README.md).*

> **Point your AI coding agent at this repository, describe your problem, and let it run the workflow below.** An agent can run this workflow end to end and reach an **acceptable solution** on its own. A human who tweaks the priors, thresholds and checks makes it **much sharper**: the agent gets you to a good answer fast, your judgment turns it into a great one.

**What this repository does:** one Bayesian manifold that holds general relativity and quantum mechanics together, field equations read back off it (exploratory, with disclaimers), and Kerr black-hole orbits and waves checked against the exact Kerr metric.

**Example prompt to give your agent**

```text
Read README.md in QUANTUM_GRAVITY_WITH_MW. Reproduce the v5 joint GR+QM manifold (Nov-2026_tests/code), then
<my question: e.g. retrain with a different prior, read the field equations back off it, or evaluate the Kerr
spin family at spin a>. Pre-register what counts as pass before training, and report results either way.
```

**What to give the agent:** the question, the pass criteria you want written down before the run, and any prior you want changed.

**The workflow the agent follows**

1. Reproduce the reference run and its figure (`Nov-2026_tests/code`).
2. Write the pass criteria down before training (see `EXPLORATORY_PHYSICS/results/nu_test_PREREGISTRATION.md`).
3. Change one thing (a prior, a data family, a spin range), retrain, and compare against the control.
4. For manifold to equations, run the exact-geometry scripts; check the Gauss and Bianchi identities first.
5. For Kerr, run data, train, eval and compare ISCO and waveform match against the exact metric.

**Entry points**

```bash
pip install torch pyro-ppl numpy matplotlib
cd Nov-2026_tests/code && python3 qg_v5_experiments.py && python3 qg_v5_figures.py
cd Nov-2026_tests/EXPLORATORY_PHYSICS/code && python3 mw_exact_geometry.py
cd KERR_SPACETIME/v3_spin_family && python3 kerr_v3_spin.py eval     # data / train / eval
```

**What the agent should hand back:** the results JSON, the pre-registered criteria and whether each passed, and identity checks for any equations read back.

**Where human tweaking makes it much sharper**

- Choosing and defending priors (for example the Student-t ν), and what counts as a pass.
- Judging whether an equation read back off the manifold is physics or an artefact.
- Which comparisons matter to physicists (exact metrics, numerical relativity, published bounds).

**Rules for agents**
- Run the checks first and stop if they fail; never trust a model whose known-truth checks fail.
- Report only numbers the scripts print or write to `results/`; never edit result files by hand.
- Say clearly which numbers are measured and which are extrapolated; list what failed, not only what passed.
- *MW\** means the Modak–Walawalkar framework; keep the asterisk in anything you write.
