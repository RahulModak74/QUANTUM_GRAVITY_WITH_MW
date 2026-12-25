# Scale bridge, 10^55 — results (2026-12-25)

Pre-registration: PREREGISTRATION.json (SHA-256 06ae67ed…d600, written before training). Code: scale_bridge.py (Pyro VAE,
CPU, 4 threads, ~10 min). Figure: scale_bridge_10e55.png. Not committed or pushed.

| Gate | Result |
|---|---|
| G1 held-out band (10^10–10^45, never seen) median error < 0.05 dex | **FAIL**: MW* 0.02–0.27 dex (seed 7), 0.11–0.52 (seed 19) |
| G2 learned exponents within 0.01 | **FAIL by a hair**: 5 of 6 within 0.003; evaporation 3.012 (passes, 0.002, with stronger priors — exploratory, post-hoc) |
| G3 EHT shadows within 2σ | **FAIL**: M87* 36.1/38.0 vs 42±3 (z −1.96/−1.35, inside); Sgr A* 47.2/45.7 vs 51.8±2.3 (z −2.0/−2.65) |
| G4 MW* beats plain, both seeds | **FAIL**: better on seed 7 for 4 of 6 quantities, worse on seed 19 |

Referee baseline: a straight-line fit of each log-quantity on log M gets 0.002–0.005 dex everywhere and exponents to 0.0004.

Reading: the law priors with learned constants do carry the relations across 55 decades (exponents recovered to ≤0.003).
The learned 2-D VAE manifold does not: reading it at a mass it never saw is 10–100x worse than the plain log-space fit.
The span itself is easy in log coordinates; it is the manifold that must improve before this supports a 10^55 claim.

## v3 (tied mass coordinate + law-structured decoder), PREREGISTRATION_v3.json (SHA-256 cf0d5733…8fb1)

| Gate | Result |
|---|---|
| G1 held-out median error < 0.05 dex | **FAIL**: worst 0.36 / 0.34 dex (evaporation time), entropy 0.15 / 0.14 |
| G2 exponents within 0.01 | **FAIL**: up to 0.020 off (evaporation 3.020, entropy 1.986) |
| G3 EHT shadows within 2σ | **PASS**: Sgr A* 54.4 / 53.6 vs 51.8 ± 2.3 µas; M87* 40.2 / 39.7 vs 42 ± 3 µas |
| G4 MW* beats plain, both seeds | **FAIL**: plain is better on seed 19 (worst 0.16 vs 0.34 dex) |
| G5 within 2x of least-squares baseline | **FAIL**: 0.36 dex vs 0.005 dex, ~70x worse |

Verdict: one gate of five. The real-telescope check now passes at the galactic end; the 10^55 bridge is not shown,
and a straight-line fit in log space with no MW* does it ~70x better, so "cannot be done without MW*" is contradicted.
No further variants were tried after this run.
