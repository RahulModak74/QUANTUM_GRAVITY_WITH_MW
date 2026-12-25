# Mass–size test (2026-12-25) — results

Pre-registration: PREREGISTRATION.json (SHA-256 d8dd69a2…f1e9). Code: mass_size_test.py (Pyro NUTS, CPU, ~1 min). Figure: mass_size_test.png.
Trained on 20 real objects (nuclei, planets, stars, black holes; proton → M87*, 67 decades). Held out: 3 white dwarfs, 2 NICER neutron stars.

| Held out | true log10 R | MW* (90% range) | MW* err | straight line | cubic | textbook |
|---|---:|---|---:|---:|---:|---:|
| 40 Eri B | 6.96 | 7.37 [6.83, 8.03] | 0.41 | 0.90 | 0.67 | 0.07 |
| Procyon B | 6.93 | 7.37 [6.82, 8.03] | 0.44 | 0.93 | 0.69 | 0.09 |
| Sirius B | 6.77 | 7.30 [6.74, 7.98] | 0.53 | 1.19 | 0.93 | 0.18 |
| PSR J0030 | 4.11 | 4.49 [3.93, 5.23] | 0.38 | 3.90 | 3.62 | 0.01 |
| PSR J0740 | 4.09 | 4.44 [3.88, 5.18] | 0.35 | 3.99 | 3.69 | 0.02 |

Gates: G1 (median < 0.15 dex) FAIL, 0.41; G2 (beats data-only) PASS; G3 (≤ textbook) FAIL, textbook 0.07; G4 (inside 90% ≥ 4/5) PASS, 5/5.

Reading: one law whose constants were learned only from planets predicts neutron stars 2,000x closer than data-only fits
and white dwarfs 3x closer, with honest ranges. It is ~2x (0.34 dex) further off than Chandrasekhar's formula, which
uses the exact constants instead of learning them; the learned turnover mass (10^28.9 kg) sits 1.5 dex above its
dimensional prior because Jupiter is hot hydrogen, not cold matter.

## v2 — turnover mass fixed from theory (pre-registered: PREREGISTRATION_v2.json, SHA-256 f4a58493…9699)

Code: mass_size_test_v2.py (identical to v1 except Mc = α^(3/2) M_P³/m_p², 10^27.36 kg, fixed). Results: results_v2.json.

| Held out | MW* err v2 | MW* err v1 | textbook |
|---|---:|---:|---:|
| 40 Eri B | 0.48 | 0.41 | 0.07 |
| Procyon B | 0.46 | 0.44 | 0.09 |
| Sirius B | 0.38 | 0.53 | 0.18 |
| PSR J0030 | 0.54 | 0.38 | 0.01 |
| PSR J0740 | 0.57 | 0.35 | 0.02 |

Median 0.485 dex (v1 0.415). Gates: G1 FAIL, G2 PASS, G3 FAIL, G4 FAIL (radii now predicted ~3x too small, outside the 90% range).

Reading: fixing Mc from dimensional analysis overshoots the other way: the pure scaling argument is right only up to an
O(1) prefactor, and that factor of ~3 is exactly what Chandrasekhar's derivation supplies. Learning (v1) or fixing (v2)
the turnover lands MW* within ~2.5-3.5x either side; v1 stays the headline run. Closing the last factor means writing in
the textbook's prefactor, which would no longer be a test of what MW* learns.
