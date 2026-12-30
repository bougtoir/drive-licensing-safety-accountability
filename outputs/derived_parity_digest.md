# DRIVE — Derived-Data Reproduction Numeric & Figure Parity Digest

Generated offline from immutable precomputed empirical aggregate inputs (`data/derived_empirical_inputs/`, verified against `config/derived_inputs_manifest.csv`) plus full computational regeneration of all formal models, 5x4 structural policy engine, Sobol-4096 constrained summaries, yearwise peak checks, Proposition 5 regional adaptation maps, and Figures 1–5.

## Key Manuscript Numerical Parity Checks
- **NPA 2025 panel (immutable empirical input)**: `287,023` injury/fatal crashes; `81,510,369` license holders; matched 25–34 vs 75+ RR range `1.08–1.14`.
- **47-Prefecture screen (immutable empirical input)**: `16/47` screen-positive; `3/47` strict-TLS `ACCESS_ERROR`.
- **2D exact BVN accountability (regenerated)**: `7/7` defensive over-screening regimes; `3/7` training substitution regimes; `15` equilibrium rows.
- **5x4 baseline & yearwise peaks (regenerated)**: 10-yr average baseline unique at `2.75/MaxMob<=2.0` = `M4+A3` (`1/20`); unrounded yearwise peaks = **13/20 Year 1** and **7/20 Year 10** (`M0+A0, M0+A2, M0+A3, M1+A2, M2+A2, M3+A2, M4+A2`); every-year `<=2.75` pass = **0/20** (`M4+A3` mean `2.7196`, Yr-1 peak `2.7776`).
- **Constrained Sobol-4096 (regenerated)**: `tau=1.80, MaxMob<=2.0` = `100.00%` infeasible; `tau=2.75, MaxMob<=2.0` = `1423` feasible / `2673` infeasible (`65.26%`), top feasible = `M2+A0` (`63.32%`), `M4+A3` feasible share = `6.75%`.
- **Proposition 5 synthetic counterexamples (regenerated)**: `7` worked rows; Figures 1–5 PNG/PDF/SVG regenerated.

## Regenerated Downstream Artifact Checksums (SHA-256)
| Artifact | Bytes | SHA-256 |
|---|---|---|
| `outputs/figures/fig1_npa_2019_2025_age_trends.png` | 400,996 | `82511a9744593cf38a34e8a7b57bc84694cb06922a4ebc78ddb758013e656d0a` |
| `outputs/figures/fig2_47pref_census_and_dispersion.png` | 314,294 | `ad4ec8f2d3b87229d7b53131408d9cdeed20b66c35d30d49663333c0febfdaac` |
| `outputs/figures/fig3_r157_benchmark_and_2d_accountability.png` | 273,232 | `1dcb1b88aa5993f207399fb6c1a4eec2ed721f2db0f70e120d44dfaf9d1b283f` |
| `outputs/figures/fig4_policy_5x4_pareto_and_sweep.png` | 292,836 | `3ef2c4aeb89a57de5db7845de3be968b9d5ff067ef20640983a7afa46a18cd98` |
| `outputs/figures/fig5_regional_risk_adaptation_regime_map.png` | 229,157 | `baa3ce4bb3b5bec0b73a817f002b349932e1c4d56bd967bac42417073ceeb6fe` |
| `outputs/tables/formal_1d_kkt_audit_repair.json` | 228 | `43bde4b042abe74c0710ca560312a45cec687593d098a466f59997e36ad50e3f` |
| `outputs/tables/formal_2d_accountability_equilibria.csv` | 3,145 | `c06e8d4d56904d7b370202efa8e8c6add0f3612452cb51650b2ad52f41727f7b` |
| `outputs/tables/formal_2d_sensitivity.csv` | 862 | `bf6b93b6fc05dfcf15949369707dbb3eed82703b7c9f5c7ec63d2636f48d7fde` |
| `outputs/tables/formal_3region_interoperability.csv` | 657 | `5c8edf6798ab5fcbd0dda2eb43fc13e5349c1930a787e4b08afdbf8f55f7f951` |
| `outputs/tables/formal_latent_partial_id_bounds.csv` | 506 | `3a6b2470e4f30e06be266bd805ce682a8bdaee038e3114daa606726ad24982fb` |
| `outputs/tables/p5_counterexample_worked.csv` | 1,080 | `8dae291671239e88826198c1d8516837532efe19a4d82e9063c7a7b43e903020` |
| `outputs/tables/p5_feasibility_boundaries.csv` | 769 | `f366e7cfa340ef0f2852aefcc2c613fb2c38bc94040492c39f0552d24609ed2f` |
| `outputs/tables/p5_multicontext_allocation.csv` | 1,731 | `3491e65a348eb48136c0b2cdf84fa40710672302cb651fd5188cc9432c9f34d3` |
| `outputs/tables/p5_regime_map_b_vs_tau.csv` | 27,676 | `cfa933ac68c37404ba91787d09880e5e41f88f0edd9fc2746810e53199e0d2a9` |
| `outputs/tables/p5_regime_map_m_vs_k.csv` | 22,600 | `e9e2ab44402709feec4667620b5c4e1c36c57299fc966c77e06c6856e29f9936` |
| `outputs/tables/policy_5x4_baseline.csv` | 5,824 | `69aa7b8c5a11c165c9415c54211fa4f4c7d02242867da485b1955c4c7ad3a41f` |
| `outputs/tables/policy_5x4_baseline_peak_risk_summary.csv` | 1,707 | `f4579a6754a6b1db24e3f9a2c2587f42df253e9a0952138d6a89773978b77cd6` |
| `outputs/tables/policy_5x4_baseline_yearwise.csv` | 30,185 | `6bf66bcca3d778694d59909cd135d985f949d5dcff54a575afad8d7aab3bc24b` |
| `outputs/tables/policy_5x4_safety_constrained.csv` | 1,327 | `6d1749dda148dea9685101393ce38577e0c4f104a7d73a3e33dffefee6a4e9ef` |
| `outputs/tables/policy_adversarial_counterexamples.csv` | 414 | `72ca6dc53b2bf53fea78f05dded7c524ab638000bb05065ba3925b0722bb9982` |
| `outputs/tables/policy_pairwise_dominance.csv` | 1,109 | `46125261b5eeaa4334a329b200e27a8357f098cf69b7cd05f1640d25af875ff7` |
| `outputs/tables/policy_sobol4096_full_draws.csv.gz` | 3,166,432 | `5d803d85da0c55a640674b1110de09e85314d0753728d8def50e6f2746040dbf` |
| `outputs/tables/policy_sobol4096_safety_constrained_cell_shares.csv` | 23,682 | `b6130ee41afcc42fbe04a25a5bb16e2101fd9c9e3705e4082fc22c952c29cfb5` |
| `outputs/tables/policy_sobol4096_safety_constrained_convergence.csv` | 833 | `0e74b124446b47de4cc71f8c857c5a3b28ba1a19bb4abeb8cf0183c54b3c9e56` |
| `outputs/tables/policy_sobol4096_safety_constrained_provenance.json` | 370 | `e82c7b31eb49916ab93fd3748161221674f214b0a78daede5372995929f2aa25` |
| `outputs/tables/policy_sobol4096_safety_constrained_summary.csv` | 2,571 | `f412fa5d01e2744ac5f19ce9fcf4002d19b5aca1f2594ed317991d3309b26271` |
| `outputs/tables/policy_sobol4096_win_shares.csv` | 1,136 | `ae80f575c48bc4561eb0e675bb624fc02cae5631b3e55623468ec62d16fe6e73` |
| `outputs/tables/policy_sobol_nested_convergence.csv` | 437 | `ee13bb01fd45998e19450510560aacaaa987b08b8a98043538955e3fdaf641e1` |
