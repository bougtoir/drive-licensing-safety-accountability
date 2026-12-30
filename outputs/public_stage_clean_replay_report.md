# Public-Stage Candidate — Fresh No-Raw Clean-Directory Replay Report

- **Command**: `bash reproduce_derived.sh`
- **Execution wall time**: `32.33 s`
- **Python / Platform**: `3.10.12` / `Linux-6.8.0-1060-aws-x86_64-with-glibc2.35`
- **Raw data present**: `NO` (`data/raw/` absent)
- **Prior outputs present**: `NO` (empty `outputs/tables/` and `outputs/figures/` before run)
- **Private logs / Git history / ORCID cache present**: `NO`
- **Pytest result**: `20 passed, 2 explicitly excluded (private-DOCX tests only), 0 failed, 0 skipped`
- **Tables parity vs private baseline**: `39/39` matched within `<= 1e-12` (`38` exact SHA-256 matches)

## Per-Table Parity Summary
| File | Bytes | Parity | Max Abs Diff | SHA-256 |
|---|---:|---|---:|---|
| `commonroad_xml_audit.csv` | 4,665 | EXACT_SHA256 | `0.00e+00` | `8569d8c10972e50d268357d90d0ec02230ca4cd33902a8d0f32662d910678255` |
| `formal_1d_kkt_audit_repair.json` | 228 | EXACT_SHA256 | `0.00e+00` | `43bde4b042abe74c0710ca560312a45cec687593d098a466f59997e36ad50e3f` |
| `formal_2d_accountability_equilibria.csv` | 3,145 | EXACT_SHA256 | `0.00e+00` | `c06e8d4d56904d7b370202efa8e8c6add0f3612452cb51650b2ad52f41727f7b` |
| `formal_2d_sensitivity.csv` | 862 | EXACT_SHA256 | `0.00e+00` | `bf6b93b6fc05dfcf15949369707dbb3eed82703b7c9f5c7ec63d2636f48d7fde` |
| `formal_3region_interoperability.csv` | 657 | EXACT_SHA256 | `0.00e+00` | `5c8edf6798ab5fcbd0dda2eb43fc13e5349c1930a787e4b08afdbf8f55f7f951` |
| `formal_latent_partial_id_bounds.csv` | 506 | EXACT_SHA256 | `0.00e+00` | `3a6b2470e4f30e06be266bd805ce682a8bdaee038e3114daa606726ad24982fb` |
| `npa_2019_2025_age_panel.csv` | 6,180 | EXACT_SHA256 | `0.00e+00` | `11d0a3856188f50ee64faafb81fa29330e97dd50e192c2a64fcd0ec2116507f5` |
| `npa_2019_2025_annual_summary.csv` | 547 | EXACT_SHA256 | `0.00e+00` | `5b8e2feaf01d31de760b8a58ce074a4a2a3aea25549cdeb860d6311dcc1ae1f2` |
| `npa_2019_2025_designated_school_share.csv` | 336 | EXACT_SHA256 | `0.00e+00` | `f8ac117e28b51a79f849fc7f8374c78f1293b008d927b30276bc2273abd067bf` |
| `npa_2019_2025_rate_ratios.csv` | 1,226 | EXACT_SHA256 | `0.00e+00` | `12347a5c09dc7d79b3fa239a4c3a506400e975046acb85ba9e9f7b6f3ead9fa6` |
| `npa_sub1_cognitive_inspection.json` | 158 | EXACT_SHA256 | `0.00e+00` | `93297d30553bf0f85a9e561dcc860222492e91b7318ee2e0bfd087cd818f5c21` |
| `npa_whitepaper_table5_27_extracted.json` | 911 | EXACT_SHA256 | `0.00e+00` | `55dd24077c778ff2350cb2ffbf9c3e644988031f04881f5706799c67c971558f` |
| `p5_counterexample_worked.csv` | 1,080 | EXACT_SHA256 | `0.00e+00` | `8dae291671239e88826198c1d8516837532efe19a4d82e9063c7a7b43e903020` |
| `p5_feasibility_boundaries.csv` | 769 | EXACT_SHA256 | `0.00e+00` | `f366e7cfa340ef0f2852aefcc2c613fb2c38bc94040492c39f0552d24609ed2f` |
| `p5_multicontext_allocation.csv` | 1,731 | EXACT_SHA256 | `0.00e+00` | `3491e65a348eb48136c0b2cdf84fa40710672302cb651fd5188cc9432c9f34d3` |
| `p5_regime_map_b_vs_tau.csv` | 27,676 | EXACT_SHA256 | `0.00e+00` | `cfa933ac68c37404ba91787d09880e5e41f88f0edd9fc2746810e53199e0d2a9` |
| `p5_regime_map_m_vs_k.csv` | 22,600 | EXACT_SHA256 | `0.00e+00` | `e9e2ab44402709feec4667620b5c4e1c36c57299fc966c77e06c6856e29f9936` |
| `policy_5x4_baseline.csv` | 5,824 | EXACT_SHA256 | `0.00e+00` | `69aa7b8c5a11c165c9415c54211fa4f4c7d02242867da485b1955c4c7ad3a41f` |
| `policy_5x4_baseline_peak_risk_summary.csv` | 1,707 | EXACT_SHA256 | `0.00e+00` | `f4579a6754a6b1db24e3f9a2c2587f42df253e9a0952138d6a89773978b77cd6` |
| `policy_5x4_baseline_yearwise.csv` | 30,185 | EXACT_SHA256 | `0.00e+00` | `6bf66bcca3d778694d59909cd135d985f949d5dcff54a575afad8d7aab3bc24b` |
| `policy_5x4_safety_constrained.csv` | 1,327 | EXACT_SHA256 | `0.00e+00` | `6d1749dda148dea9685101393ce38577e0c4f104a7d73a3e33dffefee6a4e9ef` |
| `policy_adversarial_counterexamples.csv` | 414 | EXACT_SHA256 | `0.00e+00` | `72ca6dc53b2bf53fea78f05dded7c524ab638000bb05065ba3925b0722bb9982` |
| `policy_pairwise_dominance.csv` | 1,109 | EXACT_SHA256 | `0.00e+00` | `46125261b5eeaa4334a329b200e27a8357f098cf69b7cd05f1640d25af875ff7` |
| `policy_sobol4096_full_draws.csv.gz` | 3,166,432 | NUMERIC_MATCH | `0.00e+00` | `5d803d85da0c55a640674b1110de09e85314d0753728d8def50e6f2746040dbf` |
| `policy_sobol4096_safety_constrained_cell_shares.csv` | 23,682 | EXACT_SHA256 | `0.00e+00` | `b6130ee41afcc42fbe04a25a5bb16e2101fd9c9e3705e4082fc22c952c29cfb5` |
| `policy_sobol4096_safety_constrained_convergence.csv` | 833 | EXACT_SHA256 | `0.00e+00` | `0e74b124446b47de4cc71f8c857c5a3b28ba1a19bb4abeb8cf0183c54b3c9e56` |
| `policy_sobol4096_safety_constrained_provenance.json` | 370 | EXACT_SHA256 | `0.00e+00` | `e82c7b31eb49916ab93fd3748161221674f214b0a78daede5372995929f2aa25` |
| `policy_sobol4096_safety_constrained_summary.csv` | 2,571 | EXACT_SHA256 | `0.00e+00` | `f412fa5d01e2744ac5f19ce9fcf4002d19b5aca1f2594ed317991d3309b26271` |
| `policy_sobol4096_win_shares.csv` | 1,136 | EXACT_SHA256 | `0.00e+00` | `ae80f575c48bc4561eb0e675bb624fc02cae5631b3e55623468ec62d16fe6e73` |
| `policy_sobol_nested_convergence.csv` | 437 | EXACT_SHA256 | `0.00e+00` | `ee13bb01fd45998e19450510560aacaaa987b08b8a98043538955e3fdaf641e1` |
| `pref47_disclosure_census.csv` | 11,982 | EXACT_SHA256 | `0.00e+00` | `7ed23b69e5741ae34cd3b409eb81b29d042a5483a73a5fdf12648d717817d557` |
| `pref_comparable_school_cohorts.csv` | 23,446 | EXACT_SHA256 | `0.00e+00` | `7c01cd284825d56667127548836a79b853dfb633e7410def1feedc36bd632309` |
| `pref_rejected_rows_log.csv` | 1,049 | EXACT_SHA256 | `0.00e+00` | `2f2b9762952cf127fe4f5c55fcfb8b1a8aae35ec06c0364463e95447a0879985` |
| `pref_surveillance_dispersion_summary.csv` | 1,436 | EXACT_SHA256 | `0.00e+00` | `2c52375addd905479ef60e18263534ebc1f4184f1c02bdfee27885652a1eb9e3` |
| `r157_commonroad_policy_summary.csv` | 871 | EXACT_SHA256 | `0.00e+00` | `d7e4dc06756e839573ac79ff668a5b1945585ad76ada5958fd4c073dc92457ca` |
| `r157_commonroad_scenario_manifest.csv` | 16,001 | EXACT_SHA256 | `0.00e+00` | `2b9ea57612a173840dd54b4706722aef28dd4e740d717adef642624b3e1e6f32` |
| `r157_matched_dry_wet_isolation.csv` | 388 | EXACT_SHA256 | `0.00e+00` | `48a1c655baab219ceda6ef5b0fec63c0fa55263e524fdfb6ccc07cf5c398aa6e` |
| `r157_scenario_level_results.csv` | 55,750 | EXACT_SHA256 | `0.00e+00` | `53bcee6e2d2ae6483ae9cdf480eb3f64adcd3e83203b6cf335e62dbbbb90e421` |
| `surveillance_calibration_power.csv` | 428 | EXACT_SHA256 | `0.00e+00` | `e11b7567ca703be1dc968127bede6d7ba33472374e4f251f3063e9ce11d7a11e` |
