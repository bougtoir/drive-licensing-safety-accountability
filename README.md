# DRIVE — Dynamic Eligibility, Safety Benchmarks, Certifier Accountability, and Regional Risk Adaptation

## Overview

This repository contains the reproducible formal models, structural policy engine, constrained Sobol-4096 sensitivity analysis, Proposition 5 regional risk adaptation maps, publication-grade vector figures, automated tests, and immutable derived empirical aggregate inputs for the DRIVE study on dynamic driver/ADS eligibility, independent safety thresholds, certifier accountability, and regional interoperability.

## Two Reproduction Modes (Explicitly Distinguished)

### 1. No-Raw Derived-Data Reproduction (Default Public Path — Fully Offline)

Third-party raw source files (National Police Agency microdata CSVs, 47 prefectural police HTML/PDF disclosures, and CommonRoad XML originals) are **not redistributed** here. Instead, the 16 immutable precomputed empirical aggregate tables derived from those originals are provided under `data/derived_empirical_inputs/` with exact byte sizes, SHA-256 hashes, source provenance, and licensing terms in `config/derived_inputs_manifest.csv`.

Run the one-command offline reproduction after installing pinned dependencies:

```bash
pip install -r requirements.lock.txt
bash reproduce_derived.sh
```

This script:
1. **Fail-closed preflight (`D0`)**: verifies all 16 immutable files in `data/derived_empirical_inputs/` against `config/derived_inputs_manifest.csv` and stages them into `outputs/tables/`.
2. **Full computational regeneration (`D1–D5`)**: regenerates from scratch (never merely comparing archived files) all formal models (`formal_*`), the 5×4 structural policy engine & nested Sobol-4096 draws (`policy_*`), constrained Sobol-4096 shares & yearwise peak-risk checks, Proposition 5 regional risk adaptation regime maps (`p5_*`), and Figures 1–5 (PDF/SVG/PNG).
3. **Numeric & Figure Parity Digest (`D6`)**: generates `outputs/derived_parity_digest.md`, which computes key primary numerical values and records SHA-256 hashes of all 28 regenerated downstream artifacts (private author-review DOCX/PDF generation is intentionally excluded from the public tree).
4. **Automated Test Suite (`D7`)**: runs `pytest tests/test_gate1_all.py -v` with explicit named deselection *only* for the two private-manuscript-DOCX tests (`test_gate2_2_yearwise_peak_distribution_and_manuscript_parity` and `test_gate2_2_reference_bijection_and_no_personal_cache_in_ledger`), executing all 20 numerical, formal, policy, Sobol, frozen-guard, and mocked reacquisition tests with zero silent skips.

### 2. Full Raw-Data Replay (Requires Independent Download of Third-Party Originals)

To replay Stages 1–3 directly from raw third-party sources, obtain the original files from their official portals documented in `DATA_PROVENANCE_AND_ATTRIBUTION.md` and `provenance/raw_acquisition_ledger_sanitized.csv`, place them under `data/raw/`, and verify all 108 active `analysis_required` inputs against `config/frozen_raw_manifest.csv` in `DRIVE_MODE=frozen` (offline fail-closed). Upstream drift may be inspected safely via `DRIVE_MODE=reacquire`, which is strictly acquisition-only across NPA, 47-prefecture, and CommonRoad entrypoints: it never overwrites a locked baseline, never modifies locked `outputs/tables/*`, and isolates drifted bytes under `data/raw/reacquired_snapshots/`.

## Repository Structure

- `data/derived_empirical_inputs/` — 16 immutable precomputed empirical aggregate tables (NPA 2019–2025, 47-prefecture disclosure census & 4-prefecture comparable school cohorts, R157/CommonRoad benchmark summaries; governed by their original third-party licenses without relicensing).
- `config/` — YAML model configuration, 47-prefecture official HTTPS URL registry, immutable derived-inputs manifest, and pruned sanitized raw-input manifest (`108` active required + `6` observed acquisition errors + `1` documented unresolved Osaka legacy cache; zero personal/ancillary caches).
- `src/` — Analysis, simulation, figure generation, fail-closed frozen/reacquire guard, and parity digest scripts.
- `outputs/` — Regenerated downstream tables, Figures 1–5, numeric/figure parity digest, and clean-directory replay verification report.
- `tests/` — Pytest regression and fail-closed guard suite.
- `references/` — Synchronized 33-entry scholarly and official data-source bibliography (`verified_references.csv`, `verified_references.bib`).
- `provenance/` — Pruned sanitized acquisition ledger (`raw_acquisition_ledger_sanitized.csv`).
- `requirements.lock.txt`, `environment_lock.txt` — Pinned Python dependency and environment lockfiles.
- `DATA_PROVENANCE_AND_ATTRIBUTION.md` — Source access routes, licenses, and analytical limitations.
