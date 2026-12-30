#!/usr/bin/env bash
# DRIVE — One-Command Offline No-Raw Derived-Data Reproduction Path
# Runs with ZERO third-party raw files under data/raw/ and ZERO network access.
# 1. Fail-closed verification of immutable precomputed empirical aggregate inputs
#    (data/derived_empirical_inputs/ vs config/derived_inputs_manifest.csv).
# 2. Full computational regeneration of formal models, 5x4 structural policy engine,
#    Sobol-4096 constrained summaries, yearwise peak checks, Proposition 5 regional
#    adaptation maps, Figures 1-5, and numeric/figure parity digest.
# 3. Full numerical/regression pytest suite with EXPLICIT named exclusions ONLY for
#    private-manuscript-DOCX tests (zero silent skips).
set -euo pipefail
cd "$(dirname "$0")"
export DRIVE_MODE="frozen"
mkdir -p outputs/logs outputs/tables outputs/figures

echo "[D0/7] Fail-Closed Preflight of Immutable Derived Empirical Aggregate Inputs..."
python3 src/build_derived_parity_digest.py --preflight > outputs/logs/d0_derived_preflight.log

echo "[D1/7] Regenerating Formal Models (Props 1-4, Exact BVN 2D Accountability, 3-Region Interop)..."
python3 src/gate1_formal_models.py > outputs/logs/d1_formal.log

echo "[D2/7] Regenerating Structural 5x4 Policy Engine, Safety Floor & Nested Sobol-4096 Sweep..."
python3 src/gate1_structural_policy.py > outputs/logs/d2_policy.log

echo "[D3/7] Regenerating Sobol-4096 Safety-Floor Constrained Shares & Yearwise Peak-Risk Check..."
python3 src/gate2_1_sobol_safety_floor_and_yearwise.py > outputs/logs/d3_sobol_yearwise.log

echo "[D4/7] Regenerating Proposition 5 Regional Risk Adaptation & 31x31 Regime Maps..."
python3 src/gate1_2_regional_risk_adaptation.py > outputs/logs/d4_prop5.log

echo "[D5/7] Regenerating Publication-Grade Vector Figures 1-5 (PDF/SVG/PNG)..."
python3 src/generate_gate1_figures.py > outputs/logs/d5_figures.log

echo "[D6/7] Generating Numeric & Figure Parity Digest (outputs/derived_parity_digest.md)..."
python3 src/build_derived_parity_digest.py --digest > outputs/logs/d6_parity_digest.log

echo "[D7/7] Running Pytest Numerical & Guard Suite (explicitly excluding only private-DOCX tests)..."
pytest tests/test_gate1_all.py -v \
  -k "not test_gate2_2_yearwise_peak_distribution_and_manuscript_parity and not test_gate2_2_reference_bijection_and_no_personal_cache_in_ledger" \
  | tee outputs/logs/d7_pytest_derived.log

echo "=== ALL 7 DERIVED-DATA REPRODUCTION STAGES COMPLETED OFFLINE WITHOUT RAW FILES ==="
