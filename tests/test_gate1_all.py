#!/usr/bin/env python3
"""
DRIVE Gate 1.1 — Comprehensive Regression & Scientific-Closure Test Suite.
Verifies all Gate 0 repairs (R1-R9) AND all Gate 1.1 external-review fixes:
  - Exact bivariate-normal 2D integration vs independent split quadrature (<1e-10) + prob conservation
  - Bonferroni-allocated bounded-mean UCB & 3-tail alpha/3 reference comparison
  - Rigorous partial-ID (population incompatibility, finite-sample 95% CI, n_acc=0 Q_FR=1)
  - 47-prefecture HTTPS-only guard, summary-row filter (Tokyo 43, Chiba 55, Fukuoka 38, Osaka 33)
  - NPA 2019-2025 code-01 mismatch bounds & programmatic Police White Paper Table 5-27 (177,970)
  - Matched dry/wet R157 isolation, 100% dt convergence, & CommonRoad lanelet closed-loop UNKNOWN guard
  - 2D-linked 5x4 structural engine, full-precision Pareto, & nested 256/1024/4096 LHS convergence
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gate1_47pref_audit as p47
import gate1_formal_models as fm
import gate1_structural_policy as sp


# --- R1: Interoperability Infeasibility & N-Segment Composition ---

def test_r1_infeasible_segments_returns_infeasible_not_zero():
    res = fm.max_allowable_interface_risk_n([0.02, 0.02], tau_journey=0.03)
    assert res["feasible_indep"] is False
    assert res["max_r_int_each_indep"] is None
    assert res["status"] == "INFEASIBLE_SEGMENTS_EXCEED_BUDGET"


def test_r1_feasible_n_segments_and_union_bound():
    res = fm.max_allowable_interface_risk_n([0.005, 0.005, 0.005], tau_journey=0.025)
    assert res["feasible_indep"] is True
    assert res["max_r_int_each_indep"] > 0.0
    assert res["max_r_int_each_union_safe"] == pytest.approx(0.005, abs=1e-6)


# --- R2 / G1.1-2: 3-Tail Joint Reference Comparison & Paired Noninferiority ---

def test_r2_joint_coverage_3tail_and_noncircular_ref_guard():
    res = fm.compare_to_reference_joint(k_cand=10, n_cand=500, k_ref=150, n_ref=500, tau_r=0.05, confidence=0.95)
    assert res["n_tails_allocated"] == 3
    assert res["marginal_confidence_each"] == pytest.approx(1.0 - 0.05 / 3.0, abs=1e-6)
    assert res["ref_valid"] is False
    assert res["final_decision"] == "PASS_VIA_INDEPENDENT_TAU_REF_INVALID"

    z = fm.compare_to_reference_joint(k_cand=0, n_cand=0, k_ref=5, n_ref=500, tau_r=0.05)
    assert z["final_decision"] == "UNKNOWN_INSUFFICIENT_TRIALS"


def test_r2_paired_superiority_and_noninferiority():
    cand = [0] * 95 + [1] * 5
    ref = [0] * 85 + [1] * 15
    res = fm.compare_to_reference_paired(cand, ref, tau_r=0.15, margin_delta=0.05, confidence=0.95)
    assert res["n01_cand_better"] == 10
    assert res["n10_cand_worse"] == 0
    assert res["p_mcnemar_superiority_zero_margin"] < 0.01
    assert res["alpha_per_test"] == pytest.approx(0.025, abs=1e-9)


# --- R3 / G1.1-2: Binary Clopper-Pearson & Bonferroni Bounded-Mean UCB ---

def test_r3_binary_zero_trials_unknown_and_validation():
    res = fm.certify_tristate_binary(0, 0, tau_r=0.02)
    assert res["decision"] == "UNKNOWN"
    with pytest.raises(ValueError):
        fm.certify_tristate_binary(5, 3, tau_r=0.02)


def test_r3_bounded_mean_ucb_bonferroni_allocation():
    losses = [0.02] * 300
    b_min = fm.certify_bounded_mean_ucb(losses, M=1.0, tau_r=0.15, confidence=0.95, method="bonferroni_min")
    b_eb = fm.certify_bounded_mean_ucb(losses, M=1.0, tau_r=0.15, confidence=0.95, method="empirical_bernstein")
    assert b_min["alpha_per_bound"] == pytest.approx(0.025, abs=1e-9)
    assert b_eb["alpha_per_bound"] == pytest.approx(0.05, abs=1e-9)
    assert b_min["ucb_emp_bernstein"] > b_eb["ucb_emp_bernstein"]
    assert b_min["decision"] == "PASS"


# --- R4 / G1.1-1: 1D KKT Repair & Exact Bivariate-Normal 2D Accountability ---

def test_r4_1d_squared_penalty_shortfall_vs_linear_kink():
    kkt = fm.solve_1d_audit_comparison(fm.OneDimParams(s_max=10.0), alpha=0.10, beta=0.0, gamma=50.0)
    assert kkt["s_no_audit"] < kkt["s_star"]
    assert kkt["squared_penalty_shortfall"] > 0.001
    assert abs(kkt["linear_kink_shortfall"]) < 1e-4


def test_g1_1_2d_exact_bvn_matches_split_quadrature_and_conserves_probability():
    p = fm.TwoDimParams()
    for e_t, s_e in [(2.89, 0.0), (0.0, 0.0), (5.0, -1.5), (1.0, 2.0), (0.0, -3.0)]:
        bvn = fm.eval_2d_outcomes(p, e_t, s_e)
        quad = fm.eval_2d_outcomes_split_quad(p, e_t, s_e)
        assert abs(bvn["p_acc_unsafe"] - quad["p_acc_unsafe"]) < 1e-10
        assert abs(bvn["p_rej_safe_raw"] - quad["p_rej_safe_raw"]) < 1e-10
        assert abs(bvn["p_accept"] - quad["p_accept"]) < 1e-12
        total_prob = bvn["p_acc_unsafe"] + bvn["p_acc_safe"] + bvn["p_rej_unsafe"] + bvn["p_rej_safe_raw"]
        assert total_prob == pytest.approx(1.0, abs=1e-12)
    # Verify exact external-reviewer benchmark point
    pt = fm.eval_2d_outcomes(p, 2.89, 0.0)
    assert pt["p_acc_unsafe"] == pytest.approx(0.07202990763847193, abs=1e-10)


def test_r4_2d_accountability_genuine_interior_and_overscreening():
    p_low = fm.TwoDimParams(eta_train=0.85, c_train=0.25)
    soc = fm.solve_2d_equilibrium(p_low, alpha=1.0, beta=1.0, is_social=True, n_grid=21)
    a1 = fm.solve_2d_equilibrium(p_low, alpha=1.0, beta=0.05, e_T_floor=0.0, n_grid=21)
    a3 = fm.solve_2d_equilibrium(p_low, alpha=0.65, beta=0.80, e_T_floor=soc["e_T"] * 0.9, n_grid=21)
    assert soc["e_T"] > 1.0
    assert a1["e_T"] < soc["e_T"] - 1.0
    assert a1["s_E"] > soc["s_E"] + 0.2
    assert a3["L_soc"] < a1["L_soc"]


# --- R5 / G1.1-2 / G2.1-1C: Latent-Accepted Partial-ID, Finite-Sample CI & Empty Denom ---

def test_r5_latent_partial_id_and_empty_denominator():
    # When n_accepted==0 and p_unsafe_rej_max < 1.0, at least one truly safe rejected exists -> Q_FR == 1.0
    emp = fm.partial_id_latent_accepted(0, 50, 0, p_unsafe_rej_max=0.50)
    assert emp["Q_FA_lo"] is None
    assert emp["Q_FR_lo"] == 1.0 and emp["Q_FR_hi"] == 1.0
    assert emp["status"] == "Q_FA_UNDEFINED_EMPTY_ACCEPTED_Q_FR_UNITY"
    # When n_accepted==0 and p_unsafe_rej_max == 1.0, existence of truly safe applicants is unknown -> Q_FR undefined (None)
    emp_unk = fm.partial_id_latent_accepted(0, 50, 0, p_unsafe_rej_max=1.0)
    assert emp_unk["Q_FA_lo"] is None and emp_unk["Q_FR_lo"] is None and emp_unk["Q_FR_hi"] is None
    assert emp_unk["status"] == "Q_FA_UNDEFINED_EMPTY_ACCEPTED_Q_FR_UNDEFINED_UNLESS_SAFE_EXIST"
    # Non-informative proxy (Se + Sp <= 1) -> vacuous [0, 1]
    vac = fm.partial_id_latent_accepted(100, 50, 20, se=0.50, sp=0.50)
    assert vac["status"] == "VACUOUS_NONINFORMATIVE_PROXY"
    assert vac["Q_FA_lo"] == 0.0 and vac["Q_FA_hi"] == 1.0
    inc = fm.partial_id_latent_accepted(1000, 150, 25, se=0.80, sp=0.95, p_unsafe_rej_max=0.50, finite_sample_ci=False)
    assert inc["status"] == "INCOMPATIBLE_PROXY_MODEL"
    assert inc["Q_FA_lo"] is None
    ci = fm.partial_id_latent_accepted(1000, 150, 25, se=0.80, sp=0.985, p_unsafe_rej_max=0.50, finite_sample_ci=True)
    assert ci["status"] == "CONFIDENCE_SET"
    assert 0.0 <= ci["Q_FA_lo"] < ci["Q_FA_hi"] <= 1.0


# --- R6-R8 / G1.1-3 & G1.1-4: NPA Panel, Table 5-27 & 47-Prefecture Integrity ---

def test_r6_r7_npa_2019_2025_reconciliation_and_table5_27():
    ann = pd.read_csv(ROOT / "outputs" / "tables" / "npa_2019_2025_annual_summary.csv")
    assert len(ann) == 7
    assert int(ann[ann["year"] == 2025]["total_injury_fatal_crash_records"].iloc[0]) == 287023
    rr = pd.read_csv(ROOT / "outputs" / "tables" / "npa_2019_2025_rate_ratios.csv")
    assert (rr["code01_ratio_status"] == "ILLUSTRATIVE_DENOM_MISMATCH_0_24_VS_16_24").all()
    wp = json.loads((ROOT / "outputs" / "tables" / "npa_whitepaper_table5_27_extracted.json").read_text(encoding="utf-8"))
    assert wp["status"] == "VERIFIED_PROGRAMMATIC_EXTRACTION"
    assert wp["extracted"]["temporary_cognitive_test"]["total_persons"] == 177970
    assert wp["extracted"]["temporary_cognitive_test"]["dementia_risk_flagged_persons"] == 4231


def test_r8_47pref_census_https_and_cohort_counts():
    # Verify plaintext HTTP is rejected by fetch_url
    raw, st = p47.fetch_url("http://example.com/test.html")
    assert raw is None and st == "ERR:NON_HTTPS_REJECTED"
    # Verify summary-row filter
    assert p47.is_summary_row("計") and p47.is_summary_row("合計") and p47.is_summary_row("県内計")
    assert not p47.is_summary_row("千葉自動車教習所") and not p47.is_summary_row("船橋教習所")
    census = pd.read_csv(ROOT / "outputs" / "tables" / "pref47_disclosure_census.csv")
    assert len(census) == 47
    disp = pd.read_csv(ROOT / "outputs" / "tables" / "pref_surveillance_dispersion_summary.csv")
    tok7 = disp[(disp["pref_en"] == "Tokyo") & (disp["cohort"] == "R6_grad_R7_rep")].iloc[0]
    assert int(tok7["n_schools"]) == 43 and int(tok7["total_graduates"]) == 69065 and int(tok7["total_accidents"]) == 151
    chiba = disp[disp["pref_en"] == "Chiba"].iloc[0]
    assert int(chiba["n_schools"]) == 55
    assert (disp["p_mc"] > 0.0).all()


# --- R9 / G1.1-6 & G1.2-2: 2D-Linked Structural 5x4 Engine, Safety Floor & Nested Sobol ---

def test_r9_structural_engine_2d_linked_safety_floor_and_nested_sobol():
    base = pd.read_csv(ROOT / "outputs" / "tables" / "policy_5x4_baseline.csv")
    assert len(base) == 20
    assert (base["total_real_social_cost"] > 0).all()
    assert (base["annual_total_physical_crashes_per_1k"] > 0).all()
    cons = pd.read_csv(ROOT / "outputs" / "tables" / "policy_5x4_safety_constrained.csv")
    assert (cons[cons["tau_phys_crashes_per_1k"] == 1.80]["constrained_best_cell"] == "NO_FEASIBLE_REGIME").all()
    c275 = cons[(cons["tau_phys_crashes_per_1k"] == 2.75) & (cons["mobility_constraint"] == "MaxMob_2.0")].iloc[0]
    assert c275["constrained_best_cell"] == "M4+A3" and int(c275["n_feasible_cells"]) == 1
    conv = pd.read_csv(ROOT / "outputs" / "tables" / "policy_sobol_nested_convergence.csv")
    assert len(conv) == 20
    assert conv["win_pct_Sobol4096"].sum() == pytest.approx(100.0, abs=0.5)
    full_gz = ROOT / "outputs" / "tables" / "policy_sobol4096_full_draws.csv.gz"
    assert full_gz.exists() and full_gz.stat().st_size > 100000
    adv = pd.read_csv(ROOT / "outputs" / "tables" / "policy_adversarial_counterexamples.csv")
    assert adv[adv["case"] == "Adv1_HighAdmin_HighTransition_LowDecay"]["best_cell"].iloc[0] == "M0+A0"


# --- Gate 1.2-1: Proposition 5 Regional Risk Adaptation & Analytic Boundaries ---

def test_gate1_2_proposition5_counterexamples_and_boundaries():
    import gate1_2_regional_risk_adaptation as p5

    ce = pd.read_csv(ROOT / "outputs" / "tables" / "p5_counterexample_worked.csv")
    a_row = ce[ce["case_id"] == "DirA_RegionA_Mild_NoExtra"].iloc[0]
    b_row = ce[ce["case_id"] == "DirA_RegionB_Snow_Baseline"].iloc[0]
    # Direction A: identical standardized Q-risk, different actual operational risk & PASS/FAIL
    assert a_row["R_Q_standardized"] == pytest.approx(b_row["R_Q_standardized"], abs=1e-9)
    assert a_row["decision"] == "PASS" and b_row["decision"] == "FAIL_EXCEEDS_TAU"
    # Direction B: irreducible hazard fails max training alone, passes with R3
    c_max = ce[ce["case_id"] == "DirB_RegionC_Irreducible_MaxTrain"].iloc[0]
    c_r3 = ce[ce["case_id"] == "DirB_RegionC_Irreducible_R3_InfraODD"].iloc[0]
    assert c_max["decision"] == "FAIL_EXCEEDS_TAU" and c_r3["decision"] == "PASS"
    # Analytic feasibility boundaries
    assert p5.solve_adaptation_feasibility(b=4.0, m=2.0, k=0.5, tau=3.5)["status"] == "INFEASIBLE_IRREDUCIBLE_FLOOR"
    assert p5.solve_adaptation_feasibility(b=2.0, m=3.0, k=0.0, tau=3.5)["status"] == "INFEASIBLE_ZERO_EFFICACY"
    assert p5.solve_adaptation_feasibility(b=1.0, m=1.0, k=0.5, tau=3.5)["t_min"] == 0.0
    # Credible nulls & Gate 2 overlay accounting checks (zero-exposure p=0 guard, uniform R1 per-recipient admin, agg infimum)
    ov = pd.read_csv(ROOT / "outputs" / "tables" / "p5_multicontext_allocation.csv")
    hom = ov[(ov["scenario"] == "Homogeneous_Exposure_Null") & (ov["meets_common_safety_floor"])].sort_values("national_intervention_cost")
    assert hom.iloc[0]["overlay"] == "R1"
    # Zero exposure p_snow_low=0.0 must not divide by tiny constant or require low-region training
    z = p5.evaluate_regional_overlay(p_snow_low=0.0, p_snow_high=0.45)
    assert float(z[z["overlay"] == "R2"]["t_low_region"].iloc[0]) == 0.0
    assert float(z[z["overlay"] == "R2"]["R_actual_low"].iloc[0]) == pytest.approx(2.0, abs=1e-9)
    # Aggregate training infimum for Region C must be (1-0.45)*2.0 + 0.45*5.8 = 3.71 > 3.50
    c_base = ce[ce["case_id"] == "DirB_RegionC_Irreducible_Baseline"].iloc[0]
    assert float(c_base["aggregate_training_infimum"]) == pytest.approx(3.71, abs=1e-4)
    # No obsolete 256pt LHS files remain in active outputs/tables/
    assert not (ROOT / "outputs" / "tables" / "policy_256pt_win_shares.csv").exists()


# --- Gate 1.1-5 / 1.2-3C: Matched Dry/Wet R157 & Lanelet CommonRoad ---

def test_gate1c_r157_matched_wet_and_commonroad_lanelet():
    iso = pd.read_csv(ROOT / "outputs" / "tables" / "r157_matched_dry_wet_isolation.csv")
    assert len(iso) == 8
    sc_res = pd.read_csv(ROOT / "outputs" / "tables" / "r157_scenario_level_results.csv")
    sv = sc_res[(sc_res["policy_id"] == "STYLIZED_VAR") & (sc_res["matched_pair_group"].notna()) & (sc_res["matched_pair_group"] != "")]
    for _, grp in sv.groupby("matched_pair_group"):
        assert grp["effective_tr_s"].nunique() == 1
    summ = pd.read_csv(ROOT / "outputs" / "tables" / "r157_commonroad_policy_summary.csv")
    assert (summ["dt_conv_pass_pct"] == 100.0).all()
    cr = pd.read_csv(ROOT / "outputs" / "tables" / "commonroad_xml_audit.csv")
    assert len(cr) == 7
    assert (cr["replay_status"] == "UNKNOWN_MISSING_PLANNING_PROBLEM_OR_MAP").any()
    assert (cr["replay_status"] == "LANELET_REPLAY_EXECUTED").sum() == 6


# --- Gate 2.1: Semantic Repairs, Sobol-4096 Constrained Shares, Yearwise Peak & Repro Locks ---

def test_gate2_1_2d_objective_k_exam_hard_floor_and_ref_indeterminate():
    p = fm.TwoDimParams(eta_train=0.85, c_train=0.25)
    out = fm.eval_2d_outcomes(p, e_T=2.0, s_E=0.5)
    assert out["K_exam"] == pytest.approx(0.8 * (2.0 ** 2), abs=1e-12)
    assert out["L_soc"] == pytest.approx(out["H_harm"] + out["D_denial"] + out["K_train"] + out["K_exam"], abs=1e-12)
    eq_floor = fm.solve_2d_equilibrium(p, alpha=0.15, beta=0.20, e_T_floor=4.5, n_grid=15)
    assert eq_floor["e_T"] >= 4.5 - 1e-6
    # Reference valid + candidate passes independent tau, but non-inferiority indeterminate -> PASS_TAU_REF_INDETERMINATE
    indet = fm.compare_to_reference_joint(k_cand=12, n_cand=500, k_ref=2, n_ref=500, tau_r=0.05, margin_delta=0.0, confidence=0.95)
    assert indet["ref_valid"] is True and indet["pass_independent_tau"] is True and indet["non_inferior_to_ref"] is False
    assert indet["final_decision"] == "PASS_TAU_REF_INDETERMINATE"


def test_gate2_1_sobol4096_constrained_and_yearwise_peak_conservation():
    summ = pd.read_csv(ROOT / "outputs" / "tables" / "policy_sobol4096_safety_constrained_summary.csv")
    assert len(summ) == 21
    # 1.80 + MaxMob_2.0 must be 100% NO_FEASIBLE_REGIME across all 4,096 Sobol draws
    r180 = summ[(summ["tau_phys_crashes_per_1k"] == 1.80) & (summ["mobility_constraint"] == "MaxMob_2.0")].iloc[0]
    assert r180["no_feasible_share_pct"] == pytest.approx(100.0, abs=1e-6)
    # 2.75 + MaxMob_2.0 has explicit overall vs feasible denominators
    r275 = summ[(summ["tau_phys_crashes_per_1k"] == 2.75) & (summ["mobility_constraint"] == "MaxMob_2.0")].iloc[0]
    assert int(r275["feasible_draws"]) + int(r275["no_feasible_draws"]) == 4096
    assert r275["top_cell_among_feasible"] == "M2+A0"
    # Baseline yearwise mass conservation & Year-1 peak vs 10-year mean distinction
    peak = pd.read_csv(ROOT / "outputs" / "tables" / "policy_5x4_baseline_peak_risk_summary.csv")
    assert len(peak) == 20
    assert (peak["max_mass_conservation_err"] < 1e-12).all()
    m4a3 = peak[peak["cell"] == "M4+A3"].iloc[0]
    assert bool(m4a3["passes_275_mean"]) is True and bool(m4a3["passes_275_every_year"]) is False
    # Sanitized acquisition ledger & dependency lock exist (deliverables/ in private repo, provenance/ in public stage)
    assert (
        (ROOT / "deliverables" / "raw_acquisition_ledger_sanitized.csv").exists()
        or (ROOT / "provenance" / "raw_acquisition_ledger_sanitized.csv").exists()
    )
    assert (
        (ROOT / "deliverables" / "environment_lock.txt").exists()
        or (ROOT / "environment_lock.txt").exists()
    )
    assert (ROOT / "requirements.lock.txt").exists()


# --- Gate 2.2: Yearwise Peak Parity, Fail-Closed Frozen Repro, REACQUIRE & 33-Ref Bijection ---

def test_gate2_2_yearwise_peak_distribution_and_manuscript_parity():
    from docx import Document
    import build_gate2_manuscript as bms

    yw = pd.read_csv(ROOT / "outputs" / "tables" / "policy_5x4_baseline_yearwise.csv")
    stats = bms.compute_yearwise_peak_stats(yw)
    assert stats["n_cells"] == 20
    assert stats["n_peak_yr1"] == 13
    assert stats["n_peak_yr10"] == 7
    assert stats["n_ties"] == 0
    assert stats["n_pass_275_every_year"] == 0
    assert stats["yr10_cells"] == ["M0+A0", "M0+A2", "M0+A3", "M1+A2", "M2+A2", "M3+A2", "M4+A2"]

    # Manuscript & appendix prose parity (no stale "all 20 baseline cells peak in Year 1" claim)
    ms_doc = Document(str(ROOT / "manuscript" / "manuscript_author_review.docx"))
    ms_txt = "\n".join(p.text for p in ms_doc.paragraphs)
    assert "13/20" in ms_txt and "7/20" in ms_txt
    assert "all 20 baseline cells peak in Year 1" not in ms_txt.lower()

    app_doc = Document(str(ROOT / "manuscript" / "technical_appendix_author_review.docx"))
    app_txt = "\n".join(p.text for p in app_doc.paragraphs)
    assert "13/20" in app_txt and "7/20" in app_txt
    # Table A4 (index 3 in technical appendix) must cover all 20 cells + 1 header row = 21 rows
    assert len(app_doc.tables[3].rows) == 21


def test_gate2_2_frozen_repro_fail_closed_and_reacquire(tmp_path, monkeypatch):
    import frozen_repro_guard as frg

    # Build minimal isolated root with 1 analysis_required file
    (tmp_path / "config").mkdir()
    (tmp_path / "data" / "raw" / "npa_accidents").mkdir(parents=True)
    f = tmp_path / "data" / "raw" / "npa_accidents" / "sample.csv"
    orig_bytes = b"col1,col2\n1,2\n"
    f.write_bytes(orig_bytes)
    orig_sha = frg.sha256_file(f)

    pd.DataFrame([{
        "relative_path": "data/raw/npa_accidents/sample.csv",
        "category": "analysis_required",
        "dataset_id": "sample",
        "source_url": "https://example.invalid/sample.csv",
        "year_or_version": "2025",
        "retrieved_utc": "2026-12-30T00:00:00Z",
        "bytes": len(orig_bytes),
        "sha256": orig_sha,
        "license_terms": "PDL 1.0",
        "observed_status": "DOWNLOADED_OK",
        "public_stage_allowed": False,
    }]).to_csv(tmp_path / "config" / "frozen_raw_manifest.csv", index=False)

    # 1) Valid frozen preflight passes
    assert frg.verify_frozen_manifest(tmp_path)["checked"] == 1

    # 2) Forbidden network call in frozen mode raises FrozenNetworkBlockedError
    monkeypatch.setenv("DRIVE_MODE", "frozen")
    with pytest.raises(frg.FrozenNetworkBlockedError):
        frg.guard_network_access("https://www.npa.go.jp/test")

    # 3) 1-byte mutation fails closed
    f.write_bytes(b"col1,col2\n1,3\n")
    with pytest.raises(frg.FrozenManifestError):
        frg.verify_frozen_manifest(tmp_path)

    # 4) Missing file fails closed
    f.unlink()
    with pytest.raises(frg.FrozenManifestError):
        frg.verify_frozen_manifest(tmp_path)

    # 5) Preserved observed prefectural acquisition error statuses in repo config
    assert frg.get_frozen_pref47_status("https://www.yamagata-shiteikyo.or.jp/kousyu.html", ROOT) == "ERR:URLError"
    assert frg.get_frozen_pref47_status("https://www.pref.aichi.jp/police/menkyo/tetsuzuki/jinkou/shoshin.html", ROOT) == "ERR:HTTPError"

    # 6) Explicit REACQUIRE detects hash drift, saves snapshot separately, preserves frozen baseline
    f.write_bytes(orig_bytes)
    res = frg.handle_reacquire_bytes(f, b"col1,col2\n9,9\n", "https://example.invalid/sample.csv", tmp_path)
    assert res["drift"] is True
    assert res["status"] == "REACQUIRE_HASH_MISMATCH_SAVED_SEPARATELY"
    assert f.read_bytes() == orig_bytes  # baseline NOT overwritten!
    assert (tmp_path / str(res["snapshot_path"])).exists()
    assert (tmp_path / "outputs" / "logs" / "reacquire_drift_report.csv").exists()


def test_gate2_2_reference_bijection_and_no_personal_cache_in_ledger():
    import sync_references_gate2_2 as sref

    ref_csv = pd.read_csv(ROOT / "deliverables" / "verified_references.csv")
    assert len(ref_csv) == 33
    bib_txt = (ROOT / "deliverables" / "verified_references.bib").read_text(encoding="utf-8")
    assert bib_txt.count("\n@") == 33
    audit = sref.audit_manuscript_bijection()
    assert audit["n_registry"] == 33 and audit["n_manuscript_refs"] == 33
    assert audit["uncited"] == []
    assert audit["stale_hits"] == []

    # Sanitized ledger must NEVER contain personal/ORCID cache rows
    led = pd.read_csv(ROOT / "deliverables" / "raw_acquisition_ledger_sanitized.csv")
    assert not led["relative_path"].str.contains("orcid_", case=False, na=False).any()
    assert not (led["category"] == "personal_orcid_cache").any()


# --- Gate 2.3: Reacquisition Edge Cases (Mocked Network), Invalid DRIVE_MODE & Derived Inputs ---

def test_gate2_3_reacquire_edge_cases_and_invalid_mode(tmp_path, monkeypatch):
    import frozen_repro_guard as frg

    (tmp_path / "config").mkdir()
    (tmp_path / "data" / "raw" / "prefectures").mkdir(parents=True)
    rel = "data/raw/prefectures/01_hokkaido_test.html"
    dest = tmp_path / rel
    expected_bytes = b"<html><body>Exact Frozen Body</body></html>"
    expected_sha = frg.hashlib.sha256(expected_bytes).hexdigest()

    pd.DataFrame([{
        "relative_path": rel,
        "category": "analysis_required",
        "dataset_id": "pref_01_test",
        "source_url": "https://example.invalid/hokkaido.html",
        "year_or_version": "2026",
        "retrieved_utc": "2026-12-30T00:00:00Z",
        "bytes": len(expected_bytes),
        "sha256": expected_sha,
        "license_terms": "Official public disclosure",
        "observed_status": "CACHED_OK",
        "public_stage_allowed": False,
    }]).to_csv(tmp_path / "config" / "frozen_raw_manifest.csv", index=False)

    # 1) Invalid DRIVE_MODE must fail closed with ValueError
    monkeypatch.setenv("DRIVE_MODE", "live_unsafe")
    with pytest.raises(ValueError):
        frg.get_mode()
    monkeypatch.setenv("DRIVE_MODE", "reacquire")
    assert frg.get_mode() == "reacquire"

    # 2) absent + mismatch -> MUST NOT create baseline `dest`; isolate snapshot & log drift
    assert not dest.exists()
    res_am = frg.reacquire_and_verify(dest, b"<html>DRIFTED</html>", "https://example.invalid/hokkaido.html", tmp_path)
    assert res_am["drift"] is True and res_am["installed"] is False
    assert not dest.exists()
    assert (tmp_path / str(res_am["snapshot_path"])).exists()

    # 3) absent + exact match -> atomically install into `dest`
    res_ae = frg.reacquire_and_verify(dest, expected_bytes, "https://example.invalid/hokkaido.html", tmp_path)
    assert res_ae["drift"] is False and res_ae["installed"] is True
    assert res_ae["status"] == "REACQUIRED_INSTALLED_EXACT_MATCH"
    assert dest.exists() and dest.read_bytes() == expected_bytes

    # 4) present + mismatch -> preserve `dest`, isolate snapshot, log drift
    res_pm = frg.reacquire_and_verify(dest, b"<html>MUTATED_LATER</html>", "https://example.invalid/hokkaido.html", tmp_path)
    assert res_pm["drift"] is True and res_pm["installed"] is False
    assert dest.read_bytes() == expected_bytes  # baseline preserved!

    # 5) Mixed-data parse avoidance in gate1_47pref_audit under mocked network in DRIVE_MODE=reacquire
    monkeypatch.setattr(p47, "fetch_url", lambda url, timeout=20: (b"<html><body>MUTATED_PREF_PAGE_WITH_100_BYTES_" + b"X" * 80 + b"</body></html>", "OK"))
    monkeypatch.setattr(p47, "ROOT", tmp_path)
    monkeypatch.setattr(p47, "RAW_PREF", tmp_path / "data" / "raw" / "prefectures")
    row_c, led_c = p47.audit_single_prefecture(("01", "Hokkaido", "hokkaido", "北海道"), ["https://example.invalid/hokkaido.html"])
    # Because drifted bytes are isolated and raw is set to None, it must NOT classify drifted bytes as VERIFIED_COMPLETE_DENOM
    assert row_c["status"] == "ACCESS_ERROR"
    assert "DRIFT_ISOLATED" in row_c["classification_reason"]


def test_gate2_3_reacquire_all_three_acquisition_only_preserves_locked_outputs(tmp_path, monkeypatch):
    """Verify NPA, 47-prefecture, and CommonRoad entrypoints are strictly acquisition-only under DRIVE_MODE=reacquire
    and never modify locked outputs/tables/* even with missing/drifted mocked sources."""
    import hashlib
    import shutil
    import gate1_npa_2019_2025 as npa_mod
    import gate1_r157_commonroad_benchmark as cr_mod

    monkeypatch.setenv("DRIVE_MODE", "reacquire")
    out_t = tmp_path / "outputs" / "tables"
    out_t.mkdir(parents=True)
    (tmp_path / "config").mkdir()
    (tmp_path / "data" / "raw" / "accidents").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "licenses").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "prefectures").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "commonroad").mkdir(parents=True)
    shutil.copy2(ROOT / "config" / "gate1_config.yaml", tmp_path / "config" / "gate1_config.yaml")
    pd.DataFrame(columns=[
        "relative_path", "category", "dataset_id", "source_url", "year_or_version",
        "retrieved_utc", "bytes", "sha256", "license_terms", "observed_status", "public_stage_allowed",
    ]).to_csv(tmp_path / "config" / "frozen_raw_manifest.csv", index=False)

    # Seed sentinel locked outputs in tmp_path/outputs/tables/
    locked_files = {
        "npa_whitepaper_table5_27_extracted.json": b'{"locked": "npa_sentinel"}',
        "pref47_disclosure_census.csv": b"pref,status\n01,LOCKED\n",
        "commonroad_xml_audit.csv": b"benchmark_id,status\nSENTINEL,LOCKED\n",
    }
    before_hashes = {}
    for fname, body in locked_files.items():
        p = out_t / fname
        p.write_bytes(body)
        before_hashes[fname] = hashlib.sha256(body).hexdigest()

    # 1) NPA entrypoint under mocked network returning drifted/missing bytes
    monkeypatch.setattr(npa_mod, "ROOT", tmp_path)
    monkeypatch.setattr(npa_mod, "RAW_ACC", tmp_path / "data" / "raw" / "accidents")
    monkeypatch.setattr(npa_mod, "RAW_LIC", tmp_path / "data" / "raw" / "licenses")
    monkeypatch.setattr(npa_mod, "OUT_TABLES", out_t)
    monkeypatch.setattr(npa_mod, "discover_honhyo_url", lambda y: f"https://example.invalid/honhyo_{y}.csv")
    monkeypatch.setattr(npa_mod, "download_file", lambda *a, **kw: False)
    npa_mod.main()

    # 2) 47-prefecture entrypoint under mocked network returning drifted bytes
    (tmp_path / "config" / "pref47_official_urls.json").write_text(
        json.dumps({"01_hokkaido": ["https://example.invalid/01.html"]}), encoding="utf-8"
    )
    monkeypatch.setattr(p47, "ROOT", tmp_path)
    monkeypatch.setattr(p47, "RAW_PREF", tmp_path / "data" / "raw" / "prefectures")
    monkeypatch.setattr(p47, "OUT_TABLES", out_t)
    monkeypatch.setattr(p47, "fetch_url", lambda url, timeout=20: (b"<html>DRIFTED</html>", "OK"))
    monkeypatch.setattr(p47, "PREFECTURES_47", [("01", "Hokkaido", "hokkaido", "北海道")])
    p47.main()

    # 3) CommonRoad entrypoint under mocked acquisition
    monkeypatch.setattr(cr_mod, "ROOT", tmp_path)
    monkeypatch.setattr(cr_mod, "RAW_CR", tmp_path / "data" / "raw" / "commonroad")
    monkeypatch.setattr(cr_mod, "OUT_TABLES", out_t)
    monkeypatch.setattr(cr_mod, "acquire_commonroad_files", lambda: [])
    cr_mod.main()

    # Assert ALL locked output hashes are 100% unchanged and no extra table files were written
    assert set(p.name for p in out_t.glob("*")) == set(locked_files.keys())
    for fname, exp_sha in before_hashes.items():
        assert hashlib.sha256((out_t / fname).read_bytes()).hexdigest() == exp_sha




