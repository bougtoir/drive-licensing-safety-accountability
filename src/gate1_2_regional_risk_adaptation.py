#!/usr/bin/env python3
"""
DRIVE Gate 1.2 — Proposition 5: Regional Risk Adaptation vs. Risk Adjustment
============================================================================
Formalizes the distinction between:
  - Causal/quality attribution via standardized risk R^Q_r(a) = sum_e Q(e) R_r(e, a)
  - Actual operational-context safety assurance R_r(a) = sum_e P_r(e) R_r(e, a) <= tau
under an independently governed common physical risk ceiling tau (expected crashes
per 1,000 driver-years — strictly physical units BEFORE monetization).

Demonstrates:
  1. Bidirectional two-region worked counterexamples (exact synthetic numbers, NOT empirical data):
     - Direction A: Equal conditional risks & equal Q-standardized risk, yet unequal actual
       operational risk and adaptation obligation due to different P_r(e).
     - Direction B (Converse): High actual risk driven by irreducible floor b >= tau or k = 0,
       where training-only is mathematically infeasible and R3 (infrastructure/ODD/alternative
       mobility) is required — certifiers are not penalized for impossible missions.
  2. Exact analytic feasibility boundaries for R(t) = b + m * exp(-k * t) with cap t_max.
  3. Multi-context modular intervention optimization (R0..R3) across two stylized synthetic
     regions + cross-region travelers (recognition based on demonstrated scope, never domicile).
  4. High-resolution 2D regime maps for Figure 5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. EXACT ANALYTIC SUBMODEL: R(t) = b + m * exp(-k * t), t in [0, t_max]
# =============================================================================

def solve_adaptation_feasibility(
    b: float,
    m: float,
    k: float,
    tau: float,
    t_max: float = 3.0,
) -> Dict[str, object]:
    """
    Exact analytic solver for minimal training intensity t_min >= 0 satisfying
    R(t) = b + m * exp(-k * t) <= tau subject to t in [0, t_max].
    All risk quantities (b, m, tau) are in common physical units (crashes / 1,000 driver-years).
    """
    r0 = b + m
    r_at_tmax = b + m * math.exp(-k * t_max) if k > 0.0 else r0
    gap_0 = max(0.0, r0 - tau)
    opp_gap_train = r0 - r_at_tmax  # counterfactual maximum reduction achievable by training alone

    if r0 <= tau + 1e-12:
        return {
            "b_irreducible": b, "m_amenable": m, "k_efficacy": k, "tau": tau, "t_max": t_max,
            "R_t0": round(r0, 4), "R_tmax": round(r_at_tmax, 4),
            "operational_safety_gap_t0": 0.0,
            "counterfactual_train_opportunity_gap": round(opp_gap_train, 4),
            "t_min": 0.0,
            "feasible_training_only": True,
            "status": "FEASIBLE_NO_EXTRA_TRAINING",
        }
    if m <= 1e-12:
        return {
            "b_irreducible": b, "m_amenable": m, "k_efficacy": k, "tau": tau, "t_max": t_max,
            "R_t0": round(r0, 4), "R_tmax": round(r_at_tmax, 4),
            "operational_safety_gap_t0": round(gap_0, 4),
            "counterfactual_train_opportunity_gap": 0.0,
            "t_min": None,
            "feasible_training_only": False,
            "status": "INFEASIBLE_NO_AMENABLE_RISK",
        }
    if k <= 1e-12:
        return {
            "b_irreducible": b, "m_amenable": m, "k_efficacy": k, "tau": tau, "t_max": t_max,
            "R_t0": round(r0, 4), "R_tmax": round(r_at_tmax, 4),
            "operational_safety_gap_t0": round(gap_0, 4),
            "counterfactual_train_opportunity_gap": 0.0,
            "t_min": None,
            "feasible_training_only": False,
            "status": "INFEASIBLE_ZERO_EFFICACY",
        }
    if tau <= b + 1e-12:
        return {
            "b_irreducible": b, "m_amenable": m, "k_efficacy": k, "tau": tau, "t_max": t_max,
            "R_t0": round(r0, 4), "R_tmax": round(r_at_tmax, 4),
            "operational_safety_gap_t0": round(gap_0, 4),
            "counterfactual_train_opportunity_gap": round(opp_gap_train, 4),
            "t_min": None,
            "feasible_training_only": False,
            "status": "INFEASIBLE_IRREDUCIBLE_FLOOR",
        }

    t_req = (1.0 / k) * math.log(m / (tau - b))
    if t_req <= t_max + 1e-12:
        return {
            "b_irreducible": b, "m_amenable": m, "k_efficacy": k, "tau": tau, "t_max": t_max,
            "R_t0": round(r0, 4), "R_tmax": round(r_at_tmax, 4),
            "operational_safety_gap_t0": round(gap_0, 4),
            "counterfactual_train_opportunity_gap": round(opp_gap_train, 4),
            "t_min": t_req,
            "feasible_training_only": True,
            "status": "FEASIBLE_TRAINING_ONLY",
        }
    return {
        "b_irreducible": b, "m_amenable": m, "k_efficacy": k, "tau": tau, "t_max": t_max,
        "R_t0": round(r0, 4), "R_tmax": round(r_at_tmax, 4),
        "operational_safety_gap_t0": round(gap_0, 4),
        "counterfactual_train_opportunity_gap": round(opp_gap_train, 4),
        "t_min": round(t_req, 4),
        "feasible_training_only": False,
        "status": "INFEASIBLE_TRAINING_CAP_EXCEEDED",
    }


# =============================================================================
# 2. BIDIRECTIONAL TWO-REGION WORKED COUNTEREXAMPLES (EXACT SYNTHETIC UNITS)
# =============================================================================

def build_worked_counterexamples() -> pd.DataFrame:
    """
    Common physical unit: expected crashes per 1,000 driver-years.
    National reference exposure Q = {dry: 0.80, adverse: 0.20}, independent ceiling tau = 3.50.
    """
    q_dry, q_adv = 0.80, 0.20
    tau = 3.50

    cases = [
        # Direction A: Identical conditional risks & identical Q-standardized risk (3.00),
        # yet Region A passes (2.50 <= 3.50) while Region B fails (4.25 > 3.50) and needs adaptation!
        ("DirA_RegionA_Mild_NoExtra", "Direction_A_Amenable_Snow", 0.90, 0.10, 2.0, 2.5, 4.5, 0.60, 0.0, 0.0),
        ("DirA_RegionB_Snow_Baseline", "Direction_A_Amenable_Snow", 0.55, 0.45, 2.0, 2.5, 4.5, 0.60, 0.0, 0.0),
        ("DirA_RegionB_Snow_WithTraining", "Direction_A_Amenable_Snow", 0.55, 0.45, 2.0, 2.5, 4.5, 0.60, 0.80, 0.0),
        # Direction B (Converse): High actual risk driven by irreducible floor b=5.8 (or k=0):
        # training alone CANNOT meet tau=3.50; infrastructure/ODD mitigation (R3) is required!
        ("DirB_RegionC_Irreducible_Baseline", "Direction_B_Irreducible_Hazard", 0.55, 0.45, 2.0, 5.8, 1.2, 0.60, 0.0, 0.0),
        ("DirB_RegionC_Irreducible_MaxTrain", "Direction_B_Irreducible_Hazard", 0.55, 0.45, 2.0, 5.8, 1.2, 0.60, 3.0, 0.0),
        ("DirB_RegionC_Irreducible_R3_InfraODD", "Direction_B_Irreducible_Hazard", 0.55, 0.45, 2.0, 5.8, 1.2, 0.60, 0.80, 2.6),
        ("DirB_RegionD_ZeroEfficacy_k0", "Direction_B_Zero_Efficacy", 0.55, 0.45, 2.0, 2.5, 4.5, 0.00, 3.0, 0.0),
    ]
    rows = []
    for cid, family, p_dry, p_adv, r_dry, b_adv, m_adv, k_adv, t_int, infra_red in cases:
        b_eff = max(0.5, b_adv - infra_red)
        r_adv = b_eff + m_adv * math.exp(-k_adv * t_int)
        r_actual = p_dry * r_dry + p_adv * r_adv
        r_std_q = q_dry * r_dry + q_adv * r_adv
        r_agg_inf = p_dry * r_dry + p_adv * b_eff
        gap = max(0.0, r_actual - tau)
        rows.append(
            {
                "case_id": cid,
                "counterexample_direction": family,
                "P_dry": p_dry,
                "P_adverse": p_adv,
                "R_dry": round(r_dry, 4),
                "R_adverse": round(r_adv, 4),
                "R_actual_operational": round(r_actual, 4),
                "R_Q_standardized": round(r_std_q, 4),
                "aggregate_training_infimum": round(r_agg_inf, 4),
                "tau_independent": tau,
                "operational_safety_gap": round(gap, 4),
                "training_intensity_t": t_int,
                "infra_b_reduction": infra_red,
                "decision": "PASS" if r_actual <= tau + 1e-12 else "FAIL_EXCEEDS_TAU",
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# 3. MULTI-CONTEXT MODULAR INTERVENTION OPTIMIZATION (R0, R1, R2, R3)
# =============================================================================

def evaluate_regional_overlay(
    p_snow_low: float = 0.10,
    p_snow_high: float = 0.45,
    r_dry: float = 2.0,
    b_snow: float = 2.5,
    m_snow: float = 4.5,
    k_snow: float = 0.60,
    tau: float = 3.50,
    t_max: float = 3.0,
    c_train_per_unit: float = 0.65,
    c_module_admin: float = 0.18,
    c_infra_per_driver: float = 1.40,
    infra_b_reduction: float = 2.20,
    pop_share_low: float = 0.70,
    cross_region_traveler_share: float = 0.12,
) -> pd.DataFrame:
    """
    Compare modular regional adaptation overlays R0..R3 across two stylized synthetic regions
    (Low-Hazard Urban vs High-Hazard Winter-Rural) + cross-region travelers who hold the national
    core credential and either complete the scope-specific snow module or use assisted/transfer
    alternatives — eligibility strictly by demonstrated operational scope, never domicile.
    """
    pop_share_high = 1.0 - pop_share_low
    b_snow_r3 = max(0.5, b_snow - infra_b_reduction)

    def _solve_region_t_req(p_snow: float, b_s: float) -> float:
        # Exact zero-exposure guard: when P_snow == 0, adverse context never occurs (dry-only risk, zero training).
        if p_snow <= 1e-12:
            return 0.0
        # Aggregate training feasibility depends on aggregate infimum (1 - p_snow)*r_dry + p_snow*b_s vs tau.
        tau_snow_allowed = (tau - (1.0 - p_snow) * r_dry) / p_snow
        sol = solve_adaptation_feasibility(b_s, m_snow, k_snow, tau_snow_allowed, t_max=t_max)
        return float(sol["t_min"]) if sol["feasible_training_only"] else t_max

    def _eval_strategy(
        code: str,
        name: str,
        t_low: float,
        t_high: float,
        use_infra_high: bool,
        admin_per_recipient: float,
        charge_admin_all: bool = False,
    ) -> Dict[str, object]:
        b_h = b_snow_r3 if use_infra_high else b_snow
        r_snow_l = (b_snow + m_snow * math.exp(-k_snow * t_low)) if k_snow > 0 else (b_snow + m_snow)
        r_snow_h = (b_h + m_snow * math.exp(-k_snow * t_high)) if k_snow > 0 else (b_h + m_snow)
        r_act_l = (1.0 - p_snow_low) * r_dry + p_snow_low * r_snow_l
        r_act_h = (1.0 - p_snow_high) * r_dry + p_snow_high * r_snow_h
        # Cross-region travelers from low region entering high region: under R2/R3 they complete
        # incremental scope training max(0, t_high - t_low) to attain effective training t_high.
        t_cross = max(t_low, t_high) if code in ("R2", "R3") else t_low
        r_snow_x = (b_h + m_snow * math.exp(-k_snow * t_cross)) if k_snow > 0 else (b_h + m_snow)
        r_act_x = (1.0 - p_snow_high) * r_dry + p_snow_high * r_snow_x

        feasible = (r_act_l <= tau + 1e-9) and (r_act_h <= tau + 1e-9) and (r_act_x <= tau + 1e-9)
        # Consistent per-recipient administrative cost: every driver receiving a module (including low-region
        # recipients under uniform R1 or when t_low > 0 under R2/R3) pays admin_per_recipient once.
        admin_l = admin_per_recipient if (charge_admin_all or t_low > 1e-12) else 0.0
        admin_h = admin_per_recipient if (charge_admin_all or t_high > 1e-12) else 0.0
        cost_l = t_low * c_train_per_unit + admin_l
        cost_h = t_high * c_train_per_unit + (c_infra_per_driver if use_infra_high else 0.0) + admin_h
        # Cross-region travelers already hold training t_low; charge ONLY incremental training & module admin once.
        dt_cross = max(0.0, t_cross - t_low)
        cost_x = (dt_cross * c_train_per_unit + admin_per_recipient) if dt_cross > 1e-12 else 0.0
        nat_cost = pop_share_low * cost_l + pop_share_high * cost_h + pop_share_low * cross_region_traveler_share * cost_x
        return {
            "overlay": code,
            "description": name,
            "t_low_region": round(t_low, 4),
            "t_high_region": round(t_high, 4),
            "R_actual_low": round(r_act_l, 4),
            "R_actual_high": round(r_act_h, 4),
            "R_actual_cross_traveler": round(r_act_x, 4),
            "tau_common": tau,
            "meets_common_safety_floor": feasible,
            "national_intervention_cost": float(nat_cost),
        }

    t_req_l = _solve_region_t_req(p_snow_low, b_snow)
    t_req_h = _solve_region_t_req(p_snow_high, b_snow)
    t_req_r3 = _solve_region_t_req(p_snow_high, b_snow_r3)

    rows = [
        _eval_strategy("R0", "No supplemental regional training", 0.0, 0.0, False, 0.0, charge_admin_all=False),
        _eval_strategy("R1", "Uniform national supplemental training (both regions)", max(t_req_l, t_req_h), max(t_req_l, t_req_h), False, 0.05, charge_admin_all=True),
        _eval_strategy("R2", "Context-specific scope module (high-hazard + opting-in travelers)", t_req_l, t_req_h, False, c_module_admin, charge_admin_all=False),
        _eval_strategy("R3", "Modeled infrastructure mitigation (b reduction) + targeted training", t_req_l, t_req_r3, True, c_module_admin, charge_admin_all=False),
    ]
    return pd.DataFrame(rows)


def build_regime_heatmap_grids() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate two high-resolution 2D regime maps (31x31 each):
      Grid A: controllable hazard m_snow in [0.0, 6.0] vs training efficacy k_snow in [0.0, 1.5]
      Grid B: irreducible floor b_snow in [1.5, 6.5] vs independent ceiling tau in [2.0, 5.0]
    Winner among {R0, R1, R2, R3} is the lowest-cost FEASIBLE overlay, or NO_FEASIBLE if none satisfies tau.
    """
    def _pick_winner(df: pd.DataFrame) -> Tuple[str, float]:
        feas = df[df["meets_common_safety_floor"]]
        if feas.empty:
            return "NO_FEASIBLE", float("nan")
        best = feas.sort_values("national_intervention_cost").iloc[0]
        return str(best["overlay"]), float(best["national_intervention_cost"])

    rows_a = []
    for m_val in np.linspace(0.0, 6.0, 31):
        for k_val in np.linspace(0.0, 1.5, 31):
            df = evaluate_regional_overlay(m_snow=float(m_val), k_snow=float(k_val), b_snow=2.5, tau=3.50)
            win, cost = _pick_winner(df)
            rows_a.append({"m_snow": round(float(m_val), 4), "k_snow": round(float(k_val), 4), "best_feasible_overlay": win, "min_feasible_cost": cost})

    rows_b = []
    for b_val in np.linspace(1.5, 6.5, 31):
        for tau_val in np.linspace(2.0, 5.0, 31):
            df = evaluate_regional_overlay(b_snow=float(b_val), tau=float(tau_val), m_snow=4.5, k_snow=0.60)
            win, cost = _pick_winner(df)
            rows_b.append({"b_snow": round(float(b_val), 4), "tau": round(float(tau_val), 4), "best_feasible_overlay": win, "min_feasible_cost": cost})

    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def main() -> None:
    # 1. Worked bidirectional counterexamples
    ce_df = build_worked_counterexamples()
    ce_df.to_csv(OUT_TABLES / "p5_counterexample_worked.csv", index=False)

    # 2. All 6 analytic feasibility boundary cases
    fb_cases = [
        ("1_Already_Compliant", solve_adaptation_feasibility(b=1.5, m=1.5, k=0.6, tau=3.5, t_max=3.0)),
        ("2_Interior_Feasible", solve_adaptation_feasibility(b=2.5, m=4.5, k=0.6, tau=4.0, t_max=3.0)),
        ("3_Cap_Exceeded", solve_adaptation_feasibility(b=2.5, m=4.5, k=0.25, tau=3.0, t_max=3.0)),
        ("4_Irreducible_Floor_Exceeds_Tau", solve_adaptation_feasibility(b=4.2, m=2.0, k=0.8, tau=3.5, t_max=3.0)),
        ("5_Zero_Efficacy_k0", solve_adaptation_feasibility(b=2.0, m=3.0, k=0.0, tau=3.5, t_max=3.0)),
        ("6_Zero_Amenable_m0", solve_adaptation_feasibility(b=4.0, m=0.0, k=0.8, tau=3.5, t_max=3.0)),
    ]
    fb_df = pd.DataFrame([{"boundary_case": n, **d} for n, d in fb_cases])
    fb_df.to_csv(OUT_TABLES / "p5_feasibility_boundaries.csv", index=False)

    # 3. Multi-context modular overlay R0..R3 (baseline amenable snow + irreducible hazard stress)
    ov_base = evaluate_regional_overlay()
    ov_base["scenario"] = "Amenable_Snow_Baseline"
    ov_irred = evaluate_regional_overlay(b_snow=5.8, m_snow=1.2)
    ov_irred["scenario"] = "Irreducible_Ice_Hazard"
    ov_homog = evaluate_regional_overlay(p_snow_low=0.45, p_snow_high=0.45)
    ov_homog["scenario"] = "Homogeneous_Exposure_Null"
    ov_df = pd.concat([ov_base, ov_irred, ov_homog], ignore_index=True)
    ov_df.to_csv(OUT_TABLES / "p5_multicontext_allocation.csv", index=False)

    # 4. High-resolution 2D regime maps for Figure 5
    ga, gb = build_regime_heatmap_grids()
    ga.to_csv(OUT_TABLES / "p5_regime_map_m_vs_k.csv", index=False)
    gb.to_csv(OUT_TABLES / "p5_regime_map_b_vs_tau.csv", index=False)

    print("=== PROPOSITION 5: BIDIRECTIONAL WORKED COUNTEREXAMPLES ===")
    print(ce_df[["case_id", "R_actual_operational", "R_Q_standardized", "operational_safety_gap", "decision"]].to_string(index=False))
    print("\n=== PROPOSITION 5: ANALYTIC FEASIBILITY BOUNDARIES ===")
    print(fb_df[["boundary_case", "R_t0", "t_min", "feasible_training_only", "status"]].to_string(index=False))
    print("\n=== PROPOSITION 5: MULTI-CONTEXT MODULAR OVERLAY (R0..R3) ===")
    print(ov_df[["scenario", "overlay", "R_actual_low", "R_actual_high", "meets_common_safety_floor", "national_intervention_cost"]].to_string(index=False))
    print("\n=== REGIME MAP COUNTS (31x31 = 961 CELLS EACH) ===")
    print("Grid A (m vs k):", ga["best_feasible_overlay"].value_counts().to_dict())
    print("Grid B (b vs tau):", gb["best_feasible_overlay"].value_counts().to_dict())


if __name__ == "__main__":
    main()
