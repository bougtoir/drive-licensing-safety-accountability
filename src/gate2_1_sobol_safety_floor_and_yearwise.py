#!/usr/bin/env python3
"""
DRIVE Gate 2.1 — Safety-Floor Constrained Sobol-4096 Analysis & Baseline Yearwise Peak-Risk Check
==================================================================================================
1. Reuses the existing full-precision 81,920-row Sobol-4096 output
   (`outputs/tables/policy_sobol4096_full_draws.csv.gz`: 4,096 draws x 20 policy cells)
   WITHOUT rerunning the expensive grid.
2. Verifies exact Cartesian product (4,096 x 20 = 81,920, zero missing/duplicate pairs)
   and evaluates the predeclared physical crash-rate ceilings tau_phys in
   {1.80, 2.20, 2.50, 2.75, 3.00, 3.30, 3.60} crossed with mobility-loss ceilings
   {Unconstrained, MaxMob_5.0, MaxMob_2.0}.
3. Reports per-draw feasible counts, NO_FEASIBLE_REGIME shares, unique-feasible shares,
   optimal constrained cell shares (explicitly over BOTH all 4,096 draws AND feasible draws),
   exact ties (<= 1e-9 relative tolerance) and 1% near-ties, and nested 256/1024/4096
   convergence. These are design-space shares, NOT real-world probabilities.
4. Exports baseline yearwise (years 1..10) physical crash rates and state-mass conservation
   from the identical 4-state Markov transition dynamics in `gate1_structural_policy.py`
   to distinguish 10-year horizon averages from annual peak-year crash rates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gate1_structural_policy as sp

OUT_TABLES = ROOT / "outputs" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)

TAU_GRID = [1.80, 2.20, 2.50, 2.75, 3.00, 3.30, 3.60]
MOB_GRID: List[Tuple[str, float]] = [
    ("Unconstrained", float("inf")),
    ("MaxMob_5.0", 5.0),
    ("MaxMob_2.0", 2.0),
]
TIE_REL_TOL = 1e-9
NEAR_TIE_REL_TOL = 0.01


def analyze_sobol_constrained() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    full_path = OUT_TABLES / "policy_sobol4096_full_draws.csv.gz"
    if not full_path.exists():
        raise FileNotFoundError(f"Required full Sobol draw file missing: {full_path}")

    df = pd.read_csv(full_path)
    expected_cells = [f"{m}+{a}" for m in ["M0", "M1", "M2", "M3", "M4"] for a in ["A0", "A1", "A2", "A3"]]
    n_draws = int(df["draw_id"].nunique())
    n_cells = int(df["cell"].nunique())
    if len(df) != 81920 or n_draws != 4096 or n_cells != 20:
        raise ValueError(f"Unexpected Sobol grid shape: rows={len(df)}, draws={n_draws}, cells={n_cells}")
    if df.isna().any().any():
        raise ValueError("NaN values found in policy_sobol4096_full_draws.csv.gz")
    if df.duplicated(subset=["draw_id", "cell"]).any():
        raise ValueError("Duplicate (draw_id, cell) pairs found in Sobol full draws")
    if set(df["cell"].unique()) != set(expected_cells):
        raise ValueError("Cell set mismatch in Sobol full draws")

    # Reshape into exact (4096, 20) float64 matrices indexed by draw_id 0..4095 and expected_cells
    cell_to_idx = {c: j for j, c in enumerate(expected_cells)}
    df = df.sort_values(["draw_id", "cell"]).reset_index(drop=True)
    phys_mat = np.empty((n_draws, 20), dtype=np.float64)
    mob_mat = np.empty((n_draws, 20), dtype=np.float64)
    cost_mat = np.empty((n_draws, 20), dtype=np.float64)

    for c, j in cell_to_idx.items():
        sub = df[df["cell"] == c].sort_values("draw_id")
        if not np.array_equal(sub["draw_id"].to_numpy(), np.arange(n_draws)):
            raise ValueError(f"Incomplete draw_id sequence for cell {c}")
        phys_mat[:, j] = sub["annual_phys_crashes_1k"].to_numpy(dtype=np.float64)
        mob_mat[:, j] = sub["mobility_loss"].to_numpy(dtype=np.float64)
        cost_mat[:, j] = sub["total_cost"].to_numpy(dtype=np.float64)

    cfg = yaml.safe_load((ROOT / "config" / "gate1_config.yaml").read_text(encoding="utf-8"))
    provenance = {
        "source_file": "outputs/tables/policy_sobol4096_full_draws.csv.gz",
        "rows_verified": int(len(df)),
        "n_draws": n_draws,
        "n_cells": n_cells,
        "cartesian_product_verified": True,
        "seed": int(cfg["seed"]),
        "horizon_years": int(cfg["structural_policy"]["horizon_years"]),
        "tie_rel_tol": TIE_REL_TOL,
        "near_tie_rel_tol": NEAR_TIE_REL_TOL,
        "note": "Design-space shares over 14D scrambled Sobol box; NOT empirical real-world probabilities.",
    }

    def _eval_prefix(n_sub: int, tau_p: float, mob_lbl: str, mob_cap: float) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
        pm = phys_mat[:n_sub]
        mm = mob_mat[:n_sub]
        cm = cost_mat[:n_sub]

        feas_mask = (pm <= tau_p + 1e-12) & (mm <= mob_cap + 1e-12)
        n_feas_per_draw = np.sum(feas_mask, axis=1)
        has_feas = n_feas_per_draw > 0
        n_feas_draws = int(np.sum(has_feas))
        n_infeas_draws = int(n_sub - n_feas_draws)
        n_unique_draws = int(np.sum(n_feas_per_draw == 1))

        # Masked cost matrix: +inf for infeasible cells
        masked_cost = np.where(feas_mask, cm, np.inf)
        min_cost = np.min(masked_cost, axis=1)  # inf when no cell feasible

        # Exact winner (within TIE_REL_TOL) and 1% near-tie among feasible cells
        is_exact_win = np.zeros_like(feas_mask, dtype=bool)
        is_near_tie = np.zeros_like(feas_mask, dtype=bool)
        is_unique_cell = (n_feas_per_draw[:, None] == 1) & feas_mask

        if n_feas_draws > 0:
            mc_f = min_cost[has_feas, None]
            is_exact_win[has_feas] = feas_mask[has_feas] & (cm[has_feas] <= mc_f * (1.0 + TIE_REL_TOL))
            is_near_tie[has_feas] = feas_mask[has_feas] & (cm[has_feas] <= mc_f * (1.0 + NEAR_TIE_REL_TOL))

        n_exact_tie_draws = int(np.sum(np.sum(is_exact_win, axis=1) > 1))
        # Deterministic primary winner (argmin on masked_cost) for strict partition of feasible draws
        primary_win_idx = np.argmin(masked_cost, axis=1)

        cell_rows: List[Dict[str, object]] = []
        top_cell = "NO_FEASIBLE_REGIME"
        top_wins = -1
        for j, c in enumerate(expected_cells):
            wins_exact = int(np.sum(is_exact_win[:, j]))
            wins_primary = int(np.sum(has_feas & (primary_win_idx == j)))
            near_ties = int(np.sum(is_near_tie[:, j]))
            feas_cnt = int(np.sum(feas_mask[:, j]))
            uniq_cnt = int(np.sum(is_unique_cell[:, j]))
            if wins_primary > top_wins and n_feas_draws > 0:
                top_wins = wins_primary
                top_cell = c
            cell_rows.append(
                {
                    "n_draws": n_sub,
                    "tau_phys_crashes_per_1k": tau_p,
                    "mobility_constraint": mob_lbl,
                    "cell": c,
                    "feasible_draws": feas_cnt,
                    "feasible_share_all_pct": round(100.0 * feas_cnt / n_sub, 2),
                    "unique_feasible_draws": uniq_cnt,
                    "primary_wins": wins_primary,
                    "exact_tie_incl_wins": wins_exact,
                    "win_share_all_draws_pct": round(100.0 * wins_primary / n_sub, 2),
                    "win_share_feasible_draws_pct": round(100.0 * wins_primary / n_feas_draws, 2) if n_feas_draws > 0 else 0.0,
                    "near_tie_1pct_feasible_pct": round(100.0 * near_ties / n_feas_draws, 2) if n_feas_draws > 0 else 0.0,
                }
            )

        # Second-best cell among feasible draws
        sorted_cells = sorted(cell_rows, key=lambda r: (-r["primary_wins"], r["cell"]))
        top1 = sorted_cells[0] if n_feas_draws > 0 else None
        top2 = sorted_cells[1] if (n_feas_draws > 0 and len(sorted_cells) > 1 and sorted_cells[1]["primary_wins"] > 0) else None
        m4a3_row = [r for r in cell_rows if r["cell"] == "M4+A3"][0]

        summary_row = {
            "n_draws": n_sub,
            "tau_phys_crashes_per_1k": tau_p,
            "mobility_constraint": mob_lbl,
            "feasible_draws": n_feas_draws,
            "no_feasible_draws": n_infeas_draws,
            "no_feasible_share_pct": round(100.0 * n_infeas_draws / n_sub, 2),
            "unique_feasible_draws": n_unique_draws,
            "unique_feasible_share_all_pct": round(100.0 * n_unique_draws / n_sub, 2),
            "unique_feasible_share_among_feas_pct": round(100.0 * n_unique_draws / n_feas_draws, 2) if n_feas_draws > 0 else 0.0,
            "mean_feasible_cells_all": round(float(np.mean(n_feas_per_draw)), 3),
            "median_feasible_cells_all": float(np.median(n_feas_per_draw)),
            "exact_tie_draws": n_exact_tie_draws,
            "top_cell_among_feasible": top1["cell"] if top1 else "NO_FEASIBLE_REGIME",
            "top_cell_share_all_pct": top1["win_share_all_draws_pct"] if top1 else 0.0,
            "top_cell_share_feas_pct": top1["win_share_feasible_draws_pct"] if top1 else 0.0,
            "runner_up_cell": top2["cell"] if top2 else "NONE",
            "runner_up_share_feas_pct": top2["win_share_feasible_draws_pct"] if top2 else 0.0,
            "M4_A3_win_share_all_pct": m4a3_row["win_share_all_draws_pct"],
            "M4_A3_win_share_feas_pct": m4a3_row["win_share_feasible_draws_pct"],
            "M4_A3_unique_feasible_draws": m4a3_row["unique_feasible_draws"],
        }
        return summary_row, cell_rows

    summary_rows: List[Dict[str, object]] = []
    all_cell_rows: List[Dict[str, object]] = []
    for tau_p in TAU_GRID:
        for mob_lbl, mob_cap in MOB_GRID:
            s_row, c_rows = _eval_prefix(4096, tau_p, mob_lbl, mob_cap)
            summary_rows.append(s_row)
            all_cell_rows.extend(c_rows)

    # Nested convergence 256 / 1024 / 4096 at predeclared key thresholds
    conv_targets = [
        (1.80, "Unconstrained", float("inf")),
        (2.20, "Unconstrained", float("inf")),
        (2.50, "MaxMob_2.0", 2.0),
        (2.75, "Unconstrained", float("inf")),
        (2.75, "MaxMob_2.0", 2.0),
        (3.00, "MaxMob_2.0", 2.0),
        (3.30, "Unconstrained", float("inf")),
    ]
    conv_rows: List[Dict[str, object]] = []
    for tau_p, mob_lbl, mob_cap in conv_targets:
        s256, _ = _eval_prefix(256, tau_p, mob_lbl, mob_cap)
        s1024, _ = _eval_prefix(1024, tau_p, mob_lbl, mob_cap)
        s4096, _ = _eval_prefix(4096, tau_p, mob_lbl, mob_cap)
        conv_rows.append(
            {
                "tau_phys_crashes_per_1k": tau_p,
                "mobility_constraint": mob_lbl,
                "no_feas_pct_256": s256["no_feasible_share_pct"],
                "no_feas_pct_1024": s1024["no_feasible_share_pct"],
                "no_feas_pct_4096": s4096["no_feasible_share_pct"],
                "top_cell_256": s256["top_cell_among_feasible"],
                "top_cell_1024": s1024["top_cell_among_feasible"],
                "top_cell_4096": s4096["top_cell_among_feasible"],
                "top_share_feas_256": s256["top_cell_share_feas_pct"],
                "top_share_feas_1024": s1024["top_cell_share_feas_pct"],
                "top_share_feas_4096": s4096["top_cell_share_feas_pct"],
                "M4_A3_feas_pct_256": s256["M4_A3_win_share_feas_pct"],
                "M4_A3_feas_pct_1024": s1024["M4_A3_win_share_feas_pct"],
                "M4_A3_feas_pct_4096": s4096["M4_A3_win_share_feas_pct"],
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(all_cell_rows), pd.DataFrame(conv_rows), provenance


def export_baseline_yearwise_peak_risk(horizon_years: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Export exact year-by-year (years 1..10) physical crash rates and state-mass conservation
    for all 20 baseline cells using the IDENTICAL transition equations as `evaluate_policy_cell()`.
    Verifies exact mass conservation (sum = 1.0) and exact agreement with 10-year mean in
    `policy_5x4_baseline.csv`.
    """
    w = sp.StructuralWorld()
    lever_base = sp.LEVER_2D_BASE
    M_LIST = ["M0", "M1", "M2", "M3", "M4"]
    A_LIST = ["A0", "A1", "A2", "A3"]
    base_ref = pd.read_csv(OUT_TABLES / "policy_5x4_baseline.csv").set_index("cell")

    year_rows: List[Dict[str, object]] = []
    peak_rows: List[Dict[str, object]] = []

    for m_regime in M_LIST:
        for a_lever in A_LIST:
            cell = f"{m_regime}+{a_lever}"
            a0 = lever_base["A0"]
            al = lever_base[a_lever]
            max_et = max(max(v["e_T"] for v in lever_base.values()), 1e-9)

            if a_lever == "A0":
                se, sp_v, e_t_eff, appeal_ret = a0["se"], a0["sp"], a0["e_T"], 0.15
            elif a_lever == "A1":
                se = al["se"]
                sp_v = a0["sp"] + w.a1_sp_penalty_mult * (al["sp"] - a0["sp"])
                e_t_eff, appeal_ret = al["e_T"], 0.15
            elif a_lever == "A2":
                se, sp_v, e_t_eff, appeal_ret = al["se"], al["sp"], al["e_T"], 0.35
            elif a_lever == "A3":
                se = a0["se"] + w.a3_efficacy_mult * (al["se"] - a0["se"])
                sp_v = a0["sp"] + w.a3_efficacy_mult * (al["sp"] - a0["sp"])
                e_t_eff = a0["e_T"] + w.a3_efficacy_mult * (al["e_T"] - a0["e_T"])
                appeal_ret = 0.15 + 0.40 * w.a3_efficacy_mult
            else:
                raise ValueError(a_lever)

            train_boost = 0.20 * (e_t_eff / max_et)
            se = float(np.clip(se, 0.15, 0.98))
            sp_v = float(np.clip(sp_v, 0.25, 0.99))
            retrain_p = float(np.clip(w.retrain_recovery_prob + train_boost, 0.0, 0.85))

            if m_regime == "M0":
                reach_unsafe, reach_safe, scope_relief, scoped_res_mult, handover_mult = 0.12, 0.085, 0.0, 0.0, 1.0
            elif m_regime == "M1":
                reach_unsafe, reach_safe, scope_relief, scoped_res_mult, handover_mult = 0.33, 0.33, 0.05, 0.02, 1.0
            elif m_regime == "M2":
                reach_unsafe, reach_safe, scope_relief, scoped_res_mult, handover_mult = w.trigger_detect_prob, 0.06, 0.08, 0.02, 1.0
            elif m_regime == "M3":
                se = float(np.clip(se * (0.40 + 0.60 * w.ref_quality), 0.15, 0.98))
                sp_v = float(np.clip(sp_v * (0.60 + 0.40 * w.ref_quality), 0.25, 0.99))
                reach_unsafe, reach_safe, scope_relief, scoped_res_mult, handover_mult = 0.36, 0.26, 0.12, 0.03, 0.85
            elif m_regime == "M4":
                eff_q = w.ref_quality if w.ref_quality >= 0.65 else (0.50 + 0.25 * w.ref_quality)
                se = float(np.clip(se * (0.50 + 0.50 * eff_q), 0.15, 0.98))
                sp_v = float(np.clip(sp_v * (0.70 + 0.30 * eff_q), 0.25, 0.99))
                reach_unsafe, reach_safe = 0.40, 0.24
                scope_relief = w.m4_scope_mob_relief
                scoped_res_mult = 0.15 * scope_relief
                handover_mult = max(0.15, 1.0 - w.m4_handover_reduction)
            else:
                raise ValueError(m_regime)

            s_act = 1.0 - w.base_unsafe_share
            u_act = w.base_unsafe_share
            s_res = 0.0
            u_res = 0.0
            handover_yr = w.cross_region_trip_share * handover_mult * w.interface_handover_risk

            yr_totals = []
            max_mass_err = 0.0
            for yr in range(1, horizon_years + 1):
                c_safe = s_act * (w.base_safe_crash_rate + handover_yr * 0.20)
                c_unsafe = u_act * (w.base_safe_crash_rate * w.unsafe_crash_mult + handover_yr)
                c_scoped = (s_res * w.base_safe_crash_rate + u_res * w.base_safe_crash_rate * 1.5) * scoped_res_mult
                yr_active = c_safe + c_unsafe + c_scoped
                yr_disp = (s_res + u_res) * (1.0 - scope_relief) * w.base_safe_crash_rate * w.mob_displacement_risk
                yr_tot_1k = 1000.0 * (yr_active + yr_disp)
                yr_totals.append(yr_tot_1k)

                mass_pre = s_act + u_act + s_res + u_res
                max_mass_err = max(max_mass_err, abs(mass_pre - 1.0))

                year_rows.append(
                    {
                        "cell": cell,
                        "year": yr,
                        "s_act": s_act,
                        "u_act": u_act,
                        "s_res": s_res,
                        "u_res": u_res,
                        "mass_sum": mass_pre,
                        "yr_active_crashes_per_1k": 1000.0 * yr_active,
                        "yr_disp_crashes_per_1k": 1000.0 * yr_disp,
                        "yr_total_crashes_per_1k": yr_tot_1k,
                    }
                )

                # Identical transition step
                retested_res = u_res * w.u_res_annual_retest_rate
                false_rej = s_act * reach_safe * (1.0 - sp_v)
                true_det = u_act * reach_unsafe * se
                remed_immediate = true_det * retrain_p
                newly_res_u = true_det - remed_immediate
                remed_from_res = retested_res * retrain_p
                recov_s = s_res * appeal_ret

                s_act_next = s_act - false_rej + recov_s + remed_immediate + remed_from_res
                u_act_next = u_act - true_det
                s_res_next = s_res + false_rej - recov_s
                u_res_next = u_res + newly_res_u - remed_from_res

                decay = s_act_next * w.annual_decay_rate
                s_act = max(0.0, s_act_next - decay)
                u_act = max(0.0, u_act_next + decay)
                s_res = max(0.0, s_res_next)
                u_res = max(0.0, u_res_next)
                max_mass_err = max(max_mass_err, abs((s_act + u_act + s_res + u_res) - 1.0))

            mean_10yr = float(np.mean(yr_totals))
            ref_val = float(base_ref.loc[cell, "annual_total_physical_crashes_per_1k"])
            if abs(mean_10yr - ref_val) > 1e-12:
                raise AssertionError(f"Yearwise mean mismatch for {cell}: {mean_10yr} vs {ref_val}")
            peak_yr = int(np.argmax(yr_totals) + 1)
            peak_val = float(np.max(yr_totals))
            peak_rows.append(
                {
                    "cell": cell,
                    "mean_10yr_crashes_per_1k": round(mean_10yr, 4),
                    "year1_crashes_per_1k": round(yr_totals[0], 4),
                    "year10_crashes_per_1k": round(yr_totals[-1], 4),
                    "peak_year": peak_yr,
                    "peak_annual_crashes_per_1k": round(peak_val, 4),
                    "peak_minus_mean": round(peak_val - mean_10yr, 4),
                    "passes_275_mean": mean_10yr <= 2.75 + 1e-12,
                    "passes_275_every_year": peak_val <= 2.75 + 1e-12,
                    "max_mass_conservation_err": max_mass_err,
                }
            )

    return pd.DataFrame(year_rows), pd.DataFrame(peak_rows).sort_values("peak_annual_crashes_per_1k").reset_index(drop=True)


def main() -> None:
    summ_df, cell_df, conv_df, prov = analyze_sobol_constrained()
    summ_df.to_csv(OUT_TABLES / "policy_sobol4096_safety_constrained_summary.csv", index=False)
    cell_df.to_csv(OUT_TABLES / "policy_sobol4096_safety_constrained_cell_shares.csv", index=False)
    conv_df.to_csv(OUT_TABLES / "policy_sobol4096_safety_constrained_convergence.csv", index=False)
    (OUT_TABLES / "policy_sobol4096_safety_constrained_provenance.json").write_text(
        json.dumps(prov, indent=2), encoding="utf-8"
    )

    yr_df, peak_df = export_baseline_yearwise_peak_risk()
    yr_df.to_csv(OUT_TABLES / "policy_5x4_baseline_yearwise.csv", index=False)
    peak_df.to_csv(OUT_TABLES / "policy_5x4_baseline_peak_risk_summary.csv", index=False)

    print("=== SOBOL-4096 SAFETY-FLOOR CONSTRAINED SUMMARY (DESIGN-SPACE SHARES) ===")
    print(summ_df[[
        "tau_phys_crashes_per_1k", "mobility_constraint", "no_feasible_share_pct",
        "unique_feasible_share_all_pct", "top_cell_among_feasible", "top_cell_share_feas_pct",
        "runner_up_cell", "runner_up_share_feas_pct", "M4_A3_win_share_feas_pct"
    ]].to_string(index=False))
    print("\n=== NESTED SOBOL CONVERGENCE (256 / 1024 / 4096) AT KEY THRESHOLDS ===")
    print(conv_df.to_string(index=False))
    print("\n=== BASELINE YEARWISE PEAK-RISK CHECK (TOP 8 LOWEST PEAK) ===")
    print(peak_df.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
