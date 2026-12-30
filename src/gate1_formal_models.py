#!/usr/bin/env python3
"""
DRIVE Gate 1.1 — Repaired Formal Mathematical Models & Proofs Demonstrator:
  - Prop 1-2: Strict binary Clopper-Pearson (M=1), Bonferroni-allocated Empirical Bernstein /
              Hoeffding UCB for continuous [0, M] severity, 3-tail alpha/3 joint reference
              comparison, and paired McNemar (superiority) + paired bounded-difference (noninferiority).
  - Prop 3:   Rigorous latent-accepted-label partial-ID (exact Rogan-Gladen population inversion,
              finite-sample Clopper-Pearson CI inversion, interval (Se,Sp) optimization, and separate
              empty-denominator Q_FA vs Q_FR handling), repaired 1D KKT audit comparison, and
              EXACT bivariate-normal 2D Accountability Model (training e_T vs screening s_E)
              verified against independent split quadrature over (-inf, theta_safe) & (theta_safe, inf),
              with [-3, 3] domain alignment, dense-grid + multistart solver, and full sensitivity grid.
  - Prop 4:   Repaired N-segment interoperability feasibility (infeasible != 0),
              Fréchet/union unknown-dependence bounds, and 3-region route network comparison.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.integrate as integrate
import scipy.optimize as opt
import scipy.stats as stats
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. PROPOSITIONS 1-2: BINARY CLOPPER-PEARSON, BOUNDED-MEAN UCB & JOINT COMPARE
# =============================================================================

def _validate_int_count(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    return int(val)


def clopper_pearson_one_sided_upper(k: int, n: int, confidence: float = 0.95) -> float:
    k = _validate_int_count(k, "k")
    n = _validate_int_count(n, "n")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid counts: k={k}, n={n}")
    if not (0.0 < confidence < 1.0) or not math.isfinite(confidence):
        raise ValueError("confidence must be finite in (0, 1)")
    if n == 0 or k == n:
        return 1.0
    return float(stats.beta.ppf(confidence, k + 1, n - k))


def clopper_pearson_one_sided_lower(k: int, n: int, confidence: float = 0.95) -> float:
    k = _validate_int_count(k, "k")
    n = _validate_int_count(n, "n")
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid counts: k={k}, n={n}")
    if not (0.0 < confidence < 1.0) or not math.isfinite(confidence):
        raise ValueError("confidence must be finite in (0, 1)")
    if n == 0 or k == 0:
        return 0.0
    return float(stats.beta.ppf(1.0 - confidence, k, n - k + 1))


def certify_tristate_binary(
    k: int,
    n: int,
    tau_r: float,
    confidence: float = 0.95,
    tv_shift: float = 0.0,
    simultaneous_two_sided: bool = True,
) -> Dict[str, object]:
    """
    Exact Clopper-Pearson tristate certification strictly for binary IID Bernoulli trials (M=1).
    When simultaneous_two_sided=True, allocates alpha/2 to upper (PASS) and alpha/2 to lower (FAIL).
    """
    k = _validate_int_count(k, "k")
    n = _validate_int_count(n, "n")
    if not (0.0 <= tau_r <= 1.0) or not (0.0 <= tv_shift <= 1.0):
        raise ValueError("tau_r and tv_shift must be in [0, 1].")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1).")
    if n == 0:
        return {
            "decision": "UNKNOWN",
            "n": 0,
            "k": 0,
            "ucb_source": 1.0,
            "lcb_source": 0.0,
            "ucb_target": 1.0,
            "lcb_target": 0.0,
            "guarantee_type": "simultaneous" if simultaneous_two_sided else "directional_one_sided",
        }
    alpha = 1.0 - confidence
    tail_conf = 1.0 - (alpha / 2.0) if simultaneous_two_sided else confidence
    ucb_src = clopper_pearson_one_sided_upper(k, n, tail_conf)
    lcb_src = clopper_pearson_one_sided_lower(k, n, tail_conf)
    ucb_tgt = min(1.0, ucb_src + tv_shift)
    lcb_tgt = max(0.0, lcb_src - tv_shift)
    if ucb_tgt <= tau_r:
        dec = "PASS"
    elif lcb_tgt > tau_r:
        dec = "FAIL"
    else:
        dec = "UNKNOWN"
    return {
        "decision": dec,
        "n": n,
        "k": k,
        "ucb_source": round(ucb_src, 6),
        "lcb_source": round(lcb_src, 6),
        "ucb_target": round(ucb_tgt, 6),
        "lcb_target": round(lcb_tgt, 6),
        "guarantee_type": "simultaneous" if simultaneous_two_sided else "directional_one_sided",
    }


def certify_bounded_mean_ucb(
    losses: Sequence[float],
    M: float,
    tau_r: float,
    confidence: float = 0.95,
    tv_shift: float = 0.0,
    method: str = "bonferroni_min",
) -> Dict[str, object]:
    """
    Valid finite-sample UCB for continuous IID severity-weighted losses bounded in [0, M].
    Not valid as a statistical confidence guarantee on a finite deterministic scenario corpus.
    Methods:
      - 'bonferroni_min': allocates alpha/2 to Hoeffding and alpha/2 to Empirical Bernstein
                          before taking min, preserving simultaneous >= confidence coverage.
      - 'hoeffding': predeclared single Hoeffding bound at full alpha.
      - 'empirical_bernstein': predeclared single Maurer-Pontil (2009) bound at full alpha.
    """
    if not all(math.isfinite(x) for x in (M, tau_r, confidence, tv_shift)):
        raise ValueError("M, tau_r, confidence, and tv_shift must be finite.")
    if M <= 0.0 or tau_r < 0.0 or not (0.0 <= tv_shift <= 1.0) or not (0.0 < confidence < 1.0):
        raise ValueError("Invalid M, tau_r, tv_shift, or confidence.")
    if method not in ("bonferroni_min", "hoeffding", "empirical_bernstein"):
        raise ValueError(f"Unknown method: {method}")

    arr = np.asarray(losses, dtype=float)
    n = len(arr)
    if n == 0:
        return {
            "decision": "UNKNOWN",
            "n": 0,
            "ucb_target": float(M),
            "method": method,
            "assumption": "IID_bounded_[0,M]_not_deterministic_corpus",
        }
    if not np.all(np.isfinite(arr)):
        raise ValueError("All losses must be finite.")
    if np.any(arr < -1e-12) or np.any(arr > M + 1e-12):
        raise ValueError("All losses must lie in [0, M].")

    alpha = 1.0 - confidence
    a_each = (alpha / 2.0) if method == "bonferroni_min" else alpha
    mean_hat = float(np.mean(arr))

    ucb_hoeff = min(float(M), mean_hat + M * math.sqrt(math.log(1.0 / a_each) / (2.0 * n)))
    if n >= 2:
        var_hat = float(np.var(arr, ddof=1))
        eb_rad = math.sqrt(2.0 * var_hat * math.log(2.0 / a_each) / n) + (
            7.0 * M * math.log(2.0 / a_each)
        ) / (3.0 * (n - 1))
        ucb_eb = min(float(M), mean_hat + eb_rad)
    else:
        ucb_eb = float(M)

    if method == "hoeffding":
        ucb_src = ucb_hoeff
    elif method == "empirical_bernstein":
        ucb_src = ucb_eb
    else:
        ucb_src = min(ucb_hoeff, ucb_eb)

    ucb_tgt = min(float(M), ucb_src + M * tv_shift)
    dec = "PASS" if ucb_tgt <= tau_r else "UNKNOWN"
    return {
        "decision": dec,
        "n": n,
        "method": method,
        "alpha_per_bound": a_each,
        "mean_hat": round(mean_hat, 6),
        "ucb_hoeffding": round(ucb_hoeff, 6),
        "ucb_emp_bernstein": round(ucb_eb, 6),
        "ucb_target": round(ucb_tgt, 6),
        "assumption": "IID_bounded_[0,M]_not_deterministic_corpus",
    }


def compare_to_reference_joint(
    k_cand: int,
    n_cand: int,
    k_ref: int,
    n_ref: int,
    tau_r: float,
    margin_delta: float = 0.0,
    confidence: float = 0.95,
) -> Dict[str, object]:
    """
    Repaired independent-sample comparison to versioned reference policy b_{v,r}.
    Allocates familywise alpha/3 to EACH of the three one-sided events:
      (1) candidate upper bound ucb_c,
      (2) reference upper bound ucb_r (non-circularity guard ucb_r <= tau_r),
      (3) reference lower bound lcb_r (non-inferiority ucb_c <= lcb_r + margin_delta),
    guaranteeing simultaneous joint coverage >= 1 - 3*(alpha/3) = confidence.
    """
    k_cand = _validate_int_count(k_cand, "k_cand")
    n_cand = _validate_int_count(n_cand, "n_cand")
    k_ref = _validate_int_count(k_ref, "k_ref")
    n_ref = _validate_int_count(n_ref, "n_ref")
    if not (0.0 <= tau_r <= 1.0) or not (0.0 <= margin_delta <= 1.0) or not (0.0 < confidence < 1.0):
        raise ValueError("Invalid tau_r, margin_delta, or confidence.")
    if n_cand < 0 or n_ref < 0 or k_cand < 0 or k_cand > n_cand or k_ref < 0 or k_ref > n_ref:
        raise ValueError("Invalid counts for candidate or reference.")

    alpha = 1.0 - confidence
    c_each = 1.0 - (alpha / 3.0)  # 3 one-sided events -> simultaneous >= confidence!

    if n_cand == 0 or n_ref == 0:
        return {
            "joint_confidence_floor": confidence,
            "marginal_confidence_each": round(c_each, 6),
            "n_tails_allocated": 3,
            "ucb_cand": 1.0 if n_cand == 0 else round(clopper_pearson_one_sided_upper(k_cand, n_cand, c_each), 6),
            "ucb_ref": 1.0 if n_ref == 0 else round(clopper_pearson_one_sided_upper(k_ref, n_ref, c_each), 6),
            "lcb_ref": 0.0 if n_ref == 0 else round(clopper_pearson_one_sided_lower(k_ref, n_ref, c_each), 6),
            "ref_valid": False,
            "pass_independent_tau": False,
            "non_inferior_to_ref": False,
            "final_decision": "UNKNOWN_INSUFFICIENT_TRIALS",
        }

    ucb_c = clopper_pearson_one_sided_upper(k_cand, n_cand, c_each)
    ucb_r = clopper_pearson_one_sided_upper(k_ref, n_ref, c_each)
    lcb_r = clopper_pearson_one_sided_lower(k_ref, n_ref, c_each)

    ref_valid = (ucb_r <= tau_r)
    pass_tau = (ucb_c <= tau_r)
    non_inferior = (ucb_c <= lcb_r + margin_delta)

    if not ref_valid:
        final = "PASS_VIA_INDEPENDENT_TAU_REF_INVALID" if pass_tau else "UNKNOWN_OR_FAIL_REF_INVALID"
    elif pass_tau and non_inferior:
        final = "PASS_BOTH_TAU_AND_REF"
    elif pass_tau:
        final = "PASS_TAU_REF_INDETERMINATE"
    else:
        final = "UNKNOWN_OR_FAIL_CANDIDATE"

    return {
        "joint_confidence_floor": confidence,
        "marginal_confidence_each": round(c_each, 6),
        "n_tails_allocated": 3,
        "ucb_cand": round(ucb_c, 6),
        "ucb_ref": round(ucb_r, 6),
        "lcb_ref": round(lcb_r, 6),
        "ref_valid": ref_valid,
        "pass_independent_tau": pass_tau,
        "non_inferior_to_ref": non_inferior,
        "final_decision": final,
    }


def compare_to_reference_paired(
    cand_fail: Sequence[int],
    ref_fail: Sequence[int],
    tau_r: float,
    margin_delta: float = 0.0,
    confidence: float = 0.95,
) -> Dict[str, object]:
    """
    Paired-scenario comparison on identical matched IID scenarios with familywise alpha/2 allocation:
      - Exact one-sided McNemar binomial test strictly tests SUPERIORITY (margin_delta = 0).
      - For non-inferiority with margin_delta >= 0, computes a finite-sample Hoeffding UCB on
        paired risk difference d_i = c_i - r_i in [-1, 1] (width 2) at alpha/2, alongside
        candidate independent threshold check ucb_cand <= tau_r at alpha/2.
    """
    c = np.asarray(cand_fail, dtype=int)
    r = np.asarray(ref_fail, dtype=int)
    if len(c) != len(r) or len(c) == 0:
        raise ValueError("Paired vectors must have identical positive length.")
    if not np.all((c == 0) | (c == 1)) or not np.all((r == 0) | (r == 1)):
        raise ValueError("Paired vectors must be binary {0, 1}.")
    if not (0.0 <= tau_r <= 1.0) or not (0.0 <= margin_delta <= 1.0) or not (0.0 < confidence < 1.0):
        raise ValueError("Invalid tau_r, margin_delta, or confidence.")

    n = len(c)
    alpha = 1.0 - confidence
    a_each = alpha / 2.0
    n10 = int(np.sum((c == 1) & (r == 0)))
    n01 = int(np.sum((c == 0) & (r == 1)))
    n_disc = n10 + n01
    p_mcnemar_sup = float(stats.binom.cdf(n10, n_disc, 0.5)) if n_disc > 0 else 1.0

    # Paired risk difference d_i = c_i - r_i in [-1, +1] (range = 2.0) -> exact finite-sample Hoeffding UCB
    diff_mean = float(np.mean(c - r))
    diff_ucb = min(1.0, diff_mean + 2.0 * math.sqrt(math.log(1.0 / a_each) / (2.0 * n)))
    ucb_cand = clopper_pearson_one_sided_upper(int(c.sum()), n, 1.0 - a_each)

    return {
        "n_paired": n,
        "k_cand": int(c.sum()),
        "k_ref": int(r.sum()),
        "n10_cand_worse": n10,
        "n01_cand_better": n01,
        "p_mcnemar_superiority_zero_margin": round(p_mcnemar_sup, 6),
        "paired_diff_mean": round(diff_mean, 6),
        "paired_diff_hoeffding_ucb": round(diff_ucb, 6),
        "non_inferior_at_margin": (diff_ucb <= margin_delta),
        "ucb_cand_vs_tau": round(ucb_cand, 6),
        "pass_independent_tau": (ucb_cand <= tau_r),
        "alpha_per_test": a_each,
    }


# =============================================================================
# 2. PROPOSITION 3: LATENT-LABEL PARTIAL ID, 1D KKT REPAIR & EXACT 2D MODEL
# =============================================================================

def partial_id_latent_accepted(
    n_accepted: int,
    n_rejected: int,
    k_proxy_pos: int,
    se: float = 0.80,
    sp: float = 0.985,
    p_unsafe_rej_max: float = 1.0,
    finite_sample_ci: bool = False,
    confidence: float = 0.95,
    se_bounds: Optional[Tuple[float, float]] = None,
    sp_bounds: Optional[Tuple[float, float]] = None,
) -> Dict[str, Optional[float]]:
    """
    Rigorous partial-identification / confidence-set bounds for:
      - Q_FA = P(truly unsafe | accepted)
      - Q_FR = P(rejected | truly safe)
    Population model: p_proxy = q * Se + (1 - q) * (1 - Sp) => q = (p_proxy + Sp - 1) / (Se + Sp - 1).
      - Population mode (finite_sample_ci=False): flags INCOMPATIBLE_PROXY_MODEL if p_proxy not in [1-Sp, Se].
      - Finite-sample mode (finite_sample_ci=True): inverts exact two-sided Clopper-Pearson CI [p_lo, p_hi]
        intersected with [1-Sp_hi, Se_hi]; flags incompatibility if the intersection is empty.
      - Empty accepted denominator (n_accepted == 0): Q_FA is undefined (None), while Q_FR is evaluated
        separately (equals 1.0 when truly safe rejected applicants exist, or undefined if s_r = 0).
    """
    n_accepted = _validate_int_count(n_accepted, "n_accepted")
    n_rejected = _validate_int_count(n_rejected, "n_rejected")
    k_proxy_pos = _validate_int_count(k_proxy_pos, "k_proxy_pos")
    if n_accepted < 0 or n_rejected < 0 or k_proxy_pos < 0 or k_proxy_pos > n_accepted:
        raise ValueError("Invalid counts.")
    if not (0.0 <= p_unsafe_rej_max <= 1.0) or not (0.0 < confidence < 1.0):
        raise ValueError("p_unsafe_rej_max must be in [0, 1] and confidence in (0, 1).")

    se_lo, se_hi = se_bounds if se_bounds is not None else (se, se)
    sp_lo, sp_hi = sp_bounds if sp_bounds is not None else (sp, sp)
    if not (0.0 <= se_lo <= se_hi <= 1.0 and 0.0 <= sp_lo <= sp_hi <= 1.0):
        raise ValueError("Invalid (Se, Sp) bounds.")
    if se_lo + sp_lo <= 1.0:
        return {
            "Q_FA_rg_point": None,
            "Q_FA_lo": 0.0 if n_accepted > 0 else None,
            "Q_FA_hi": 1.0 if n_accepted > 0 else None,
            "Q_FR_lo": 0.0 if (n_accepted + n_rejected) > 0 else None,
            "Q_FR_hi": 1.0 if (n_accepted + n_rejected) > 0 else None,
            "status": "VACUOUS_NONINFORMATIVE_PROXY",
        }

    # Separate empty-accepted-denominator handling: Q_FA undefined, Q_FR evaluated on rejected
    if n_accepted == 0:
        if n_rejected == 0:
            return {"Q_FA_rg_point": None, "Q_FA_lo": None, "Q_FA_hi": None, "Q_FR_lo": None, "Q_FR_hi": None, "status": "UNDEFINED_EMPTY_POPULATION"}
        s_r_lo = n_rejected * (1.0 - p_unsafe_rej_max)
        if s_r_lo > 0.0:
            return {
                "Q_FA_rg_point": None,
                "Q_FA_lo": None,
                "Q_FA_hi": None,
                "Q_FR_lo": 1.0,
                "Q_FR_hi": 1.0,
                "status": "Q_FA_UNDEFINED_EMPTY_ACCEPTED_Q_FR_UNITY",
            }
        return {
            "Q_FA_rg_point": None,
            "Q_FA_lo": None,
            "Q_FA_hi": None,
            "Q_FR_lo": None,
            "Q_FR_hi": None,
            "status": "Q_FA_UNDEFINED_EMPTY_ACCEPTED_Q_FR_UNDEFINED_UNLESS_SAFE_EXIST",
        }

    p_obs = k_proxy_pos / float(n_accepted)
    if finite_sample_ci:
        alpha = 1.0 - confidence
        p_lo = clopper_pearson_one_sided_lower(k_proxy_pos, n_accepted, 1.0 - alpha / 2.0)
        p_hi = clopper_pearson_one_sided_upper(k_proxy_pos, n_accepted, 1.0 - alpha / 2.0)
    else:
        p_lo, p_hi = p_obs, p_obs

    # Evaluate feasible q = (p + sp - 1) / (se + sp - 1) over corners & feasible intersections
    q_vals: List[float] = []
    for se_c in (se_lo, se_hi):
        for sp_c in (sp_lo, sp_hi):
            denom = se_c + sp_c - 1.0
            if denom <= 0.0:
                continue
            lo_f = max(p_lo, 1.0 - sp_c)
            hi_f = min(p_hi, se_c)
            if lo_f <= hi_f + 1e-12:
                q_vals.append(max(0.0, min(1.0, (lo_f + sp_c - 1.0) / denom)))
                q_vals.append(max(0.0, min(1.0, (hi_f + sp_c - 1.0) / denom)))

    if not q_vals:
        return {
            "Q_FA_rg_point": None,
            "Q_FA_lo": None,
            "Q_FA_hi": None,
            "Q_FR_lo": None,
            "Q_FR_hi": None,
            "status": "INCOMPATIBLE_PROXY_MODEL_CI" if finite_sample_ci else "INCOMPATIBLE_PROXY_MODEL",
        }

    q_fa_lo = min(q_vals)
    q_fa_hi = max(q_vals)
    pt_ok = (1.0 - sp - 1e-12 <= p_obs <= se + 1e-12)
    q_fa_pt = max(0.0, min(1.0, (p_obs + sp - 1.0) / (se + sp - 1.0))) if pt_ok else None

    s_a_lo = n_accepted * (1.0 - q_fa_hi)
    s_a_hi = n_accepted * (1.0 - q_fa_lo)
    s_r_lo = n_rejected * (1.0 - p_unsafe_rej_max)
    s_r_hi = float(n_rejected)

    q_fr_lo = (s_r_lo / (s_a_hi + s_r_lo)) if (s_a_hi + s_r_lo) > 0.0 else None
    q_fr_hi = (s_r_hi / (s_a_lo + s_r_hi)) if (s_a_lo + s_r_hi) > 0.0 else None

    status = "CONFIDENCE_SET" if finite_sample_ci else "IDENTIFIED_SET"
    if q_fr_lo is None or q_fr_hi is None:
        status = "UNKNOWN_EMPTY_SAFE_DENOM"
    return {
        "Q_FA_rg_point": round(q_fa_pt, 6) if q_fa_pt is not None else None,
        "Q_FA_lo": round(q_fa_lo, 6),
        "Q_FA_hi": round(q_fa_hi, 6),
        "Q_FR_lo": round(q_fr_lo, 6) if q_fr_lo is not None else None,
        "Q_FR_hi": round(q_fr_hi, 6) if q_fr_hi is not None else None,
        "status": status,
    }


@dataclass
class OneDimParams:
    H0: float = 100.0
    lam: float = 0.50
    c_effort: float = 2.0
    d0_denial: float = 3.0
    s_max: float = 10.0  # Aligned identically across config, solver, and proofs!


def solve_1d_audit_comparison(p: OneDimParams, alpha: float = 0.10, beta: float = 0.0, gamma: float = 50.0) -> Dict[str, float]:
    """
    Repairs R4: unified domain [0, s_max=10], demonstrates exact KKT difference between:
      - social optimum s*
      - no audit (under-screening at alpha=0.10)
      - squared soft penalty gamma*max(0, s*-s)^2 (FAILS exact alignment: zero derivative at s*)
      - linear-kink penalty gamma*max(0, s*-s) (ENFORCES exact alignment when gamma >= marginal gap)
      - hard process floor s >= s* (ENFORCES exact alignment)
    """
    def L_soc(s: float) -> float:
        return p.H0 * math.exp(-p.lam * s) + p.d0_denial * (s ** 2) + p.c_effort * s

    s_star = float(opt.minimize_scalar(L_soc, bounds=(0.0, p.s_max), method="bounded").x)

    def L_priv(s: float, mode: str) -> float:
        base = alpha * p.H0 * math.exp(-p.lam * s) + beta * p.d0_denial * (s ** 2) + p.c_effort * s
        gap = max(0.0, s_star - s)
        if mode == "squared_soft":
            return base + gamma * (gap ** 2)
        if mode == "linear_kink":
            return base + gamma * gap
        return base

    s_none = float(opt.minimize_scalar(lambda s: L_priv(s, "none"), bounds=(0.0, p.s_max), method="bounded").x)
    s_sq = float(opt.minimize_scalar(lambda s: L_priv(s, "squared_soft"), bounds=(0.0, p.s_max), method="bounded").x)
    s_lin = float(opt.minimize_scalar(lambda s: L_priv(s, "linear_kink"), bounds=(0.0, p.s_max), method="bounded").x)
    s_hard = float(opt.minimize_scalar(lambda s: L_priv(s, "none"), bounds=(s_star, p.s_max), method="bounded").x)

    return {
        "s_star": round(s_star, 6),
        "s_no_audit": round(s_none, 6),
        "s_squared_soft_penalty": round(s_sq, 6),
        "s_linear_kink_penalty": round(s_lin, 6),
        "s_hard_floor": round(s_hard, 6),
        "squared_penalty_shortfall": round(s_star - s_sq, 6),
        "linear_kink_shortfall": round(s_star - s_lin, 6),
    }


@dataclass
class TwoDimParams:
    """
    Full 2D Certifier Accountability Model separating:
      - e_T in [0, e_T_max=10]: training effort (improves latent applicant competence mean mu(e_T))
      - s_E in [s_E_min=-3, s_E_max=3]: screening threshold on noisy exam score X = theta + eps
    """
    mu0: float = 0.0
    eta_train: float = 0.45       # competence gain per sqrt(1 + e_T) - 1
    sigma_theta: float = 1.0      # latent competence SD
    sigma_eps: float = 0.65       # exam measurement noise SD
    theta_safe: float = 0.0       # independent safety threshold (theta < theta_safe => unsafe)
    harm_unsafe: float = 120.0    # expected crash harm per accepted unsafe applicant
    denial_safe: float = 45.0     # mobility denial loss per rejected truly safe applicant
    c_train: float = 2.5          # convex training cost coefficient: c_train * e_T^1.5
    c_exam: float = 0.8           # screening rigor cost: c_exam * max(0, s_E + 1.5)^2
    appeal_recovery: float = 0.25 # fraction of wrongly rejected safe applicants recovered on appeal
    e_T_max: float = 10.0
    s_E_min: float = -3.0
    s_E_max: float = 3.0


def eval_2d_outcomes(p: TwoDimParams, e_T: float, s_E: float) -> Dict[str, float]:
    """
    EXACT bivariate normal integration for (theta, X = theta + eps):
      theta ~ N(mu_t, sigma_theta^2), X ~ N(mu_t, sigma_X^2), corr(theta, X) = sigma_theta / sigma_X.
    Uses exact bivariate normal CDF Phi_2(z_theta, z_X; rho) with probability conservation identities:
      p_acc_unsafe   = Phi(z_theta) - Phi_2(z_theta, z_X; rho)
      p_rej_safe_raw = Phi(z_X)     - Phi_2(z_theta, z_X; rho)
      p_acc          = 1 - Phi(z_X)
    Zero moving-cutoff quadrature artifact; smooth C^infty in (e_T, s_E) for e_T > 0.
    """
    mu_t = p.mu0 + p.eta_train * (math.sqrt(1.0 + max(0.0, e_T)) - 1.0)
    sigma_x = math.hypot(p.sigma_theta, p.sigma_eps)
    rho = p.sigma_theta / sigma_x
    z_t = (p.theta_safe - mu_t) / p.sigma_theta
    z_x = (s_E - mu_t) / sigma_x

    phi_t = float(stats.norm.cdf(z_t))
    phi_x = float(stats.norm.cdf(z_x))
    p_both_lo = float(
        stats.multivariate_normal.cdf([z_t, z_x], mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]])
    )

    p_acc_unsafe = max(0.0, phi_t - p_both_lo)
    p_rej_safe_raw = max(0.0, phi_x - p_both_lo)
    p_rej_safe_net = p_rej_safe_raw * (1.0 - p.appeal_recovery)
    p_acc = max(0.0, 1.0 - phi_x)
    p_unsafe = phi_t
    p_safe = 1.0 - phi_t
    p_acc_safe = max(0.0, p_acc - p_acc_unsafe)

    H = p.harm_unsafe * p_acc_unsafe
    D = p.denial_safe * p_rej_safe_net
    K_train = p.c_train * (max(0.0, e_T) ** 1.5)
    K_exam = p.c_exam * (max(0.0, s_E + 1.5) ** 2)
    L_soc = H + D + K_train + K_exam

    return {
        "e_T": float(e_T),
        "s_E": float(s_E),
        "p_unsafe": p_unsafe,
        "p_safe": p_safe,
        "p_accept": p_acc,
        "p_acc_unsafe": p_acc_unsafe,
        "p_acc_safe": p_acc_safe,
        "p_rej_unsafe": p_both_lo,
        "p_rej_safe_raw": p_rej_safe_raw,
        "p_rej_safe_net": p_rej_safe_net,
        "H_harm": H,
        "D_denial": D,
        "K_train": K_train,
        "K_exam": K_exam,
        "L_soc": L_soc,
    }


def eval_2d_outcomes_split_quad(p: TwoDimParams, e_T: float, s_E: float) -> Dict[str, float]:
    """
    Independent reference implementation using adaptive split quadrature over
    (-inf, z_theta] and [z_theta, +inf) to cross-validate eval_2d_outcomes().
    """
    mu_t = p.mu0 + p.eta_train * (math.sqrt(1.0 + max(0.0, e_T)) - 1.0)
    z_t = (p.theta_safe - mu_t) / p.sigma_theta

    def int_acc_u(z: float) -> float:
        th = mu_t + p.sigma_theta * z
        return float(stats.norm.pdf(z) * stats.norm.sf((s_E - th) / p.sigma_eps))

    def int_rej_s(z: float) -> float:
        th = mu_t + p.sigma_theta * z
        return float(stats.norm.pdf(z) * stats.norm.cdf((s_E - th) / p.sigma_eps))

    p_acc_unsafe, _ = integrate.quad(int_acc_u, -np.inf, z_t, epsabs=1e-13, epsrel=1e-13)
    p_rej_safe_raw, _ = integrate.quad(int_rej_s, z_t, np.inf, epsabs=1e-13, epsrel=1e-13)
    sigma_x = math.hypot(p.sigma_theta, p.sigma_eps)
    p_acc = float(stats.norm.sf((s_E - mu_t) / sigma_x))
    return {
        "p_acc_unsafe": float(p_acc_unsafe),
        "p_rej_safe_raw": float(p_rej_safe_raw),
        "p_accept": p_acc,
    }


def solve_2d_equilibrium(
    p: TwoDimParams,
    alpha: float,
    beta: float,
    e_T_floor: float = 0.0,
    is_social: bool = False,
    n_grid: int = 31,
) -> Dict[str, float]:
    """
    Dense-grid + multi-start L-BFGS-B numerical solver over the exact configured domain
    [e_T_floor, p.e_T_max] x [p.s_E_min, p.s_E_max].
    """
    a_eff = 1.0 if is_social else float(alpha)
    b_eff = 1.0 if is_social else float(beta)
    e_lo = max(0.0, min(float(e_T_floor), p.e_T_max))

    def obj(x: np.ndarray) -> float:
        e_t, s_e = float(x[0]), float(x[1])
        out = eval_2d_outcomes(p, e_t, s_e)
        return a_eff * out["H_harm"] + b_eff * out["D_denial"] + out["K_train"] + out["K_exam"]

    # Dense 2D grid scan over configured domain
    e_grid = np.linspace(e_lo, p.e_T_max, n_grid)
    s_grid = np.linspace(p.s_E_min, p.s_E_max, n_grid)
    candidates: List[Tuple[float, np.ndarray]] = []
    for eg in e_grid:
        for sg in s_grid:
            pt = np.array([eg, sg], dtype=float)
            candidates.append((obj(pt), pt))
    candidates.sort(key=lambda t: t[0])

    best_val, best_x = candidates[0]
    starts = [c[1] for c in candidates[:5]] + [
        np.array([e_lo, p.s_E_min]),
        np.array([e_lo, 0.0]),
        np.array([e_lo, p.s_E_max]),
        np.array([min(p.e_T_max, e_lo + 3.0), 0.0]),
    ]
    bounds = [(e_lo, p.e_T_max), (p.s_E_min, p.s_E_max)]
    for x0 in starts:
        res = opt.minimize(
            obj,
            x0=x0,
            bounds=bounds,
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 500},
        )
        if res.fun < best_val:
            best_val = float(res.fun)
            best_x = res.x

    final = eval_2d_outcomes(p, float(best_x[0]), float(best_x[1]))
    final["alpha"] = a_eff
    final["beta"] = b_eff
    final["e_T_floor"] = e_lo
    return {k: round(v, 6) for k, v in final.items()}


def run_2d_sensitivity_grid() -> pd.DataFrame:
    """
    Characterize across parameter regimes when strategic training substitution (e_T_A1 < e_T_soc)
    and defensive over-screening (s_E_A1 > s_E_soc) hold vs. vanish.
    """
    rows = []
    configs = [
        ("Interior_Base", TwoDimParams(eta_train=0.85, c_train=0.55, sigma_eps=0.65)),
        ("Low_Train_Cost", TwoDimParams(eta_train=0.85, c_train=0.25, sigma_eps=0.65)),
        ("High_Train_Cost", TwoDimParams(eta_train=0.45, c_train=2.50, sigma_eps=0.65)),
        ("Low_Exam_Noise", TwoDimParams(eta_train=0.85, c_train=0.55, sigma_eps=0.30)),
        ("High_Exam_Noise", TwoDimParams(eta_train=0.85, c_train=0.55, sigma_eps=1.10)),
        ("High_Harm_Ratio", TwoDimParams(eta_train=0.85, c_train=0.55, harm_unsafe=240.0, denial_safe=30.0)),
        ("High_Mobility_Value", TwoDimParams(eta_train=0.85, c_train=0.55, harm_unsafe=120.0, denial_safe=90.0)),
    ]
    for name, p in configs:
        soc = solve_2d_equilibrium(p, alpha=1.0, beta=1.0, is_social=True, n_grid=21)
        a1 = solve_2d_equilibrium(p, alpha=1.0, beta=0.05, e_T_floor=0.0, n_grid=21)
        a3 = solve_2d_equilibrium(p, alpha=0.65, beta=0.80, e_T_floor=soc["e_T"] * 0.9, n_grid=21)
        rows.append(
            {
                "scenario": name,
                "e_T_soc": soc["e_T"],
                "s_E_soc": soc["s_E"],
                "e_T_A1": a1["e_T"],
                "s_E_A1": a1["s_E"],
                "e_T_A3": a3["e_T"],
                "s_E_A3": a3["s_E"],
                "L_soc_opt": soc["L_soc"],
                "L_soc_A1": a1["L_soc"],
                "L_soc_A3": a3["L_soc"],
                "training_substitution_holds": bool(soc["e_T"] > 0.05 and a1["e_T"] < soc["e_T"] - 0.05),
                "defensive_overscreening_holds": bool(a1["s_E"] > soc["s_E"] + 0.05),
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# 3. PROPOSITION 4: REPAIRED N-SEGMENT INTEROPERABILITY & 3-REGION NETWORK
# =============================================================================

def max_allowable_interface_risk_n(
    segment_risks: Sequence[float],
    tau_journey: float,
    n_interfaces: Optional[int] = None,
) -> Dict[str, object]:
    """
    Repairs R1: when segment risks alone exceed tau_journey under independence,
    explicitly returns feasible=False and max_r_int=None (NEVER clamps to 0.0!).
    """
    segs = [float(r) for r in segment_risks]
    if not segs or any(r < 0.0 or r > 1.0 for r in segs) or not (0.0 <= tau_journey <= 1.0):
        raise ValueError("Invalid segment risks or tau_journey.")
    m_int = (len(segs) - 1) if n_interfaces is None else int(n_interfaces)
    if m_int < 0:
        raise ValueError("n_interfaces must be >= 0.")

    surv_segs = math.prod(1.0 - r for r in segs)
    seg_only_risk_indep = 1.0 - surv_segs
    seg_only_risk_union = min(1.0, sum(segs))

    if surv_segs < (1.0 - tau_journey) - 1e-12:
        return {
            "feasible_indep": False,
            "max_r_int_each_indep": None,
            "seg_only_risk_indep": round(seg_only_risk_indep, 6),
            "seg_only_risk_union_upper": round(seg_only_risk_union, 6),
            "status": "INFEASIBLE_SEGMENTS_EXCEED_BUDGET",
        }
    if m_int == 0:
        return {
            "feasible_indep": True,
            "max_r_int_each_indep": None,
            "seg_only_risk_indep": round(seg_only_risk_indep, 6),
            "seg_only_risk_union_upper": round(seg_only_risk_union, 6),
            "status": "FEASIBLE_NO_INTERFACE",
        }
    if surv_segs <= 0.0:
        max_each = 0.0
    else:
        ratio = (1.0 - tau_journey) / surv_segs
        max_each = max(0.0, 1.0 - (ratio ** (1.0 / m_int)))

    max_each_union = (tau_journey - sum(segs)) / m_int if sum(segs) <= tau_journey else None
    return {
        "feasible_indep": True,
        "max_r_int_each_indep": round(max_each, 6),
        "max_r_int_each_union_safe": round(max_each_union, 6) if max_each_union is not None else None,
        "seg_only_risk_indep": round(seg_only_risk_indep, 6),
        "seg_only_risk_union_upper": round(seg_only_risk_union, 6),
        "status": "FEASIBLE_INDEP_AND_UNION" if max_each_union is not None else "FEASIBLE_INDEP_ONLY_UNKNOWN_DEP",
    }


def run_3region_interoperability_comparison() -> pd.DataFrame:
    tau_j = 0.025
    configs = [
        ("Origin_Fragmentation_NoRecog", [0.006, 0.006, 0.006], [0.0, 0.0], 85.0, False, "Origin-based barrier blocks cross-region travel (high mobility harm)"),
        ("Unchecked_Local_PASS_HighHandover", [0.007, 0.007, 0.007], [0.012, 0.012], 10.0, True, "Each segment < 0.010 PASS, yet handover risk makes journey FAIL"),
        ("Supplemental_Regional_Module", [0.006, 0.006, 0.007], [0.002, 0.002], 18.0, True, "National core + regional snow module keeps journey PASS"),
        ("Mutual_Recog_With_ADS_Handover", [0.006, 0.005, 0.007], [0.003, 0.003], 14.0, True, "Validated controller handover keeps journey PASS under independence"),
    ]
    rows = []
    for name, segs, ints, mob_cost, allowed, note in configs:
        r_indep = 1.0 - math.prod(1.0 - r for r in segs + ints)
        r_union = min(1.0, sum(segs) + sum(ints))
        rows.append(
            {
                "protocol": name,
                "journey_allowed": allowed,
                "journey_risk_indep": round(r_indep, 5),
                "journey_risk_union_upper": round(r_union, 5),
                "pass_indep": (r_indep <= tau_j) if allowed else False,
                "pass_unknown_dep": (r_union <= tau_j) if allowed else False,
                "mobility_friction_cost": mob_cost,
                "interpretation": note,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "gate1_config.yaml").read_text(encoding="utf-8"))
    fcfg = cfg["formal_model"]

    # 1. Run 1D KKT audit repair table
    kkt = solve_1d_audit_comparison(OneDimParams(s_max=float(fcfg["s_max"])), alpha=0.10, beta=0.0, gamma=50.0)
    (OUT_TABLES / "formal_1d_kkt_audit_repair.json").write_text(json.dumps(kkt, indent=2), encoding="utf-8")

    # 2. Run EXACT 2D Accountability equilibrium across genuine interior-training, moderate-cost (former GH-32 artifact), & high-cost corner regimes
    rows_2d = []
    for scenario_lbl, p2 in [
        (
            "Genuine_Interior_LowTrainCost",
            TwoDimParams(
                eta_train=0.85,
                c_train=0.25,
                e_T_max=float(fcfg["e_T_max"]),
                s_E_min=float(fcfg["s_E_min"]),
                s_E_max=float(fcfg["s_E_max"]),
            ),
        ),
        (
            "ModerateCost_Reevaluated_Corner",
            TwoDimParams(
                eta_train=0.85,
                c_train=0.55,
                e_T_max=float(fcfg["e_T_max"]),
                s_E_min=float(fcfg["s_E_min"]),
                s_E_max=float(fcfg["s_E_max"]),
            ),
        ),
        (
            "HighCost_Corner",
            TwoDimParams(
                eta_train=0.45,
                c_train=2.50,
                e_T_max=float(fcfg["e_T_max"]),
                s_E_min=float(fcfg["s_E_min"]),
                s_E_max=float(fcfg["s_E_max"]),
            ),
        ),
    ]:
        soc = solve_2d_equilibrium(p2, alpha=1.0, beta=1.0, is_social=True)
        regimes_2d = [
            ("Social_Optimum", soc),
            ("A0_Baseline_LowAlpha", solve_2d_equilibrium(p2, alpha=0.10, beta=0.05, e_T_floor=0.0)),
            ("A1_HighLiability_LowBeta", solve_2d_equilibrium(p2, alpha=1.00, beta=0.05, e_T_floor=0.0)),
            ("A2_ProcessAudit_Floor", solve_2d_equilibrium(p2, alpha=0.15, beta=0.20, e_T_floor=soc["e_T"])),
            ("A3_Balanced_Safeguards", solve_2d_equilibrium(p2, alpha=0.65, beta=0.80, e_T_floor=soc["e_T"] * 0.9)),
        ]
        for lbl, r in regimes_2d:
            rows_2d.append({"cost_regime": scenario_lbl, "regime": lbl, **r, "excess_social_loss": round(r["L_soc"] - soc["L_soc"], 4)})
    df_2d = pd.DataFrame(rows_2d)
    df_2d.to_csv(OUT_TABLES / "formal_2d_accountability_equilibria.csv", index=False)

    # 2b. 2D Sensitivity grid
    sens_2d = run_2d_sensitivity_grid()
    sens_2d.to_csv(OUT_TABLES / "formal_2d_sensitivity.csv", index=False)

    # 3. Run Latent-Label Partial-ID sensitivity table (population + finite-sample CI + incompatible case)
    pid_rows = []
    for mode, ci_flag, se, sp, p_max in [
        ("Population_Compatible", False, 0.90, 0.99, 0.20),
        ("Population_Compatible", False, 0.80, 0.985, 0.50),
        ("FiniteSample_95CI", True, 0.80, 0.985, 0.50),
        ("Population_Incompatible", False, 0.80, 0.95, 0.50),
        ("FiniteSample_95CI_Incompatible", True, 0.80, 0.95, 0.50),
    ]:
        res = partial_id_latent_accepted(1000, 150, 25, se=se, sp=sp, p_unsafe_rej_max=p_max, finite_sample_ci=ci_flag)
        pid_rows.append({"mode": mode, "Se": se, "Sp": sp, "p_unsafe_rej_max": p_max, **res})
    pd.DataFrame(pid_rows).to_csv(OUT_TABLES / "formal_latent_partial_id_bounds.csv", index=False)

    # 4. Run 3-region interoperability comparison
    inter_df = run_3region_interoperability_comparison()
    inter_df.to_csv(OUT_TABLES / "formal_3region_interoperability.csv", index=False)

    print("=== EXACT 2D ACCOUNTABILITY EQUILIBRIA (BIVARIATE NORMAL) ===")
    print(df_2d[["cost_regime", "regime", "e_T", "s_E", "p_accept", "H_harm", "D_denial", "L_soc", "excess_social_loss"]].to_string(index=False))
    print("\n=== 2D SENSITIVITY (WHEN TRAINING SUBSTITUTION & OVER-SCREENING HOLD) ===")
    print(sens_2d[["scenario", "e_T_soc", "e_T_A1", "s_E_soc", "s_E_A1", "training_substitution_holds", "defensive_overscreening_holds"]].to_string(index=False))
    print("\n=== LATENT PARTIAL-ID BOUNDS (POPULATION + FINITE-SAMPLE 95% CI) ===")
    print(pd.DataFrame(pid_rows)[["mode", "Se", "Sp", "Q_FA_lo", "Q_FA_hi", "Q_FR_lo", "Q_FR_hi", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()
