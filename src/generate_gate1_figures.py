#!/usr/bin/env python3
"""
DRIVE Gate 1.1 — Publication-Grade Vector Figures (PDF, SVG, and 300-DPI PNG preview).
All numbers are read directly from generated CSV files under outputs/tables/ (zero hardcoding).
Figure numbering follows strict first-appearance order in the author outline (Fig 1 -> Fig 2 -> Fig 3 -> Fig 4).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGS = ROOT / "outputs" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_all_formats(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1_npa_2019_2025() -> None:
    panel = pd.read_csv(TABLES / "npa_2019_2025_age_panel.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), sharex=True)

    focus = [
        (1, "0-24* (code 01 vs 16-24 lic.)", "#d62728", "o-"),
        (25, "25-34 (matched)", "#ff7f0e", "s--"),
        (45, "45-54 (matched)", "#2ca02c", "^:"),
        (65, "65-74 (matched)", "#9467bd", "d-."),
        (75, "75+ (matched)", "#1f77b4", "o-"),
    ]
    for code, lbl, col, fmt in focus:
        sub = panel[panel["age_code"] == code].sort_values("year")
        ax1.errorbar(
            sub["year"], sub["rate_per_100k_end_stock"],
            yerr=[sub["rate_per_100k_end_stock"] - sub["rate_ci95_lo"], sub["rate_ci95_hi"] - sub["rate_per_100k_end_stock"]],
            fmt=fmt, color=col, label=lbl, capsize=2.5, linewidth=1.6, markersize=4.5
        )
        ax2.errorbar(
            sub["year"], sub["fatal_rate_per_100k_end_stock"],
            yerr=[sub["fatal_rate_per_100k_end_stock"] - sub["fatal_ci95_lo"], sub["fatal_ci95_hi"] - sub["fatal_rate_per_100k_end_stock"]],
            fmt=fmt, color=col, label=lbl, capsize=2.5, linewidth=1.6, markersize=4.5
        )

    ax1.set_title("(a) EMPIRICAL: MV Party A Injury/Fatal Crash Rate")
    ax1.set_ylabel("Crashes / 100k license holders (95% Poisson CI)")
    ax1.set_xlabel("Year (NPA Open Data 2019-2025; *illustrative mismatch)")
    ax1.grid(alpha=0.25, linestyle="--")

    ax2.set_title("(b) EMPIRICAL: MV Party A Fatal Crash Rate")
    ax2.set_ylabel("Fatal crashes / 100k holders (95% CI)")
    ax2.set_xlabel("Year (Holder-stock basis; distance unadjusted)")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(frameon=False, loc="upper right")

    fig.suptitle("Figure 1. National NPA Traffic Accident & License Panel (2019-2025)", fontsize=11.2, fontweight="bold")
    fig.tight_layout()
    save_all_formats(fig, "fig1_npa_2019_2025_age_trends")


def fig2_47pref_surveillance() -> None:
    census = pd.read_csv(TABLES / "pref47_disclosure_census.csv")
    disp = pd.read_csv(TABLES / "pref_surveillance_dispersion_summary.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    counts = census["status"].value_counts()
    colors = ["#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c", "#d62728", "#7f7f7f"]
    ax1.barh(counts.index[::-1], counts.values[::-1], color=colors[:len(counts)][::-1], alpha=0.88)
    for idx, val in enumerate(counts.values[::-1]):
        ax1.text(val + 0.35, idx, f"{val} ({100*val/47:.1f}%)", va="center", fontsize=8.3)
    ax1.set_xlim(0, counts.max() + 7)
    ax1.set_xlabel("Number of Prefectures (Total N = 47)")
    ax1.set_title("(a) EMPIRICAL: 47-Prefecture Verified Disclosure Audit")
    ax1.grid(axis="x", alpha=0.25, linestyle="--")

    labels = [f"{r.pref_en} ({r.cohort}, n={int(r.n_schools)})" for _, r in disp.iterrows()]
    y = np.arange(len(disp))
    lo_err = np.maximum(0.0, disp["tau_hat_pct"] - disp["tau_ci95_lo_pct"])
    hi_err = np.maximum(0.0, disp["tau_ci95_hi_pct"] - disp["tau_hat_pct"])
    ax2.errorbar(
        disp["tau_hat_pct"], y, xerr=[lo_err, hi_err],
        fmt="o", color="#1f77b4", ecolor="#333333", capsize=3.5, markersize=6
    )
    ax2.axvline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.set_xlabel("Between-School SD tau (%) [Exact tau-Profile 95% CI]")
    ax2.set_title("(b) EMPIRICAL: Multi-Prefecture Dispersion Contrast")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    fig.suptitle("Figure 2. Certifier Outcome Surveillance: Verified Coverage & Exact Dispersion", fontsize=11.2, fontweight="bold")
    fig.tight_layout()
    save_all_formats(fig, "fig2_47pref_census_and_dispersion")


def fig3_benchmark_and_2d_model() -> None:
    bm = pd.read_csv(TABLES / "r157_commonroad_policy_summary.csv")
    eq2 = pd.read_csv(TABLES / "formal_2d_accountability_equilibria.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    pols = ["CAND_SAFE", "REF_CONS", "STYLIZED_VAR", "REF_DEGRADED"]
    x = np.arange(len(pols))
    w = 0.27
    prim = [float(bm[(bm["split"] == "primary_corpus") & (bm["policy_id"] == p)]["corpus_collision_rate"].iloc[0]) * 100 for p in pols]
    mwet = [float(bm[(bm["split"] == "matched_wet_isolated") & (bm["policy_id"] == p)]["corpus_collision_rate"].iloc[0]) * 100 for p in pols]
    held = [float(bm[(bm["split"] == "held_out") & (bm["policy_id"] == p)]["corpus_collision_rate"].iloc[0]) * 100 for p in pols]
    ax1.bar(x - w, prim, width=w, label="Primary R157+Ext (n=60)", color="#1f77b4")
    ax1.bar(x, mwet, width=w, label="Matched Wet Cut-In (n=24)", color="#ff7f0e")
    ax1.bar(x + w, held, width=w, label="Held-Out Compound (n=12)", color="#d62728", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["CAND\nSAFE", "REF\nCONS", "STYLIZED\nVAR*", "REF\nDEGRADED"], fontsize=8.3)
    ax1.set_ylabel("Exact Corpus Collision Rate (%)")
    ax1.set_title("(a) BENCHMARK: R157 Primary, Matched Wet & Held-Out")
    ax1.legend(frameon=False, loc="upper left", fontsize=7.8)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")

    sub2 = eq2[eq2["cost_regime"] == "Genuine_Interior_LowTrainCost"].copy()
    r_labels = [r.replace("_", "\n") for r in sub2["regime"]]
    ax2.barh(r_labels[::-1], sub2["excess_social_loss"].values[::-1], color=["#2ca02c", "#9467bd", "#d62728", "#ff7f0e", "#1f77b4"])
    for idx, (val, et) in enumerate(zip(sub2["excess_social_loss"].values[::-1], sub2["e_T"].values[::-1])):
        ax2.text(val + 0.14, idx, f"+{val:.2f} (e_T={et:.1f})", va="center", fontsize=8.0)
    ax2.set_xlim(0, sub2["excess_social_loss"].max() + 3.0)
    ax2.set_xlabel("Excess Real Social Loss above Social Optimum (Exact BVN)")
    ax2.set_title("(b) MODEL (EXACT 2D): Low-Train-Cost Interior Regime")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    fig.suptitle("Figure 3. Common Benchmark Corpus & Exact 2D Accountability Equilibria", fontsize=11.2, fontweight="bold")
    fig.tight_layout()
    save_all_formats(fig, "fig3_r157_benchmark_and_2d_accountability")


def fig4_policy_pareto_and_sweep() -> None:
    base = pd.read_csv(TABLES / "policy_5x4_baseline.csv")
    wins = pd.read_csv(TABLES / "policy_sobol4096_win_shares.csv")
    wins_nz = wins[wins["wins"] > 0]
    n_draws = int(wins["n_draws"].iloc[0])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    p_mask = base["pareto_3obj"].astype(bool)
    ax1.scatter(base.loc[~p_mask, "annual_total_physical_crashes_per_1k"], base.loc[~p_mask, "mobility_loss"], color="#bbbbbb", s=45, label="Dominated (5x4 grid)")
    ax1.scatter(base.loc[p_mask, "annual_total_physical_crashes_per_1k"], base.loc[p_mask, "mobility_loss"], color="#1f77b4", s=65, zorder=5, label="3-Objective Pareto Front")
    ax1.axvline(2.75, color="#d62728", linestyle="--", linewidth=1.2, label="Illustrative tau_phys = 2.75 / 1k-yr")
    offsets = {
        "M4+A1": (5, 4),
        "M0+A1": (5, 4),
        "M4+A3": (-32, 7),
        "M2+A0": (4, 8),
        "M0+A0": (4, 7),
        "M2+A2": (-28, 7),
        "M0+A2": (-8, 8),
    }
    for _, r in base.iterrows():
        if r["cell"] in offsets:
            ax1.annotate(r["cell"], (r["annual_total_physical_crashes_per_1k"], r["mobility_loss"]), xytext=offsets[r["cell"]], textcoords="offset points", fontsize=8.0)
    ax1.set_xlabel("Annual Physical Crashes / 1,000 Driver-Years (Before Monetization)")
    ax1.set_ylabel("10-Year Real Mobility Denial Loss")
    ax1.set_title("(a) MODEL: Physical Safety Floor vs. Mobility Frontier")
    ax1.legend(frameon=False, loc="upper right", fontsize=7.8)
    ax1.grid(alpha=0.25, linestyle="--")

    ax2.barh(wins_nz["cell"][::-1], wins_nz["win_share_pct"][::-1], color="#1f77b4", alpha=0.88)
    for idx, (pct, cnt) in enumerate(zip(wins_nz["win_share_pct"].values[::-1], wins_nz["wins"].values[::-1])):
        ax2.text(pct + 0.8, idx, f"{pct:.1f}% ({cnt}/{n_draws})", va="center", fontsize=8.3)
    ax2.set_xlim(0, wins_nz["win_share_pct"].max() + 18)
    ax2.set_xlabel(f"Share of {n_draws} Nested Sobol 14D Design Draws Won (%)")
    ax2.set_title(f"(b) MODEL: Nested Sobol-{n_draws} Unconstrained Cost Shares")
    ax2.grid(axis="x", alpha=0.25, linestyle="--")

    fig.suptitle("Figure 4. Physical Safety-Floor Frontier & Nested Sobol-4096 Policy Robustness", fontsize=11.2, fontweight="bold")
    fig.tight_layout()
    save_all_formats(fig, "fig4_policy_5x4_pareto_and_sweep")


def fig5_regional_adaptation_regime_map() -> None:
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    ga = pd.read_csv(TABLES / "p5_regime_map_m_vs_k.csv")
    gb = pd.read_csv(TABLES / "p5_regime_map_b_vs_tau.csv")

    code_map = {"R0": 0, "R1": 1, "R2": 2, "R3": 3, "NO_FEASIBLE": 4}
    palette = ["#2ca02c", "#9467bd", "#1f77b4", "#ff7f0e", "#d62728"]
    labels = [
        "R0: No extra training",
        "R1: Uniform national training",
        "R2: Context-specific module",
        "R3: Infra/ODD + targeted train",
        "NO_FEASIBLE (exceeds tau)",
    ]
    cmap = ListedColormap(palette)

    piv_a = ga.pivot(index="k_snow", columns="m_snow", values="best_feasible_overlay").replace(code_map).astype(int)
    piv_b = gb.pivot(index="tau", columns="b_snow", values="best_feasible_overlay").replace(code_map).astype(int)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    ax1.imshow(
        piv_a.values, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=4,
        extent=[piv_a.columns.min(), piv_a.columns.max(), piv_a.index.min(), piv_a.index.max()],
    )
    ax1.set_xlabel("Controllable Adverse-Context Hazard m (crashes / 1k-yr)")
    ax1.set_ylabel("Training Efficacy k")
    ax1.set_title("(a) MODEL (P5): Amenable Hazard m vs. Training Efficacy k")

    ax2.imshow(
        piv_b.values, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=4,
        extent=[piv_b.columns.min(), piv_b.columns.max(), piv_b.index.min(), piv_b.index.max()],
    )
    ax2.set_xlabel("Irreducible Adverse-Context Floor b (crashes / 1k-yr)")
    ax2.set_ylabel("Independent Safety Ceiling tau (crashes / 1k-yr)")
    ax2.set_title("(b) MODEL (P5): Irreducible Floor b vs. Safety Ceiling tau")

    handles = [Patch(facecolor=palette[i], label=labels[i]) for i in range(5)]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Figure 5. Proposition 5 Regional Risk Adaptation Regime Maps (Synthetic Design Space)", fontsize=11.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    save_all_formats(fig, "fig5_regional_risk_adaptation_regime_map")


def main() -> None:
    fig1_npa_2019_2025()
    fig2_47pref_surveillance()
    fig3_benchmark_and_2d_model()
    fig4_policy_pareto_and_sweep()
    fig5_regional_adaptation_regime_map()
    print("Generated 5 publication-grade Gate 1.2 figures (PDF, SVG, PNG) in outputs/figures/.")


if __name__ == "__main__":
    main()
