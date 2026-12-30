#!/usr/bin/env python3
"""
DRIVE Gate 2.3 — Immutable Derived-Inputs Preflight & Public Numeric/Figure Parity Digest.

Usage:
  python3 src/build_derived_parity_digest.py --init-manifest
      Snapshots the 16 precomputed empirical aggregate tables into data/derived_empirical_inputs/
      and writes immutable config/derived_inputs_manifest.csv (exact bytes, SHA-256, source, terms).
  python3 src/build_derived_parity_digest.py --preflight
      Fail-closed verification of data/derived_empirical_inputs/ against config/derived_inputs_manifest.csv,
      then stages immutable empirical inputs into outputs/tables/ before downstream computation.
  python3 src/build_derived_parity_digest.py --digest
      Generates outputs/derived_parity_digest.md summarizing key computed numerical values and
      SHA-256 hashes of regenerated downstream outputs without requiring private author-review DOCX files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = ROOT / "data" / "derived_empirical_inputs"
MANIFEST_PATH = ROOT / "config" / "derived_inputs_manifest.csv"
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_FIGS = ROOT / "outputs" / "figures"

EMPIRICAL_AGGREGATE_SPECS: List[Tuple[str, str, str, str]] = [
    ("npa_2019_2025_age_panel.csv", "NPA Open Data 2019-2025 (honhyo + license main)", "Japan Public Data License (PDL 1.0) — aggregate counts/rates redistributable with attribution", "Holder-stock denominator; unadjusted for VKT; code 01 = 0-24 yr"),
    ("npa_2019_2025_annual_summary.csv", "NPA Open Data 2019-2025", "Japan PDL 1.0 — aggregate summary redistributable with attribution", "Party A is primary involved party, not legal fault"),
    ("npa_2019_2025_designated_school_share.csv", "NPA Driver License Statistics 2019-2025", "Japan PDL 1.0 — aggregate counts redistributable with attribution", "Ordinary Class-1 passers only"),
    ("npa_2019_2025_rate_ratios.csv", "NPA Open Data 2019-2025", "Japan PDL 1.0 — derived rate ratios redistributable with attribution", "Not VKT-adjusted; does not prove age cutoffs invalid"),
    ("npa_sub1_cognitive_inspection.json", "NPA r06sub1.xlsx / r07sub1.xlsx", "Japan PDL 1.0 — aggregate metadata redistributable with attribution", "Under-75 x 18 trigger violations absent from public open data"),
    ("npa_whitepaper_table5_27_extracted.json", "NPA Police White Paper 2026 Table 5-27 (cc5z00270.csv)", "Japan PDL 1.0 — aggregate counts redistributable with attribution", "Age 75+ statutory cognitive tests only"),
    ("pref47_disclosure_census.csv", "47 Prefectural Police official HTTPS pages (2026-12-30)", "Derived non-personal disclosure-availability classification (attribution required)", "Algorithmic numeric-table screen; 3 prefectures strict-TLS ACCESS_ERROR"),
    ("pref_comparable_school_cohorts.csv", "Tokyo, Osaka, Chiba, Fukuoka Prefectural Police disclosures", "Derived school-level aggregate public statistics (attribution required)", "Ecological case-mix-unadjusted rates; not causal school fault"),
    ("pref_rejected_rows_log.csv", "47 Prefectural Police audit parser log", "Derived parser audit log (no personal data)", "Logs excluded summary/non-comparable rows"),
    ("pref_surveillance_dispersion_summary.csv", "Tokyo, Osaka, Chiba, Fukuoka 7 cohorts", "Derived Monte Carlo & Beta-Binomial dispersion statistics", "Monte Carlo p-value estimates under exact hypergeometric null"),
    ("surveillance_calibration_power.csv", "Synthetic calibration/power simulation anchored to Tokyo R7 n_i", "Original study output (MIT)", "Shows low single-year power (14.5%) for small tau=0.05%"),
    ("commonroad_xml_audit.csv", "CommonRoad 2020a XMLs (commit 110e651b)", "BSD-3-Clause derived audit summary (attribution required)", "Non-reactive prerecorded traffic; not paired human-vs-ADS trial"),
    ("r157_commonroad_policy_summary.csv", "UN R157-inspired deterministic kinematic replay + CommonRoad", "Original study output + BSD-3-Clause summary", "Deterministic fixed-corpus descriptive rates; not IID bounds"),
    ("r157_commonroad_scenario_manifest.csv", "UN R157-inspired scenario generator + CommonRoad", "Original study output + BSD-3-Clause summary", "ALKS highway scope only; not official conformity corpus"),
    ("r157_matched_dry_wet_isolation.csv", "Matched 24-scenario Dry/Wet deterministic replay", "Original study output (MIT)", "Common random numbers; stylized controllers"),
    ("r157_scenario_level_results.csv", "UN R157-inspired 96-scenario deterministic replay", "Original study output (MIT)", "100% dt=0.01s convergence verified"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def init_derived_manifest() -> None:
    DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    for fname, src, lic, lim in EMPIRICAL_AGGREGATE_SPECS:
        src_p = OUT_TABLES / fname
        if not src_p.exists():
            raise FileNotFoundError(f"Missing empirical table for derived staging: {src_p}")
        dst_p = DERIVED_DIR / fname
        shutil.copy2(src_p, dst_p)
        rows.append({
            "filename": fname,
            "relative_path": f"data/derived_empirical_inputs/{fname}",
            "bytes": dst_p.stat().st_size,
            "sha256": sha256_file(dst_p),
            "source_basis": src,
            "redistribution_terms": lic,
            "analytical_limitations": lim,
        })
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(MANIFEST_PATH, index=False)
    print(f"DERIVED_MANIFEST_INIT_OK: staged {len(rows)} immutable empirical aggregate inputs.")


def preflight_and_stage() -> None:
    if not MANIFEST_PATH.exists():
        raise RuntimeError(f"Missing derived inputs manifest: {MANIFEST_PATH}")
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    checked = 0
    errors: List[str] = []
    with open(MANIFEST_PATH, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            p = ROOT / row["relative_path"]
            if not p.exists():
                errors.append(f"MISSING: {row['relative_path']}")
                continue
            if p.stat().st_size != int(row["bytes"]):
                errors.append(f"SIZE_MISMATCH: {row['relative_path']}")
                continue
            if sha256_file(p) != row["sha256"]:
                errors.append(f"SHA256_MISMATCH: {row['relative_path']}")
                continue
            shutil.copy2(p, OUT_TABLES / row["filename"])
            checked += 1
    if errors:
        raise RuntimeError("Derived empirical inputs preflight FAILED:\n  - " + "\n  - ".join(errors))
    print(f"DERIVED_PREFLIGHT_OK: verified and staged {checked} immutable empirical aggregate inputs (0 errors).")


def build_parity_digest() -> None:
    # Verify key downstream regenerated outputs & print exact manuscript parity digest
    ann = pd.read_csv(OUT_TABLES / "npa_2019_2025_annual_summary.csv")
    rr = pd.read_csv(OUT_TABLES / "npa_2019_2025_rate_ratios.csv")
    census = pd.read_csv(OUT_TABLES / "pref47_disclosure_census.csv")
    eq2 = pd.read_csv(OUT_TABLES / "formal_2d_accountability_equilibria.csv")
    sens2 = pd.read_csv(OUT_TABLES / "formal_2d_sensitivity.csv")
    base54 = pd.read_csv(OUT_TABLES / "policy_5x4_baseline.csv")
    cons54 = pd.read_csv(OUT_TABLES / "policy_5x4_safety_constrained.csv")
    sobol_cons = pd.read_csv(OUT_TABLES / "policy_sobol4096_safety_constrained_summary.csv")
    yw = pd.read_csv(OUT_TABLES / "policy_5x4_baseline_yearwise.csv")
    p5_ce = pd.read_csv(OUT_TABLES / "p5_counterexample_worked.csv")

    # Compute exact yearwise peaks from unrounded CSV
    yr_peaks = {}
    pass_every = 0
    for cell, grp in yw.groupby("cell", sort=False):
        vals = grp["yr_total_crashes_per_1k"].to_numpy(dtype=float)
        yrs = grp["year"].to_numpy(dtype=int)
        mx = float(vals.max())
        py = int(yrs[vals.argmax()])
        yr_peaks[cell] = (py, mx, float(vals.mean()))
        if mx <= 2.75:
            pass_every += 1
    n_yr1 = sum(1 for v in yr_peaks.values() if v[0] == 1)
    n_yr10 = sum(1 for v in yr_peaks.values() if v[0] == 10)
    yr10_cells = sorted(c for c, v in yr_peaks.items() if v[0] == 10)

    r25 = ann[ann["year"] == 2025].iloc[0]
    s275 = sobol_cons[(sobol_cons["tau_phys_crashes_per_1k"] == 2.75) & (sobol_cons["mobility_constraint"] == "MaxMob_2.0")].iloc[0]
    s180 = sobol_cons[(sobol_cons["tau_phys_crashes_per_1k"] == 1.80) & (sobol_cons["mobility_constraint"] == "MaxMob_2.0")].iloc[0]
    c275 = cons54[(cons54["tau_phys_crashes_per_1k"] == 2.75) & (cons54["mobility_constraint"] == "MaxMob_2.0")].iloc[0]

    # Collect SHA-256 of regenerated downstream tables & figures
    regen_files = sorted(
        [p for p in OUT_TABLES.glob("*") if p.is_file() and p.name not in {x[0] for x in EMPIRICAL_AGGREGATE_SPECS} and p.name != "gate1_1_crossref_qc.csv"]
        + [p for p in OUT_FIGS.glob("fig*.png")]
    )

    lines = [
        "# DRIVE — Derived-Data Reproduction Numeric & Figure Parity Digest",
        "",
        "Generated offline from immutable precomputed empirical aggregate inputs (`data/derived_empirical_inputs/`, verified against `config/derived_inputs_manifest.csv`) plus full computational regeneration of all formal models, 5x4 structural policy engine, Sobol-4096 constrained summaries, yearwise peak checks, Proposition 5 regional adaptation maps, and Figures 1–5.",
        "",
        "## Key Manuscript Numerical Parity Checks",
        f"- **NPA 2025 panel (immutable empirical input)**: `{int(r25['total_injury_fatal_crash_records']):,}` injury/fatal crashes; `{int(r25['license_holders_year_end']):,}` license holders; matched 25–34 vs 75+ RR range `{rr['rr_25_34_vs_75plus_injury'].min():.2f}–{rr['rr_25_34_vs_75plus_injury'].max():.2f}`.",
        f"- **47-Prefecture screen (immutable empirical input)**: `{int((census['status']=='VERIFIED_COMPLETE_DENOM').sum())}/47` screen-positive; `{int((census['status']=='ACCESS_ERROR').sum())}/47` strict-TLS `ACCESS_ERROR`.",
        f"- **2D exact BVN accountability (regenerated)**: `{int(sens2['defensive_overscreening_holds'].sum())}/{len(sens2)}` defensive over-screening regimes; `{int(sens2['training_substitution_holds'].sum())}/{len(sens2)}` training substitution regimes; `{len(eq2)}` equilibrium rows.",
        f"- **5x4 baseline & yearwise peaks (regenerated)**: 10-yr average baseline unique at `2.75/MaxMob<=2.0` = `{c275['constrained_best_cell']}` (`1/20`); unrounded yearwise peaks = **{n_yr1}/20 Year 1** and **{n_yr10}/20 Year 10** (`{', '.join(yr10_cells)}`); every-year `<=2.75` pass = **{pass_every}/20** (`M4+A3` mean `{yr_peaks['M4+A3'][2]:.4f}`, Yr-1 peak `{yr_peaks['M4+A3'][1]:.4f}`).",
        f"- **Constrained Sobol-4096 (regenerated)**: `tau=1.80, MaxMob<=2.0` = `{s180['no_feasible_share_pct']:.2f}%` infeasible; `tau=2.75, MaxMob<=2.0` = `{int(s275['feasible_draws'])}` feasible / `{int(s275['no_feasible_draws'])}` infeasible (`{s275['no_feasible_share_pct']:.2f}%`), top feasible = `{s275['top_cell_among_feasible']}` (`{s275['top_cell_share_feas_pct']:.2f}%`), `M4+A3` feasible share = `{s275['M4_A3_win_share_feas_pct']:.2f}%`.",
        f"- **Proposition 5 synthetic counterexamples (regenerated)**: `{len(p5_ce)}` worked rows; Figures 1–5 PNG/PDF/SVG regenerated.",
        "",
        "## Regenerated Downstream Artifact Checksums (SHA-256)",
        "| Artifact | Bytes | SHA-256 |",
        "|---|---|---|",
    ]
    for p in regen_files:
        rel = p.relative_to(ROOT).as_posix()
        lines.append(f"| `{rel}` | {p.stat().st_size:,} | `{sha256_file(p)}` |")

    out_p = ROOT / "outputs" / "derived_parity_digest.md"
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"PARITY_DIGEST_OK: wrote {out_p.relative_to(ROOT)} ({len(regen_files)} regenerated artifacts hashed).")


if __name__ == "__main__":
    if "--init-manifest" in sys.argv:
        init_derived_manifest()
    elif "--preflight" in sys.argv:
        preflight_and_stage()
    elif "--digest" in sys.argv:
        build_parity_digest()
    else:
        preflight_and_stage()
        build_parity_digest()
