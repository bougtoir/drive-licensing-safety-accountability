#!/usr/bin/env python3
"""
DRIVE Gate 1B — National NPA 2019-2025 Acquisition, Reconciliation & Empirical Analysis.

Acquires official NPA Traffic Accident Open Data (honhyo_2019..2025.csv) and
NPA Driver's License Statistics (r01_main.xlsx..r07main.xlsx + r07sub1.xlsx),
persists raw originals under drive_gate1/data/raw/ with SHA-256 ledger, and
generates reproducible machine-readable annual/age/class/school-share tables.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import unicodedata
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import openpyxl
import pandas as pd
import scipy.stats as stats
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_ACC = ROOT / "data" / "raw" / "npa_accidents"
RAW_LIC = ROOT / "data" / "raw" / "npa_licenses"
LEDGER_PATH = ROOT / "data" / "raw" / "acquisition_ledger.csv"
OUT_TABLES = ROOT / "outputs" / "tables"

RAW_ACC.mkdir(parents=True, exist_ok=True)
RAW_LIC.mkdir(parents=True, exist_ok=True)
OUT_TABLES.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "DRIVE-Research-Gate1/1.0 (Academic Non-Commercial)"}
NPA_BASE = "https://www.npa.go.jp"

LICENSE_URLS = {
    2019: f"{NPA_BASE}/publications/statistics/koutsuu/menkyo/r01/r01_main.xlsx",
    2020: f"{NPA_BASE}/publications/statistics/koutsuu/menkyo/r02/r02_main.xlsx",
    2021: f"{NPA_BASE}/publications/statistics/koutsuu/menkyo/r03/r03_main.xlsx",
    2022: f"{NPA_BASE}/publications/statistics/koutsuu/menkyo/r04/r04_main.xlsx",
    2023: f"{NPA_BASE}/publications/statistics/koutsuu/menkyo/r05/r05_main.xlsx",
    2024: f"{NPA_BASE}/publications/statistics/koutsuu/r06main.xlsx",
    2025: f"{NPA_BASE}/publications/statistics/koutsuu/r07main.xlsx",
}

EXTRA_LICENSE_URLS = {
    "r07sub1.xlsx": f"{NPA_BASE}/publications/statistics/koutsuu/r07sub1.xlsx",
    "r06sub1.xlsx": f"{NPA_BASE}/publications/statistics/koutsuu/r06sub1.xlsx",
}

# NPA honhyo age codes (codebook): 01=0-24, 25=25-34, 35=35-44, 45=45-54, 55=55-64, 65=65-74, 75=75+
AGE_BAND_LABELS = {
    1: "0-24 (honhyo code 01; license holders 16-24)",
    25: "25-34",
    35: "35-44",
    45: "45-54",
    55: "55-64",
    65: "65-74",
    75: "75+",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def append_ledger(row: Dict[str, object]) -> None:
    fieldnames = [
        "dataset_id",
        "source_url",
        "year_or_version",
        "retrieved_utc",
        "local_path",
        "bytes",
        "sha256",
        "license_terms",
        "status",
    ]
    exists = LEDGER_PATH.exists()
    existing_keys = set()
    if exists:
        with open(LEDGER_PATH, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing_keys.add((r["dataset_id"], r["local_path"]))
    if (str(row["dataset_id"]), str(row["local_path"])) in existing_keys:
        return
    with open(LEDGER_PATH, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def download_file(url: str, dest: Path, dataset_id: str, version: str, license_terms: str) -> bool:
    import frozen_repro_guard as frg

    if frg.is_frozen_mode():
        row = frg.verify_single_file(dest, ROOT)
        append_ledger(
            {
                "dataset_id": dataset_id,
                "source_url": url,
                "year_or_version": version,
                "retrieved_utc": row.get("retrieved_utc", "UNKNOWN"),
                "local_path": str(dest.relative_to(ROOT)),
                "bytes": dest.stat().st_size,
                "sha256": row["sha256"],
                "license_terms": license_terms,
                "status": "FROZEN_VERIFIED_SHA256",
            }
        )
        return True

    # Explicit DRIVE_MODE=reacquire (ALWAYS verify against immutable manifest before installing!)
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        res = frg.reacquire_and_verify(dest, data, url, ROOT)
        status = str(res["status"])
        append_ledger(
            {
                "dataset_id": dataset_id,
                "source_url": url,
                "year_or_version": version,
                "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "local_path": str(dest.relative_to(ROOT)),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "license_terms": license_terms,
                "status": status,
            }
        )
        return not bool(res["drift"])
    except Exception as exc:
        append_ledger(
            {
                "dataset_id": dataset_id,
                "source_url": url,
                "year_or_version": version,
                "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "local_path": str(dest.relative_to(ROOT)),
                "bytes": 0,
                "sha256": "",
                "license_terms": license_terms,
                "status": f"ERROR:{type(exc).__name__}:{exc}",
            }
        )
        return False


def discover_honhyo_url(year: int) -> Optional[str]:
    import frozen_repro_guard as frg

    page_url = f"{NPA_BASE}/publications/statistics/koutsuu/opendata/{year}/opendata_{year}.html"
    frg.guard_network_access(page_url)
    req = urllib.request.Request(page_url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    matches = re.findall(r'href="([^"]*honhyo[^"]*\.csv)"', html, re.I)
    if not matches:
        return None
    href = matches[0]
    if href.startswith("http"):
        return href
    if href.startswith("/"):
        return NPA_BASE + href
    return f"{NPA_BASE}/publications/statistics/koutsuu/opendata/{year}/{href}"


def exact_poisson_rate_ci(k: int, exposure: float, conf: float = 0.95) -> Tuple[float, float, float]:
    alpha = 1.0 - conf
    rate = (k / exposure) * 100000.0 if exposure > 0 else float("nan")
    lo_k = 0.0 if k == 0 else stats.chi2.ppf(alpha / 2.0, 2 * k) / 2.0
    hi_k = stats.chi2.ppf(1.0 - alpha / 2.0, 2 * (k + 1)) / 2.0
    return rate, (lo_k / exposure) * 100000.0, (hi_k / exposure) * 100000.0


def exact_poisson_rate_ratio_ci(
    k1: int, e1: float, k2: int, e2: float, conf: float = 0.95
) -> Tuple[float, float, float]:
    """Exact conditional binomial CI for ratio of two Poisson rates (k1/e1) / (k2/e2)."""
    if k1 == 0 or k2 == 0 or e1 <= 0 or e2 <= 0:
        return float("nan"), float("nan"), float("nan")
    rr = (k1 / e1) / (k2 / e2)
    alpha = 1.0 - conf
    n = k1 + k2
    p_lo = stats.beta.ppf(alpha / 2.0, k1, n - k1 + 1)
    p_hi = stats.beta.ppf(1.0 - alpha / 2.0, k1 + 1, n - k1)
    rr_lo = (p_lo / (1.0 - p_lo)) * (e2 / e1)
    rr_hi = (p_hi / (1.0 - p_hi)) * (e2 / e1)
    return rr, rr_lo, rr_hi


def parse_license_holders_by_age_xlsx(xlsx_path: Path) -> Tuple[int, Dict[int, int]]:
    """
    Parse NPA rXX_main.xlsx age-by-license-holders table (sheet 'イ 年齢別、種類別運転免許保有者数').
    Uses NFKC normalization for full-width Japanese digits and extracts the rightmost total column.
    """
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    age_buckets = {1: 0, 25: 0, 35: 0, 45: 0, 55: 0, 65: 0, 75: 0}
    total_holders = 0

    target_sheet = None
    for name in wb.sheetnames:
        ws = wb[name]
        head_text = ""
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i > 4:
                break
            head_text += " ".join(str(c) for c in row if c is not None)
        if "年齢別" in head_text and "種類別" in head_text and "保有者" in head_text:
            target_sheet = name
            break
    if target_sheet is None:
        wb.close()
        raise RuntimeError(f"Could not locate age-by-type sheet in {xlsx_path}")

    ws = wb[target_sheet]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()

    def map_age_label(lbl: str) -> Optional[int]:
        s = unicodedata.normalize("NFKC", lbl)
        s = re.sub(r"\s+", "", s).replace("歳", "").replace("～", "-").replace("〜", "-").replace("~", "-").replace("－", "-")
        if s in ("16-19", "20-24"):
            return 1
        if s in ("25-29", "30-34"):
            return 25
        if s in ("35-39", "40-44"):
            return 35
        if s in ("45-49", "50-54"):
            return 45
        if s in ("55-59", "60-64"):
            return 55
        if s in ("65-69", "70-74"):
            return 65
        if s in ("75-79", "80-84", "85以上"):
            return 75
        return None

    for row in rows:
        if not row:
            continue
        non_empty = [c for c in row if c is not None and str(c).strip() != ""]
        if not non_empty:
            continue
        first_str = unicodedata.normalize("NFKC", str(non_empty[0])).strip()
        nums = [int(round(c)) for c in row if isinstance(c, (int, float)) and not math.isnan(c)]
        if not nums:
            continue
        val = nums[-1]  # rightmost column is total (第一種 + 第二種)
        if re.sub(r"\s+", "", first_str) in ("計", "合計", "総数") and val > 50_000_000:
            total_holders = val
            continue
        code = map_age_label(first_str)
        if code is not None:
            age_buckets[code] += val

    if total_holders == 0:
        total_holders = sum(age_buckets.values())
    return total_holders, age_buckets


def parse_designated_school_share_xlsx(xlsx_path: Path) -> Dict[str, Optional[int]]:
    """
    Parse ordinary Class-1 driving exam passers & designated-school graduates from
    sheet 'イ 運転免許試験合格者の内訳' in NPA rXX_main.xlsx.
    """
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    res = {
        "ordinary_total_passers": None,
        "ordinary_designated_grad_passers": None,
        "ordinary_non_exempt_exam_passers": None,
        "ordinary_foreign_conversion_passers": None,
        "sheet": None,
    }
    for name in wb.sheetnames:
        ws = wb[name]
        rows = list(ws.iter_rows(values_only=True))
        head = " ".join(str(c) for r in rows[:4] for c in r if c is not None)
        if "運転免許試験合格者の内訳" in head:
            res["sheet"] = name
            in_class1 = False
            for r in rows:
                non_empty = [unicodedata.normalize("NFKC", str(c)).strip() for c in r if c is not None and str(c).strip() != ""]
                if not non_empty:
                    continue
                row_txt = re.sub(r"\s+", "", " ".join(non_empty[:3]))
                if "第一種免許" in row_txt:
                    in_class1 = True
                if in_class1 and re.sub(r"\s+", "", non_empty[0]) == "普通":
                    nums = [int(round(c)) for c in r if isinstance(c, (int, float)) and not math.isnan(c)]
                    if len(nums) >= 2:
                        res["ordinary_designated_grad_passers"] = nums[0]
                        res["ordinary_total_passers"] = nums[-1]
                        if len(nums) >= 6:
                            res["ordinary_foreign_conversion_passers"] = nums[-2]
                        break
            break
    wb.close()
    return res


def inspect_sub1_temporary_cognitive(xlsx_path: Path) -> Dict[str, object]:
    """Inspect r07sub1.xlsx for temporary cognitive test counts & any <75 violation cross-tabs."""
    wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
    hits = []
    for name in wb.sheetnames:
        ws = wb[name]
        rows = list(ws.iter_rows(values_only=True))
        head = " ".join(str(c) for r in rows[:10] for c in r if c is not None)
        if any(k in head for k in ["臨時認知", "基準行為", "認知機能検査", "運転技能検査"]):
            sample_nums = []
            for r in rows[:40]:
                rtxt = " ".join(str(c) for c in r if c is not None)
                if any(k in rtxt for k in ["合計", "総数", "計", "臨時認知", "177"]):
                    sample_nums.append(rtxt[:180])
            hits.append({"sheet": name, "header": head[:200], "key_rows": sample_nums[:8]})
    wb.close()
    return {"file": xlsx_path.name, "matched_sheets": hits}


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "gate1_config.yaml").read_text(encoding="utf-8"))
    years = cfg["npa_national"]["years"]
    mv_codes = set(cfg["npa_national"]["motor_vehicle_party_codes"])

    # 1. Acquire all 2019-2025 honhyo CSVs and license XLSX files
    honhyo_paths: Dict[int, Path] = {}
    lic_paths: Dict[int, Path] = {}

    for y in years:
        h_dest = RAW_ACC / f"honhyo_{y}.csv"
        if not h_dest.exists():
            url = discover_honhyo_url(y)
            if url:
                download_file(url, h_dest, f"npa_honhyo_{y}", str(y), "Japan Public Data License (PDL 1.0)")
        else:
            download_file(
                f"{NPA_BASE}/publications/statistics/koutsuu/opendata/{y}/honhyo_{y}.csv",
                h_dest,
                f"npa_honhyo_{y}",
                str(y),
                "Japan Public Data License (PDL 1.0)",
            )
        if h_dest.exists() and h_dest.stat().st_size > 1000:
            honhyo_paths[y] = h_dest

        l_dest = RAW_LIC / f"npa_license_main_{y}.xlsx"
        if download_file(LICENSE_URLS[y], l_dest, f"npa_license_main_{y}", str(y), "Japan Public Data License (PDL 1.0)"):
            lic_paths[y] = l_dest

    for fname, url in EXTRA_LICENSE_URLS.items():
        download_file(url, RAW_LIC / fname, f"npa_{fname}", fname, "Japan Public Data License (PDL 1.0)")

    # 1b. Download & programmatically extract Police White Paper 2026 Table 5-27 (cc5z00270.csv)
    wp_url = "https://www.npa.go.jp/hakusyo/r08/honbun/csv/cc5z00270.csv"
    wp_dest = RAW_LIC / "wp2026_table5_27_cc5z00270.csv"
    wp_extracted: Dict[str, object] = {"source_url": wp_url, "status": "UNAVAILABLE"}
    wp_ok = download_file(wp_url, wp_dest, "npa_wp2026_table5_27", "R7_2025", "Japan Public Data License (PDL 1.0)")
    import frozen_repro_guard as frg
    if not frg.is_frozen_mode():
        print("=== DRIVE_MODE=reacquire (NPA): acquisition-only complete; locked outputs/tables untouched ===")
        return
    if wp_ok:
        import csv as _csv
        import io as _io
        raw_txt = wp_dest.read_bytes().decode("cp932", errors="replace")
        rows_wp = list(_csv.reader(_io.StringIO(raw_txt)))
        parsed_wp = {}
        for r in rows_wp:
            if not r or len(r) < 4:
                continue
            lbl = unicodedata.normalize("NFKC", r[0]).strip()
            if ("更新時の認知機能検査" in lbl or "臨時認知機能検査" in lbl) and r[1].strip() and r[2].strip() and r[3].strip():
                no_flag = int(r[1].replace(",", "").strip())
                flagged = int(r[2].replace(",", "").strip())
                total = int(r[3].replace(",", "").strip())
                assert no_flag + flagged == total, f"Row sum mismatch in {lbl}"
                key = "renewal_cognitive_test" if "更新時" in lbl else "temporary_cognitive_test"
                parsed_wp[key] = {
                    "label_ja": lbl,
                    "no_dementia_risk_persons": no_flag,
                    "dementia_risk_flagged_persons": flagged,
                    "total_persons": total,
                    "flagged_pct": round(100.0 * flagged / total, 4),
                }
        wp_extracted = {
            "source_url": wp_url,
            "local_path": str(wp_dest.relative_to(ROOT)),
            "sha256": sha256_file(wp_dest),
            "table_title_ja": rows_wp[0][0].strip() if rows_wp else "",
            "status": "VERIFIED_PROGRAMMATIC_EXTRACTION",
            "extracted": parsed_wp,
        }
    (OUT_TABLES / "npa_whitepaper_table5_27_extracted.json").write_text(
        json.dumps(wp_extracted, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. Parse license holders by age for all years
    lic_totals: Dict[int, int] = {}
    lic_age: Dict[int, Dict[int, int]] = {}
    school_shares: List[Dict[str, object]] = []

    for y in years:
        if y in lic_paths:
            tot, buckets = parse_license_holders_by_age_xlsx(lic_paths[y])
            lic_totals[y] = tot
            lic_age[y] = buckets
            sh = parse_designated_school_share_xlsx(lic_paths[y])
            tot_p = sh["ordinary_total_passers"]
            des_p = sh["ordinary_designated_grad_passers"]
            school_shares.append(
                {
                    "year": y,
                    "ordinary_total_passers": tot_p,
                    "ordinary_designated_grad_passers": des_p,
                    "designated_share_pct": round(100.0 * des_p / tot_p, 3) if (tot_p and des_p) else None,
                    "source_sheet": sh["sheet"],
                }
            )

    # 3. Parse honhyo_YYYY.csv for all 7 years
    annual_summary_rows = []
    age_panel_rows = []
    ratio_rows = []

    for y in years:
        if y not in honhyo_paths:
            continue
        df = pd.read_csv(honhyo_paths[y], encoding="cp932", low_memory=False)
        total_records = len(df)

        # Locate exact columns dynamically (robust across 2019-2025)
        col_sev = [c for c in df.columns if "事故内容" in c][0]
        col_dead = [c for c in df.columns if "死者数" in c][0]
        col_age_a = [c for c in df.columns if "年齢" in c and "当事者A" in c][0]
        col_type_a = [c for c in df.columns if "当事者種別" in c and "当事者A" in c][0]

        mv_df = df[df[col_type_a].isin(mv_codes)]
        mv_total = len(mv_df)
        fatal_all = int((df[col_sev] == 1).sum())
        fatal_mv = int((mv_df[col_sev] == 1).sum())
        total_fatalities = int(df[col_dead].sum())

        annual_summary_rows.append(
            {
                "year": y,
                "total_injury_fatal_crash_records": total_records,
                "mv_party_a_crash_records": mv_total,
                "fatal_crash_records_all": fatal_all,
                "fatal_crash_records_mv_party_a": fatal_mv,
                "total_fatality_persons": total_fatalities,
                "license_holders_year_end": lic_totals.get(y, 0),
                "mv_party_a_rate_per_100k_holders": round(100000.0 * mv_total / lic_totals[y], 2)
                if lic_totals.get(y, 0) > 0
                else None,
            }
        )

        # Age-band rates (end-year stock AND mean beginning/end-year stock where y-1 available)
        age_counts = {}
        fatal_counts = {}
        for code, label in AGE_BAND_LABELS.items():
            sub = mv_df[mv_df[col_age_a] == code]
            k_inj = len(sub)
            k_fat = int((sub[col_sev] == 1).sum())
            age_counts[code] = k_inj
            fatal_counts[code] = k_fat

            n_end = lic_age.get(y, {}).get(code, 0)
            n_prev = lic_age.get(y - 1, {}).get(code, 0)
            n_mean = 0.5 * (n_end + n_prev) if (n_end > 0 and n_prev > 0) else float(n_end)

            r_end, lo_end, hi_end = exact_poisson_rate_ci(k_inj, n_end)
            r_mean, lo_mean, hi_mean = exact_poisson_rate_ci(k_inj, n_mean)
            rf_end, lof_end, hif_end = exact_poisson_rate_ci(k_fat, n_end)

            age_panel_rows.append(
                {
                    "year": y,
                    "age_code": code,
                    "age_label": label,
                    "mv_party_a_crashes": k_inj,
                    "mv_party_a_fatal_crashes": k_fat,
                    "license_holders_end": n_end,
                    "license_holders_mean_stock": round(n_mean, 1),
                    "mean_stock_method": "MEAN_BEGIN_END_STOCK" if (n_end > 0 and n_prev > 0) else "END_YEAR_ONLY_PRIOR_YEAR_NOT_IN_PANEL",
                    "rate_per_100k_end_stock": round(r_end, 2),
                    "rate_ci95_lo": round(lo_end, 2),
                    "rate_ci95_hi": round(hi_end, 2),
                    "rate_per_100k_mean_stock": round(r_mean, 2),
                    "fatal_rate_per_100k_end_stock": round(rf_end, 2),
                    "fatal_ci95_lo": round(lof_end, 2),
                    "fatal_ci95_hi": round(hif_end, 2),
                    "boundary_mismatch_flag": (code == 1),
                }
            )

        # Rate ratios:
        #  - 25-34 vs 75+: matched age-band boundary (still holder-stock / unadjusted for km exposure)
        #  - 0-24 (code 01) vs 75+: MISMATCHED denominator (0-24 numerator vs 16-24 license holders) ->
        #    reported strictly as ILLUSTRATIVE with explicit unmatched-fraction sensitivity (f=0%, 5%, 10%, 15%)!
        n01 = lic_age.get(y, {}).get(1, 0)
        n25 = lic_age.get(y, {}).get(25, 0)
        n75 = lic_age.get(y, {}).get(75, 0)
        rr_inj, rr_inj_lo, rr_inj_hi = exact_poisson_rate_ratio_ci(age_counts[1], n01, age_counts[75], n75)
        rr_inj_f5, _, _ = exact_poisson_rate_ratio_ci(int(round(age_counts[1] * 0.95)), n01, age_counts[75], n75)
        rr_inj_f10, _, _ = exact_poisson_rate_ratio_ci(int(round(age_counts[1] * 0.90)), n01, age_counts[75], n75)
        rr_inj_f15, _, _ = exact_poisson_rate_ratio_ci(int(round(age_counts[1] * 0.85)), n01, age_counts[75], n75)
        rr_fat, rr_fat_lo, rr_fat_hi = exact_poisson_rate_ratio_ci(fatal_counts[1], n01, fatal_counts[75], n75)
        rr_25_75, rr_25_lo, rr_25_hi = exact_poisson_rate_ratio_ci(age_counts[25], n25, age_counts[75], n75)
        ratio_rows.append(
            {
                "year": y,
                "code01_ratio_status": "ILLUSTRATIVE_DENOM_MISMATCH_0_24_VS_16_24",
                "rr_code01_vs_75plus_injury": round(rr_inj, 3),
                "rr_code01_vs_75plus_injury_ci95_lo": round(rr_inj_lo, 3),
                "rr_code01_vs_75plus_injury_ci95_hi": round(rr_inj_hi, 3),
                "rr_code01_sens_unmatched_5pct": round(rr_inj_f5, 3),
                "rr_code01_sens_unmatched_10pct": round(rr_inj_f10, 3),
                "rr_code01_sens_unmatched_15pct": round(rr_inj_f15, 3),
                "rr_code01_vs_75plus_fatal": round(rr_fat, 3),
                "rr_code01_vs_75plus_fatal_ci95_lo": round(rr_fat_lo, 3),
                "rr_code01_vs_75plus_fatal_ci95_hi": round(rr_fat_hi, 3),
                "rr_25_34_vs_75plus_injury": round(rr_25_75, 3),
                "rr_25_34_vs_75plus_injury_ci95_lo": round(rr_25_lo, 3),
                "rr_25_34_vs_75plus_injury_ci95_hi": round(rr_25_hi, 3),
            }
        )

    # 4. Inspect r07sub1.xlsx for temporary cognitive test counts
    sub1_info = {}
    for fname in ["r07sub1.xlsx", "r06sub1.xlsx"]:
        p = RAW_LIC / fname
        if p.exists():
            sub1_info[fname] = inspect_sub1_temporary_cognitive(p)

    pd.DataFrame(annual_summary_rows).to_csv(OUT_TABLES / "npa_2019_2025_annual_summary.csv", index=False)
    pd.DataFrame(age_panel_rows).to_csv(OUT_TABLES / "npa_2019_2025_age_panel.csv", index=False)
    pd.DataFrame(ratio_rows).to_csv(OUT_TABLES / "npa_2019_2025_rate_ratios.csv", index=False)
    pd.DataFrame(school_shares).to_csv(OUT_TABLES / "npa_2019_2025_designated_school_share.csv", index=False)
    (OUT_TABLES / "npa_sub1_cognitive_inspection.json").write_text(
        json.dumps(sub1_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=== NPA 2019-2025 ANNUAL SUMMARY ===")
    print(pd.DataFrame(annual_summary_rows).to_string(index=False))
    print("\n=== RATE RATIOS (CODE 01 vs 75+) ===")
    print(pd.DataFrame(ratio_rows).to_string(index=False))
    print("\n=== DESIGNATED SCHOOL SHARE ===")
    print(pd.DataFrame(school_shares).to_string(index=False))


if __name__ == "__main__":
    main()
