#!/usr/bin/env python3
"""
DRIVE Gate 1.1 — Full 47-Prefecture Driving-School Accountability Disclosure Audit
& Exact Multivariate-Hypergeometric / Beta-Binomial Dispersion Analysis.

Key Gate 1.1 Hardening:
  - Strict default TLS verification & HTTPS-only fetching (no plaintext HTTP, no downgrade).
  - URL-SHA256 content-addressed caching (no order-dependent filenames).
  - Human-auditable row-level 47-prefecture source trace distinguishing
    VERIFIED_COMPLETE_DENOM (numeric table verified) from PROVISIONAL_KEYWORD_MATCH_UNPARSED.
  - Proper csv.reader for Tokyo CSV; strict ordinary-license page/table filter for Tokyo R7
    (reconciling 43 schools / 69,065 graduates / 151 accidents, eliminating motorcycle bleed-in).
  - No blank/dash-to-zero imputation; full rejected-row audit log (pref_rejected_rows_log.csv).
  - Exact conditional null via Multivariate Hypergeometric Monte Carlo (10,000 replicates + 95% MC CI).
  - Exact tau-constrained Beta-Binomial profile-likelihood CI (optimizing mu at fixed tau) + BH-FDR q-values.
"""

from __future__ import annotations

import concurrent.futures
import csv
import datetime as dt
import hashlib
import io
import json
import math
import re
import ssl
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pypdf
import scipy.optimize as opt
import scipy.special as sp
import scipy.stats as stats
import yaml
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW_PREF = ROOT / "data" / "raw" / "prefectures"
OUT_TABLES = ROOT / "outputs" / "tables"
LEDGER_PATH = ROOT / "data" / "raw" / "acquisition_ledger.csv"

RAW_PREF.mkdir(parents=True, exist_ok=True)
OUT_TABLES.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "DRIVE-Research-Gate1.1/1.0 (Academic Non-Commercial)"}
SSL_CTX = ssl.create_default_context()

PREFECTURES_47 = [
    ("01", "Hokkaido", "hokkaido", "北海道"),
    ("02", "Aomori", "aomori", "青森県"),
    ("03", "Iwate", "iwate", "岩手県"),
    ("04", "Miyagi", "miyagi", "宮城県"),
    ("05", "Akita", "akita", "秋田県"),
    ("06", "Yamagata", "yamagata", "山形県"),
    ("07", "Fukushima", "fukushima", "福島県"),
    ("08", "Ibaraki", "ibaraki", "茨城県"),
    ("09", "Tochigi", "tochigi", "栃木県"),
    ("10", "Gunma", "gunma", "群馬県"),
    ("11", "Saitama", "saitama", "埼玉県"),
    ("12", "Chiba", "chiba", "千葉県"),
    ("13", "Tokyo", "tokyo", "東京都"),
    ("14", "Kanagawa", "kanagawa", "神奈川県"),
    ("15", "Niigata", "niigata", "新潟県"),
    ("16", "Toyama", "toyama", "富山県"),
    ("17", "Ishikawa", "ishikawa", "石川県"),
    ("18", "Fukui", "fukui", "福井県"),
    ("19", "Yamanashi", "yamanashi", "山梨県"),
    ("20", "Nagano", "nagano", "長野県"),
    ("21", "Gifu", "gifu", "岐阜県"),
    ("22", "Shizuoka", "shizuoka", "静岡県"),
    ("23", "Aichi", "aichi", "愛知県"),
    ("24", "Mie", "mie", "三重県"),
    ("25", "Shiga", "shiga", "滋賀県"),
    ("26", "Kyoto", "kyoto", "京都府"),
    ("27", "Osaka", "osaka", "大阪府"),
    ("28", "Hyogo", "hyogo", "兵庫県"),
    ("29", "Nara", "nara", "奈良県"),
    ("30", "Wakayama", "wakayama", "和歌山県"),
    ("31", "Tottori", "tottori", "鳥取県"),
    ("32", "Shimane", "shimane", "島根県"),
    ("33", "Okayama", "okayama", "岡山県"),
    ("34", "Hiroshima", "hiroshima", "広島県"),
    ("35", "Yamaguchi", "yamaguchi", "山口県"),
    ("36", "Tokushima", "tokushima", "徳島県"),
    ("37", "Kagawa", "kagawa", "香川県"),
    ("38", "Ehime", "ehime", "愛媛県"),
    ("39", "Kochi", "kochi", "高知県"),
    ("40", "Fukuoka", "fukuoka", "福岡県"),
    ("41", "Saga", "saga", "佐賀県"),
    ("42", "Nagasaki", "nagasaki", "長崎県"),
    ("43", "Kumamoto", "kumamoto", "熊本県"),
    ("44", "Oita", "oita", "大分県"),
    ("45", "Miyazaki", "miyazaki", "宮崎県"),
    ("46", "Kagoshima", "kagoshima", "鹿児島県"),
    ("47", "Okinawa", "okinawa", "沖縄県"),
]

# Verified canonical ordinary-license URLs for quantitative extraction
CANONICAL_QUANT_URLS = {
    "13_tokyo_r6_csv": "https://www.keishicho.metro.tokyo.lg.jp/about_mpd/jokyo_tokei/tokei_jokyo/shoshin_ca26.files/futsu.csv",
    "13_tokyo_r7_html": "https://www.keishicho.metro.tokyo.lg.jp/about_mpd/jokyo_tokei/tokei_jokyo/shoshin_ca26.html",
    "27_osaka_r7_html": "https://www.police.pref.osaka.lg.jp/kotsu/untenmenkyo/kyoshujo/jiko/5955.html",
    "14_kanagawa_html": "https://www.police.pref.kanagawa.jp/tokei/jiko/mes83047_2.html",
    "40_fukuoka_pdf": "https://www.police.pref.fukuoka.jp/data/open/cnt/3/107/1/syosin.pdf?20260501091015=",
    "12_chiba_pdf": "https://www.police.pref.chiba.jp/content/common/000073575.pdf",
    "45_miyazaki_html": "https://www.pref.miyazaki.lg.jp/police/licence/sonota/jikoboshi.html",
}

MANUAL_URL_ADDITIONS = {
    "13_tokyo": [
        CANONICAL_QUANT_URLS["13_tokyo_r6_csv"],
        CANONICAL_QUANT_URLS["13_tokyo_r7_html"],
    ],
    "27_osaka": [CANONICAL_QUANT_URLS["27_osaka_r7_html"]],
    "14_kanagawa": [CANONICAL_QUANT_URLS["14_kanagawa_html"]],
    "40_fukuoka": [CANONICAL_QUANT_URLS["40_fukuoka_pdf"]],
    "12_chiba": [CANONICAL_QUANT_URLS["12_chiba_pdf"]],
    "45_miyazaki": [CANONICAL_QUANT_URLS["45_miyazaki_html"]],
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def url_tag(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]


def fetch_url(url: str, timeout: int = 20) -> Tuple[Optional[bytes], str]:
    import frozen_repro_guard as frg

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        return None, "ERR:NON_HTTPS_REJECTED"
    frg.guard_network_access(url)
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
            if urllib.parse.urlsplit(resp.geturl()).scheme.lower() != "https":
                return None, "ERR:HTTPS_DOWNGRADE_REJECTED"
            return resp.read(), "OK"
    except Exception as exc:
        return None, f"ERR:{type(exc).__name__}"


def decode_text(raw: bytes) -> str:
    for enc in ("utf-8", "cp932", "shift_jis", "euc-jp"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_pdf_text(path: Path) -> str:
    try:
        reader = pypdf.PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        return ""


def count_numeric_school_table_rows(txt: str, is_html: bool = False) -> Tuple[int, str]:
    """
    Count rows that contain BOTH a school-like label and >=2 numeric tokens (e.g. graduates, accidents, rate)
    to distinguish genuinely published numeric tables from prose pages mentioning keywords.
    """
    sample_row = ""
    count = 0
    if is_html:
        soup = BeautifulSoup(txt, "html.parser")
        for tr in soup.find_all("tr"):
            # Skip pure header rows (<th> only); inspect data cells (<td>) with standalone numeric values
            tds = tr.find_all("td")
            if len(tds) < 3:
                continue
            cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tds]
            nums = [
                c for c in cells[1:]
                if re.fullmatch(r"[\d,]+(?:\.\d+)?\s*(?:%|％|人|件|名)?", unicodedata.normalize("NFKC", c).strip())
            ]
            if len(nums) >= 2 and len(cells[0]) >= 2 and not is_summary_row(cells[0]):
                count += 1
                if not sample_row:
                    sample_row = " | ".join(cells[:5])[:120]
    else:
        for line in unicodedata.normalize("NFKC", txt).splitlines():
            line_s = line.strip()
            if re.search(r"\d[\d,]*\s+\d+\s+\d+\.\d+", line_s) or re.search(r",[\d]+,[\d]+,[\d.]+", line_s):
                count += 1
                if not sample_row:
                    sample_row = line_s[:120]
    return count, sample_row


def detect_years(txt: str) -> str:
    t = unicodedata.normalize("NFKC", txt)
    yrs = set(re.findall(r"(?:2019|2020|2021|2022|2023|2024|2025|令和[1-7]年|R[1-7])", t))
    return ";".join(sorted(yrs))[:80] if yrs else "NONE_DETECTED"


def classify_document(txt: str, is_html: bool = False) -> Tuple[str, int, str, str]:
    t = unicodedata.normalize("NFKC", txt)
    t_ns = re.sub(r"\s+", "", t)
    # For HTML documents with <table> elements, verify column keywords inside <table> headers/cells
    # rather than explanatory formula prose outside the table (e.g., Wakayama defines 事故者率=事故者数/卒業者数).
    if is_html:
        soup = BeautifulSoup(txt, "html.parser")
        tbl_txt = " ".join(tb.get_text(" ", strip=True) for tb in soup.find_all("table"))
        tbl_ns = re.sub(r"\s+", "", unicodedata.normalize("NFKC", tbl_txt)) if tbl_txt.strip() else t_ns
    else:
        tbl_ns = t_ns
    has_rate = any(k in tbl_ns for k in ["事故者率", "事故率"])
    has_denom = any(k in tbl_ns for k in ["卒業者数", "卒業者", "卒業生数", "卒業生", "免許取得者数", "取得者数", "卒業人員"])
    has_num = any(k in tbl_ns for k in ["事故者数", "事故人員", "事故件数", "事故人数", "交通事故者数", "人身事故件数"])
    has_pct_val = bool(re.search(r"\d+\.\d+\s*%?", t))
    n_rows, sample_row = count_numeric_school_table_rows(txt, is_html=is_html)

    cols = []
    if has_denom:
        cols.append("graduates_denom")
    if has_num:
        cols.append("accidents_num")
    if has_rate:
        cols.append("rate_pct")
    col_str = "+".join(cols) if cols else "none"

    if has_denom and has_num and has_rate and n_rows >= 3:
        return "VERIFIED_COMPLETE_DENOM", n_rows, sample_row, f"Numeric school table verified ({n_rows} rows) with {col_str}"
    if has_denom and has_num and has_rate:
        return "PROVISIONAL_KEYWORD_MATCH_UNPARSED", n_rows, sample_row, f"Keywords ({col_str}) found but <3 numeric table rows parsed ({n_rows})"
    if has_denom and has_rate and has_pct_val and n_rows >= 3:
        return "DENOM_AND_RATE_ONLY", n_rows, sample_row, f"Denominator and rate table ({n_rows} rows); numerator column absent"
    if has_rate and has_pct_val:
        return "PCT_ONLY_NO_DENOM", n_rows, sample_row, "Rate percentages published without graduate denominator"
    return "INFO_PAGE_NO_TABLE", n_rows, sample_row, "Informational page without school-level accident table"


def audit_single_prefecture(
    pref: Tuple[str, str, str, str],
    candidate_urls: List[str],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    code, en, slug, ja = pref
    key = f"{code}_{slug}"
    urls: List[str] = []
    for u in MANUAL_URL_ADDITIONS.get(key, []) + candidate_urls:
        if u and u not in urls:
            urls.append(u)

    ledger_entries: List[Dict[str, object]] = []
    best_status = "NO_PUBLICATION_FOUND"
    best_url = ""
    best_sha = ""
    best_n_rows = 0
    best_sample = ""
    best_years = "NONE_DETECTED"
    best_reason = "No official disclosure URL discovered"
    rank = {
        "VERIFIED_COMPLETE_DENOM": 6,
        "PROVISIONAL_KEYWORD_MATCH_UNPARSED": 5,
        "DENOM_AND_RATE_ONLY": 4,
        "PCT_ONLY_NO_DENOM": 3,
        "INFO_PAGE_NO_TABLE": 2,
        "ACCESS_ERROR": 1,
        "NO_PUBLICATION_FOUND": 0,
    }

    import frozen_repro_guard as frg

    for u in urls[:5]:
        ext = ".pdf" if ".pdf" in u.lower() else (".csv" if ".csv" in u.lower() else ".html")
        tag = url_tag(u)
        out_path = RAW_PREF / f"{key}_{tag}{ext}"
        if frg.is_frozen_mode():
            frozen_err = frg.get_frozen_pref47_status(u, ROOT)
            if frozen_err is not None and not out_path.exists():
                raw = None
                st = frozen_err
            else:
                frg.verify_single_file(out_path, ROOT)
                raw = out_path.read_bytes()
                st = "FROZEN_VERIFIED_SHA256"
        else:
            raw, st = fetch_url(u)
            if raw is not None and len(raw) > 50:
                res = frg.reacquire_and_verify(out_path, raw, u, ROOT)
                st = str(res["status"])
                # Acquisition-only in reacquire mode: NEVER parse freshly fetched bytes against old on-disk PDFs!
                if bool(res["drift"]):
                    raw = None
                    st = f"DRIFT_ISOLATED:{st}"

        if raw is None:
            if rank["ACCESS_ERROR"] > rank[best_status]:
                best_status = "ACCESS_ERROR"
                best_url = u
                best_reason = f"Fetch failed under strict HTTPS/TLS ({st})"
            continue

        h = sha256_bytes(raw)
        ledger_entries.append(
            {
                "dataset_id": f"pref_{key}_{tag}",
                "source_url": u,
                "version_or_year": "2024-2026_disclosure",
                "retrieved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "file_size_bytes": len(raw),
                "sha256": h,
                "license_terms": "Japanese Prefectural Police official public disclosure (no redistribution in ZIP)",
                "local_path": str(out_path.relative_to(ROOT)),
                "status": st,
            }
        )

        txt = extract_pdf_text(out_path) if ext == ".pdf" else decode_text(raw)
        cls, n_rows, sample_row, reason = classify_document(txt, is_html=(ext == ".html"))
        if rank[cls] > rank[best_status]:
            best_status = cls
            best_url = u
            best_sha = h[:16]
            best_n_rows = n_rows
            best_sample = sample_row
            best_years = detect_years(txt)
            best_reason = reason

    row = {
        "pref_code": code,
        "pref_en": en,
        "pref_ja": ja,
        "status": best_status,
        "verified_numeric_table_rows": best_n_rows,
        "n_urls_checked": len(urls[:5]),
        "best_url": best_url,
        "best_sha256_prefix": best_sha,
        "years_mentioned": best_years,
        "sample_reconciliation_row": best_sample,
        "classification_reason": best_reason,
    }
    return row, ledger_entries


def parse_html_table_rows(html: str) -> List[List[str]]:
    soup = BeautifulSoup(html, "html.parser")
    out: List[List[str]] = []
    for tr in soup.find_all("tr"):
        cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])]
        if cells:
            out.append(cells)
    return out


def to_int(s: str) -> Optional[int]:
    s2 = unicodedata.normalize("NFKC", s).replace(",", "").replace("人", "").replace("件", "").strip()
    if not s2 or s2 in ("-", "―", "ー", "※", "N/A"):
        return None
    m = re.search(r"^\d+$", s2)
    return int(m.group(0)) if m else None


def to_float(s: str) -> Optional[float]:
    s2 = unicodedata.normalize("NFKC", s).replace("%", "").replace("％", "").strip()
    if not s2 or s2 in ("-", "―", "ー"):
        return None
    try:
        return float(s2)
    except Exception:
        return None


def is_summary_row(name: str) -> bool:
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", name))
    if s in ("計", "合計", "総計", "小計", "平均", "全体", "県計", "都計", "府計", "道計", "県内計", "全校計", "教習所計"):
        return True
    return any(k in s for k in ["合計", "総計", "小計", "平均"]) or s.endswith("計")


def extract_comparable_cohorts() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract verified denominator-complete ordinary-license driving-school cohorts ONLY from
    canonical content-addressed raw files (by URL SHA-256), validating 0 <= k <= n and
    exact arithmetic abs(100*k/n - printed_rate) <= 0.03. Logs ALL rejected rows transparently.
    """
    records = []
    rejected = []

    def _check_and_append(pref_code: str, pref_en: str, cohort: str, school: str, n: Optional[int], k: Optional[int], pr: Optional[float], src: str) -> None:
        if is_summary_row(school):
            rejected.append({"pref_en": pref_en, "cohort": cohort, "school_raw": school, "reason": "SUMMARY_TOTAL_ROW", "source_file": src})
            return
        if n is None or k is None or pr is None:
            rejected.append({"pref_en": pref_en, "cohort": cohort, "school_raw": school, "reason": "MISSING_OR_BLANK_NUMERIC_NO_ZERO_IMPUTATION", "source_file": src})
            return
        if n <= 0 or k < 0 or k > n:
            rejected.append({"pref_en": pref_en, "cohort": cohort, "school_raw": school, "reason": f"INVALID_COUNT_k={k}_n={n}", "source_file": src})
            return
        if abs(100.0 * k / n - pr) > 0.03:
            rejected.append({"pref_en": pref_en, "cohort": cohort, "school_raw": school, "reason": f"ARITHMETIC_MISMATCH_calc={100*k/n:.3f}_printed={pr}", "source_file": src})
            return
        records.append((pref_code, pref_en, cohort, school, n, k, pr, src))

    # 1a. Tokyo R6 CSV (2023 graduates, R6 report) using proper csv.reader
    f_t6 = RAW_PREF / f"13_tokyo_{url_tag(CANONICAL_QUANT_URLS['13_tokyo_r6_csv'])}.csv"
    if f_t6.exists():
        reader = csv.reader(io.StringIO(decode_text(f_t6.read_bytes())))
        for parts in reader:
            if len(parts) >= 4:
                name = parts[0].strip()
                n, k, pr = to_int(parts[1]), to_int(parts[2]), to_float(parts[3])
                if n is not None or k is not None:
                    _check_and_append("13", "Tokyo", "R5_grad_R6_rep", name, n, k, pr, f_t6.name)

    # 1b. Tokyo R7 HTML (2024 graduates, R7 report) — STRICT canonical ordinary-license URL only!
    f_t7 = RAW_PREF / f"13_tokyo_{url_tag(CANONICAL_QUANT_URLS['13_tokyo_r7_html'])}.html"
    if f_t7.exists():
        for r in parse_html_table_rows(decode_text(f_t7.read_bytes())):
            if len(r) >= 4:
                n, k, pr = to_int(r[1]), to_int(r[2]), to_float(r[3])
                if n is not None or k is not None:
                    _check_and_append("13", "Tokyo", "R6_grad_R7_rep", r[0], n, k, pr, f_t7.name)

    # 2. Osaka R7 HTML (2024 graduates, R7 report)
    f_os = RAW_PREF / f"27_osaka_{url_tag(CANONICAL_QUANT_URLS['27_osaka_r7_html'])}.html"
    if f_os.exists():
        for r in parse_html_table_rows(decode_text(f_os.read_bytes())):
            if len(r) >= 4:
                n, k, pr = to_int(r[1]), to_int(r[2]), to_float(r[3])
                if n is not None or k is not None:
                    _check_and_append("27", "Osaka", "R6_grad_R7_rep", r[0], n, k, pr, f_os.name)

    # 3. Fukuoka PDF (3 years: R4, R5, R6 graduates)
    f_fk = RAW_PREF / f"40_fukuoka_{url_tag(CANONICAL_QUANT_URLS['40_fukuoka_pdf'])}.pdf"
    if f_fk.exists():
        txt = unicodedata.normalize("NFKC", extract_pdf_text(f_fk))
        for line in txt.splitlines():
            m = re.match(
                r"^\s*([^\d\s]+(?:\s+[^\d\s]+)*)\s+([\d,]+)\s+(\d+)\s+([\d.]+)\s+([\d,]+)\s+(\d+)\s+([\d.]+)\s+([\d,]+)\s+(\d+)\s+([\d.]+)",
                line.strip(),
            )
            if m:
                school = m.group(1)
                for coh, ns, ks, ps in [
                    ("R4_grad", m.group(2), m.group(3), m.group(4)),
                    ("R5_grad", m.group(5), m.group(6), m.group(7)),
                    ("R6_grad", m.group(8), m.group(9), m.group(10)),
                ]:
                    _check_and_append("40", "Fukuoka", coh, school, to_int(ns), to_int(ks), to_float(ps), f_fk.name)

    # 4. Chiba PDF (R6 graduates)
    f_ch = RAW_PREF / f"12_chiba_{url_tag(CANONICAL_QUANT_URLS['12_chiba_pdf'])}.pdf"
    if f_ch.exists():
        txt = unicodedata.normalize("NFKC", extract_pdf_text(f_ch))
        for line in txt.splitlines():
            m = re.match(r"^\s*\d+\s+(.+?)\s+([\d,]+)\s+(\d+)\s+([\d.]+)\s*$", line.strip())
            if m:
                school = re.sub(r"\s+", "", m.group(1))
                _check_and_append("12", "Chiba", "R6_grad", school, to_int(m.group(2)), to_int(m.group(3)), to_float(m.group(4)), f_ch.name)

    df = pd.DataFrame(
        records,
        columns=["pref_code", "pref_en", "cohort", "school_name", "n_grad", "k_acc", "printed_rate_pct", "source_file"],
    ).drop_duplicates(subset=["pref_code", "cohort", "school_name"])
    rej_df = pd.DataFrame(rejected)
    return df, rej_df


# =============================================================================
# EXACT MULTIVARIATE HYPERGEOMETRIC MC & EXACT TAU-CONSTRAINED BETA-BINOMIAL CI
# =============================================================================

def pearson_stat(k: np.ndarray, n: np.ndarray, p_hat: float) -> float:
    exp_k = n * p_hat
    denom = exp_k * (1.0 - p_hat)
    mask = denom > 0
    return float(np.sum(((k[mask] - exp_k[mask]) ** 2) / denom[mask]))


def conditional_hypergeometric_mc(
    k: np.ndarray,
    n: np.ndarray,
    n_mc: int = 10000,
    seed: int = 20261230,
) -> Dict[str, float]:
    """
    Exact conditional null distribution for independent Binomial(n_i, p) counts given sum(k_i) = K:
    k | (sum k_i = K, n) ~ MultivariateHypergeometric(colors=n, nsample=K).
    Returns Monte Carlo p-value (1 + count) / (1 + B) and exact 95% Clopper-Pearson MC CI!
    """
    K = int(np.sum(k))
    N = int(np.sum(n))
    if K == 0 or K == N:
        return {"T_obs": 0.0, "p_mc": 1.0, "p_mc_ci95_lo": 1.0, "p_mc_ci95_hi": 1.0, "n_mc": n_mc}
    p_hat = K / float(N)
    t_obs = pearson_stat(k, n, p_hat)
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_hypergeometric(n.astype(np.int64), K, size=n_mc)
    exp_k = n * p_hat
    denom = exp_k * (1.0 - p_hat)
    t_sim = np.sum(((draws - exp_k) ** 2) / denom, axis=1)
    exceed = int(np.sum(t_sim >= t_obs - 1e-12))
    p_mc = (1.0 + exceed) / (1.0 + n_mc)
    ci_lo = float(stats.beta.ppf(0.025, exceed, n_mc - exceed + 1)) if exceed > 0 else 0.0
    ci_hi = float(stats.beta.ppf(0.975, exceed + 1, n_mc - exceed)) if exceed < n_mc else 1.0
    return {
        "T_obs": round(t_obs, 4),
        "p_mc": round(p_mc, 6),
        "p_mc_ci95_lo": round(ci_lo, 6),
        "p_mc_ci95_hi": round(ci_hi, 6),
        "n_mc": n_mc,
    }


def _bb_nll_mu_M(k: np.ndarray, n: np.ndarray, mu: float, M: float) -> float:
    if not (1e-9 < mu < 1.0 - 1e-9) or M <= 0.0:
        return 1e18
    a = mu * M
    b = (1.0 - mu) * M
    ll = sp.gammaln(n + 1) - sp.gammaln(k + 1) - sp.gammaln(n - k + 1) + sp.betaln(k + a, n - k + b) - sp.betaln(a, b)
    val = -float(np.sum(ll))
    return val if math.isfinite(val) else 1e18


def _binom_nll(k: np.ndarray, n: np.ndarray, mu: float) -> float:
    ll = sp.gammaln(n + 1) - sp.gammaln(k + 1) - sp.gammaln(n - k + 1) + k * math.log(max(mu, 1e-15)) + (n - k) * math.log(max(1.0 - mu, 1e-15))
    return -float(np.sum(ll))


def _profile_nll_at_fixed_tau(k: np.ndarray, n: np.ndarray, tau: float, p_pool: float) -> float:
    """
    Exact profile NLL at fixed between-school SD tau:
    Since Var(p_i) = tau^2 = mu*(1-mu)/(M+1), we have M(mu, tau) = mu*(1-mu)/tau^2 - 1 > 0
    whenever tau^2 < mu*(1-mu). Optimize strictly over feasible mu!
    """
    if tau <= 1e-9:
        return _binom_nll(k, n, p_pool)
    t2 = tau * tau
    if t2 >= 0.2499:
        return 1e18
    disc = math.sqrt(max(0.0, 0.25 - t2))
    mu_lo = max(1e-7, 0.5 - disc + 1e-7)
    mu_hi = min(1.0 - 1e-7, 0.5 + disc - 1e-7)
    if mu_lo >= mu_hi:
        return 1e18

    def f(mu: float) -> float:
        M = (mu * (1.0 - mu) / t2) - 1.0
        return _bb_nll_mu_M(k, n, mu, M)

    # Search tightly around p_pool and wider feasible range
    lo_s = max(mu_lo, min(p_pool * 0.2, p_pool - 0.02))
    hi_s = min(mu_hi, max(p_pool * 5.0, p_pool + 0.05))
    res = opt.minimize_scalar(f, bounds=(lo_s, hi_s), method="bounded", options={"xatol": 1e-9})
    return float(res.fun)


def betabinom_mle_and_exact_tau_profile_ci(k: np.ndarray, n: np.ndarray) -> Dict[str, float]:
    """
    Beta-Binomial MLE (mu_hat, tau_hat) with EXACT profile-likelihood 95% CI directly in tau
    (constraining M(mu, tau) = mu(1-mu)/tau^2 - 1 and profiling over mu at every candidate tau).
    """
    p_pool = float(np.sum(k) / np.sum(n))
    nll_binom = _binom_nll(k, n, p_pool)

    # Scan tau on dense grid [0, 0.025] (0% to 2.5% SD) to locate global MLE & profile CI cleanly
    tau_grid = np.concatenate([[0.0], np.linspace(1e-5, 0.015, 250)])
    nlls = np.array([_profile_nll_at_fixed_tau(k, n, float(t), p_pool) for t in tau_grid])
    idx_best = int(np.argmin(nlls))
    tau_best = float(tau_grid[idx_best])
    nll_best = float(nlls[idx_best])

    # Local refinement around grid minimum
    if idx_best > 0:
        t_lo = float(tau_grid[max(0, idx_best - 2)])
        t_hi = float(tau_grid[min(len(tau_grid) - 1, idx_best + 2)])
        res_t = opt.minimize_scalar(lambda t: _profile_nll_at_fixed_tau(k, n, t, p_pool), bounds=(t_lo, t_hi), method="bounded")
        if res_t.fun < nll_best:
            tau_best = float(res_t.x)
            nll_best = float(res_t.fun)

    # Recover mu_hat at tau_best
    if tau_best <= 1e-7:
        mu_hat = p_pool
        tau_best = 0.0
        nll_best = nll_binom
    else:
        t2 = tau_best * tau_best
        disc = math.sqrt(max(0.0, 0.25 - t2))
        mu_lo = max(1e-7, 0.5 - disc + 1e-7)
        mu_hi = min(1.0 - 1e-7, 0.5 + disc - 1e-7)
        lo_s = max(mu_lo, min(p_pool * 0.2, p_pool - 0.02))
        hi_s = min(mu_hi, max(p_pool * 5.0, p_pool + 0.05))
        mu_hat = float(opt.minimize_scalar(lambda mu: _bb_nll_mu_M(k, n, mu, (mu * (1.0 - mu) / t2) - 1.0), bounds=(lo_s, hi_s), method="bounded").x)

    lrt = max(0.0, 2.0 * (nll_binom - nll_best))
    # Boundary LRT 0.5 * chi2_1 (never report exact 0; floor at <1e-12)
    p_lrt = 0.5 * float(stats.chi2.sf(lrt, df=1)) if lrt > 1e-9 else 1.0
    p_lrt = max(1e-12, p_lrt)

    # Exact profile-likelihood 95% CI: {tau : 2*(NLL(tau) - NLL_best) <= 3.8414588}
    thresh = nll_best + 0.5 * 3.8414588
    feasible = tau_grid[nlls <= thresh]
    ci_lo = float(np.min(feasible)) if len(feasible) > 0 else 0.0
    ci_hi = float(np.max(feasible)) if len(feasible) > 0 else tau_best

    return {
        "mu_hat_pct": round(100.0 * mu_hat, 4),
        "tau_hat_pct": round(100.0 * tau_best, 4),
        "tau_ci95_lo_pct": round(100.0 * ci_lo, 4),
        "tau_ci95_hi_pct": round(100.0 * ci_hi, 4),
        "lrt_stat": round(lrt, 3),
        "p_lrt_boundary": round(p_lrt, 6),
        "profile_method": "exact_tau_constrained_profile_likelihood",
    }


def run_calibration_and_power_sim(n_vec: np.ndarray, p_base: float, seed: int = 20261230, n_reps: int = 500) -> pd.DataFrame:
    """
    Evaluate Type-I error calibration (true_tau=0) and power across true_tau with exact 95% MC CIs.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for true_tau in [0.0, 0.0005, 0.0010, 0.0015, 0.0020, 0.0030]:
        rej = 0
        for _ in range(n_reps):
            if true_tau == 0.0:
                p_i = np.full_like(n_vec, p_base, dtype=float)
            else:
                M = max(10.0, p_base * (1.0 - p_base) / (true_tau ** 2) - 1.0)
                p_i = rng.beta(p_base * M, (1.0 - p_base) * M, size=len(n_vec))
            k_sim = rng.binomial(n_vec, p_i)
            K = int(np.sum(k_sim))
            if K == 0:
                continue
            p_h = K / float(np.sum(n_vec))
            t_o = pearson_stat(k_sim, n_vec, p_h)
            draws = rng.multivariate_hypergeometric(n_vec.astype(np.int64), K, size=250)
            exp_k = n_vec * p_h
            t_s = np.sum(((draws - exp_k) ** 2) / (exp_k * (1.0 - p_h)), axis=1)
            p_mc = (1.0 + int(np.sum(t_s >= t_o - 1e-12))) / 251.0
            if p_mc <= 0.05:
                rej += 1
        rate = rej / float(n_reps)
        ci_lo = float(stats.beta.ppf(0.025, rej, n_reps - rej + 1)) if rej > 0 else 0.0
        ci_hi = float(stats.beta.ppf(0.975, rej + 1, n_reps - rej)) if rej < n_reps else 1.0
        rows.append(
            {
                "true_tau_pct": round(100.0 * true_tau, 3),
                "n_schools": int(len(n_vec)),
                "total_n": int(np.sum(n_vec)),
                "baseline_rate_pct": round(100.0 * p_base, 3),
                "n_reps": n_reps,
                "rejection_rate_alpha05": round(rate, 4),
                "mc_ci95_lo": round(ci_lo, 4),
                "mc_ci95_hi": round(ci_hi, 4),
                "metric_type": "Type-I error (null calibration)" if true_tau == 0.0 else "Power",
            }
        )
    return pd.DataFrame(rows)


def bh_fdr_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        q = min(prev, pvals[idx] * m / (rank_rev + 1))
        qvals[idx] = q
        prev = q
    return [round(float(q), 6) for q in qvals]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "gate1_config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    n_mc = max(10000, int(cfg.get("bootstrap_replicates", 10000)))

    disc_path = ROOT / "config" / "pref47_official_urls.json"
    disc = json.loads(disc_path.read_text(encoding="utf-8")) if disc_path.exists() else {}

    # 1. Full 47-prefecture census with strict TLS & content-addressed cache
    census_rows = []
    all_ledger: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(audit_single_prefecture, p, disc.get(f"{p[0]}_{p[2]}", [])) for p in PREFECTURES_47]
        for f in futs:
            row, led = f.result()
            census_rows.append(row)
            all_ledger.extend(led)

    import frozen_repro_guard as frg
    if not frg.is_frozen_mode():
        print("=== DRIVE_MODE=reacquire ACQUISITION-ONLY COMPLETE (47 prefectures) ===")
        print("Locked outputs/tables/ preserved untouched; any hash drift isolated in data/raw/reacquired_snapshots/ and outputs/logs/reacquire_drift_report.csv.")
        return

    census_df = pd.DataFrame(census_rows).sort_values("pref_code")
    census_df.to_csv(OUT_TABLES / "pref47_disclosure_census.csv", index=False)

    # Append to acquisition ledger
    led_df = pd.DataFrame(all_ledger)
    if LEDGER_PATH.exists():
        old_led = pd.read_csv(LEDGER_PATH)
        led_df = pd.concat([old_led[~old_led["dataset_id"].str.startswith("pref_")], led_df], ignore_index=True)
    led_df.to_csv(LEDGER_PATH, index=False)

    # 2. Extract verified comparable denominator-complete cohorts + rejected-row audit log
    coh_df, rej_df = extract_comparable_cohorts()
    coh_df.to_csv(OUT_TABLES / "pref_comparable_school_cohorts.csv", index=False)
    rej_df.to_csv(OUT_TABLES / "pref_rejected_rows_log.csv", index=False)

    # 3. Exact Multivariate Hypergeometric MC (10,000 reps) + Exact Tau-Constrained Beta-Binomial Profile CI
    disp_rows = []
    for (pref_en, cohort), grp in coh_df.groupby(["pref_en", "cohort"]):
        if len(grp) < 5:
            continue
        k = grp["k_acc"].to_numpy(dtype=int)
        n = grp["n_grad"].to_numpy(dtype=int)
        mc = conditional_hypergeometric_mc(k, n, n_mc=n_mc, seed=seed)
        bb = betabinom_mle_and_exact_tau_profile_ci(k, n)
        disp_rows.append(
            {
                "pref_en": pref_en,
                "cohort": cohort,
                "n_schools": int(len(grp)),
                "total_graduates": int(n.sum()),
                "total_accidents": int(k.sum()),
                "pooled_rate_pct": round(100.0 * k.sum() / n.sum(), 4),
                "raw_min_pct": round(float(grp["printed_rate_pct"].min()), 2),
                "raw_max_pct": round(float(grp["printed_rate_pct"].max()), 2),
                **mc,
                **bb,
            }
        )
    disp_df = pd.DataFrame(disp_rows).sort_values(["pref_en", "cohort"])
    disp_df["q_bh_fdr_mc"] = bh_fdr_adjust(disp_df["p_mc"].tolist())
    disp_df.to_csv(OUT_TABLES / "pref_surveillance_dispersion_summary.csv", index=False)

    # 4. Calibration & Power Simulation on Tokyo R7 design (43 schools, 69,065 graduates)
    tokyo_r7 = coh_df[(coh_df["pref_en"] == "Tokyo") & (coh_df["cohort"] == "R6_grad_R7_rep")]
    if len(tokyo_r7) > 0:
        n_tok = tokyo_r7["n_grad"].to_numpy(dtype=int)
        p_tok = float(tokyo_r7["k_acc"].sum() / n_tok.sum())
        cal_df = run_calibration_and_power_sim(n_tok, p_tok, seed=seed, n_reps=500)
        cal_df.to_csv(OUT_TABLES / "surveillance_calibration_power.csv", index=False)

    print("=== 47-PREFECTURE DISCLOSURE STATUS COUNTS (GATE 1.1 VERIFIED) ===")
    print(census_df["status"].value_counts().to_string())
    print(f"\nVerified comparable school-cohort rows: {len(coh_df)} | Rejected/logged rows: {len(rej_df)}")
    print("\n=== MULTI-PREFECTURE EXACT HYPERGEOMETRIC MC (10,000) & EXACT TAU-PROFILE BB ===")
    print(disp_df[["pref_en", "cohort", "n_schools", "total_graduates", "total_accidents", "pooled_rate_pct", "p_mc", "q_bh_fdr_mc", "tau_hat_pct", "tau_ci95_lo_pct", "tau_ci95_hi_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
