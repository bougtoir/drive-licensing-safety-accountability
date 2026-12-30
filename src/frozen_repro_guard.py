#!/usr/bin/env python3
"""
DRIVE Gate 2.2 — Fail-Closed Frozen Raw Reproduction Guard & Explicit REACQUIRE Handler.

Modes (via DRIVE_MODE env var):
- frozen (DEFAULT):
    * Validates all `analysis_required` raw inputs against immutable `config/frozen_raw_manifest.csv`
      (exact byte size & SHA-256) BEFORE any numerical output is written.
    * Forbids ALL live network requests (raises FrozenNetworkBlockedError).
    * Preserves historically observed acquisition errors (e.g., Yamagata strict-TLS error) from
      `config/pref47_frozen_status.json` without attempting live fetches.
- reacquire (EXPLICIT OPT-IN: DRIVE_MODE=reacquire):
    * Permits live fetches; if a reacquired file's SHA-256 differs from the locked manifest,
      saves the changed snapshot separately under `data/raw/reacquired_snapshots/`, logs the
      mismatch to `outputs/logs/reacquire_drift_report.csv`, and NEVER silently overwrites
      the frozen baseline.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "frozen_raw_manifest.csv"
PREF47_FROZEN_STATUS_PATH = ROOT / "config" / "pref47_frozen_status.json"
DELIV_LEDGER_PATH = ROOT / "deliverables" / "raw_acquisition_ledger_sanitized.csv"


class FrozenManifestError(RuntimeError):
    """Raised when a required frozen raw input is missing or fails exact size/SHA-256 verification."""


class FrozenNetworkBlockedError(RuntimeError):
    """Raised when code attempts a live network call while DRIVE_MODE=frozen."""


VALID_MODES = ("frozen", "reacquire")


def get_mode() -> str:
    mode = os.environ.get("DRIVE_MODE", "frozen").strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(
            f"Invalid DRIVE_MODE={mode!r}. Allowed values are: {VALID_MODES}."
        )
    return mode


def is_frozen_mode() -> bool:
    return get_mode() == "frozen"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def guard_network_access(url: str) -> None:
    if is_frozen_mode():
        raise FrozenNetworkBlockedError(
            f"Live network access blocked in DRIVE_MODE=frozen for URL: {url}. "
            "Set DRIVE_MODE=reacquire explicitly to fetch from remote sources."
        )


def load_manifest(root: Path = ROOT) -> Dict[str, Dict[str, str]]:
    mpath = root / "config" / "frozen_raw_manifest.csv"
    if not mpath.exists():
        raise FrozenManifestError(f"Frozen manifest missing: {mpath}")
    out: Dict[str, Dict[str, str]] = {}
    with open(mpath, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["relative_path"]] = row
    return out


def verify_single_file(path: Path, root: Path = ROOT) -> Dict[str, str]:
    manifest = load_manifest(root)
    rel = Path(os.path.relpath(path, root)).as_posix()
    if rel not in manifest:
        raise FrozenManifestError(f"File not registered in frozen manifest: {rel}")
    row = manifest[rel]
    if not path.exists():
        raise FrozenManifestError(f"Missing frozen raw file: {rel} (expected sha256={row['sha256']})")
    actual_bytes = path.stat().st_size
    exp_bytes = int(row["bytes"])
    if actual_bytes != exp_bytes:
        raise FrozenManifestError(
            f"Size mismatch for {rel}: actual={actual_bytes} != expected={exp_bytes}"
        )
    actual_sha = sha256_file(path)
    if actual_sha != row["sha256"]:
        raise FrozenManifestError(
            f"SHA-256 mismatch for {rel}: actual={actual_sha} != expected={row['sha256']}"
        )
    return row


def verify_frozen_manifest(root: Path = ROOT, categories: Tuple[str, ...] = ("analysis_required",)) -> Dict[str, int]:
    """Fail-closed preflight: verify every required frozen file BEFORE any numerical output is modified."""
    manifest = load_manifest(root)
    checked = 0
    errors: List[str] = []
    for rel, row in manifest.items():
        if row["category"] not in categories:
            continue
        p = root / rel
        if not p.exists():
            errors.append(f"MISSING: {rel}")
            continue
        actual_bytes = p.stat().st_size
        exp_bytes = int(row["bytes"])
        if actual_bytes != exp_bytes:
            errors.append(f"SIZE_MISMATCH: {rel} (actual={actual_bytes}, expected={exp_bytes})")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != row["sha256"]:
            errors.append(f"SHA256_MISMATCH: {rel} (actual={actual_sha[:12]}, expected={row['sha256'][:12]})")
            continue
        checked += 1
    if errors:
        raise FrozenManifestError(
            f"Frozen raw manifest preflight FAILED ({len(errors)} error(s)):\n  - " + "\n  - ".join(errors[:20])
        )
    return {"checked": checked, "errors": 0}


def get_frozen_pref47_status(url: str, root: Path = ROOT) -> Optional[str]:
    spath = root / "config" / "pref47_frozen_status.json"
    if not spath.exists():
        return None
    data = json.loads(spath.read_text(encoding="utf-8"))
    return data.get(url)


def reacquire_and_verify(
    dest: Path,
    new_bytes: bytes,
    source_url: str,
    root: Path = ROOT,
) -> Dict[str, object]:
    """
    Unified fail-closed reacquisition handler for DRIVE_MODE=reacquire.
    ALWAYS checks new_bytes against immutable config/frozen_raw_manifest.csv FIRST,
    even when `dest` is absent on disk:
      - absent + exact manifest SHA-256 & byte-size match -> atomic install via tmp + os.replace.
      - present + exact match -> baseline already matches, no overwrite.
      - absent or present + hash mismatch (or unregistered) -> isolate under
        data/raw/reacquired_snapshots/<ts>_<name>, log drift, NEVER write/overwrite `dest`.
    """
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    new_size = len(new_bytes)
    rel = Path(os.path.relpath(dest, root)).as_posix()
    manifest = load_manifest(root)
    exp_row = manifest.get(rel)

    if exp_row and exp_row["sha256"] == new_sha and int(exp_row["bytes"]) == new_size:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
            tmp.write_bytes(new_bytes)
            os.replace(tmp, dest)
            return {
                "status": "REACQUIRED_INSTALLED_EXACT_MATCH",
                "sha256": new_sha,
                "installed": True,
                "drift": False,
            }
        return {
            "status": "REACQUIRED_MATCHES_BASELINE",
            "sha256": new_sha,
            "installed": False,
            "drift": False,
        }

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snap_dir = root / "data" / "raw" / "reacquired_snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_path = snap_dir / f"{ts}_{dest.name}"
    snap_path.write_bytes(new_bytes)

    drift_log = root / "outputs" / "logs" / "reacquire_drift_report.csv"
    drift_log.parent.mkdir(parents=True, exist_ok=True)
    exists = drift_log.exists()
    with open(drift_log, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["timestamp_utc", "relative_path", "source_url", "expected_sha256", "reacquired_sha256", "snapshot_path", "baseline_preserved"],
        )
        if not exists:
            w.writeheader()
        w.writerow(
            {
                "timestamp_utc": ts,
                "relative_path": rel,
                "source_url": source_url,
                "expected_sha256": exp_row["sha256"] if exp_row else "UNREGISTERED",
                "reacquired_sha256": new_sha,
                "snapshot_path": Path(os.path.relpath(snap_path, root)).as_posix(),
                "baseline_preserved": True,
            }
        )
    return {
        "status": "REACQUIRE_HASH_MISMATCH_SAVED_SEPARATELY",
        "sha256": new_sha,
        "expected_sha256": exp_row["sha256"] if exp_row else "UNREGISTERED",
        "snapshot_path": Path(os.path.relpath(snap_path, root)).as_posix(),
        "installed": False,
        "drift": True,
    }


def handle_reacquire_bytes(
    dest: Path,
    new_bytes: bytes,
    source_url: str,
    root: Path = ROOT,
) -> Dict[str, object]:
    """Backward-compatible alias for reacquire_and_verify()."""
    return reacquire_and_verify(dest, new_bytes, source_url, root)


def _active_pref47_relpaths(root: Path = ROOT) -> Dict[str, str]:
    """Return {relative_path: source_url} for every active URL in config/pref47_official_urls.json."""
    out: Dict[str, str] = {}
    p = root / "config" / "pref47_official_urls.json"
    if not p.exists():
        return out
    pdata = json.loads(p.read_text(encoding="utf-8"))
    for key_s, urls_list in pdata.items():
        code_i, pref_en = key_s.split("_", 1)
        code_i = int(code_i)
        for u in urls_list:
            tag = hashlib.sha256(u.encode("utf-8")).hexdigest()[:10]
            ext = ".pdf" if ".pdf" in u.lower() else (".csv" if ".csv" in u.lower() else ".html")
            rel = f"data/raw/prefectures/{code_i:02d}_{pref_en.lower()}_{tag}{ext}"
            out[rel] = u
    return out


def _classify_raw_file(rel: str, active_pref_map: Optional[Dict[str, str]] = None) -> Tuple[str, bool, str]:
    """Return (category, public_stage_allowed, default_license)."""
    if rel.startswith("data/raw/npa_accidents/") or rel.startswith("data/raw/npa_licenses/"):
        return "analysis_required", False, "Japan Public Data License (PDL 1.0); not redistributed in ZIP"
    if rel.startswith("data/raw/commonroad/"):
        return "analysis_required", False, "BSD-3-Clause (CommonRoad 2020a commit 110e651b); not redistributed in ZIP"
    if rel.startswith("data/raw/prefectures/"):
        if active_pref_map is None or rel in active_pref_map:
            return "analysis_required", False, "Japanese Prefectural Police official public disclosure; not redistributed in ZIP"
        return "legacy_raw_cache", False, "Superseded prefectural cache file (not referenced by active pref47_official_urls.json)"
    if "orcid_" in rel:
        return "personal_orcid_cache", False, "Personal ORCID Public API cache; NEVER ship in public-stage tree"
    if rel.startswith("data/raw/policies/"):
        return "ancillary_policy_cache", False, "Publisher policy reference cache; not required for numerical replay"
    if rel.startswith("data/raw/regulatory/"):
        return "ancillary_regulatory_cache", False, "Official statutory/regulatory reference text; not required for numerical replay"
    if rel.startswith("data/raw/literature/"):
        return "ancillary_literature_cache", False, "Bibliographic metadata cache; not required for numerical replay"
    return "legacy_raw_cache", False, "Legacy acquisition cache; not required for active Gate 2.2 replay"


def init_frozen_manifest(root: Path = ROOT) -> None:
    """One-time initialization of immutable config/frozen_raw_manifest.csv and sanitized ledger from true acquisition records."""
    raw_dir = root / "data" / "raw"
    orig_ledger_path = raw_dir / "acquisition_ledger.csv"
    orig_map: Dict[str, Dict[str, str]] = {}
    if orig_ledger_path.exists():
        with open(orig_ledger_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                lp = (row.get("local_path") or "").strip().replace("\\", "/")
                if lp and lp not in orig_map:
                    # Keep the EARLIEST true retrieval record (never overwrite with later CACHED_VERIFIED re-runs)
                    orig_map[lp] = row

    # Also recover CommonRoad URLs from gate1_r157_commonroad_benchmark.py constants if not in orig_ledger
    cr_urls = {
        "data/raw/commonroad/DEU_A9-1_1_T-1.xml": "https://gitlab.lrz.de/tum-cps/commonroad-scenarios/-/raw/110e651b/scenarios/recorded/NGSIM/US101/USA_US101-1_1_T-1.xml",
    }
    try:
        sys.path.insert(0, str(root / "src"))
        import gate1_r157_commonroad_benchmark as bm
        for fname, u in bm.COMMONROAD_URLS.items():
            cr_urls[f"data/raw/commonroad/{fname}"] = u
    except Exception:
        pass

    active_pref_map = _active_pref47_relpaths(root)
    rows: List[Dict[str, object]] = []
    for p in sorted(raw_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        if rel == "data/raw/acquisition_ledger.csv" or rel.startswith("data/raw/reacquired_snapshots/"):
            continue
        cat, pub_ok, default_lic = _classify_raw_file(rel, active_pref_map)
        orig = orig_map.get(rel, {})
        source_url = (orig.get("source_url") or active_pref_map.get(rel) or cr_urls.get(rel) or "UNKNOWN").strip()
        if rel == "data/raw/prefectures/27_osaka_0544ca699a.html" and source_url == "UNKNOWN":
            source_url = "UNRESOLVED_LEGACY_PREF_URL (tag 0544ca699a not in active pref47_official_urls.json; cached HTML og:url=https://www.police.pref.osaka.lg.jp/index.html)"
        retrieved_utc = (orig.get("retrieved_utc") or "UNKNOWN").strip()
        ver = (orig.get("year_or_version") or orig.get("version_or_year") or "UNKNOWN").strip()
        if rel.startswith("data/raw/commonroad/"):
            ver = "110e651b"
        lic = (orig.get("license_terms") or default_lic).strip()
        obs_status = (orig.get("status") or "FROZEN_LOCAL_PRESENT").strip()
        did = (orig.get("dataset_id") or p.stem).strip()
        rows.append(
            {
                "relative_path": rel,
                "category": cat,
                "dataset_id": did,
                "source_url": source_url,
                "year_or_version": ver,
                "retrieved_utc": retrieved_utc,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "license_terms": lic,
                "observed_status": obs_status,
                "public_stage_allowed": pub_ok,
            }
        )

    # Record frozen observed acquisition errors from pref47_disclosure_census.csv AND any uncached URLs in pref47_official_urls.json
    pref_err_map: Dict[str, str] = {}
    census_path = root / "outputs" / "tables" / "pref47_disclosure_census.csv"
    if census_path.exists():
        cdf = pd.read_csv(census_path)
        for _, r in cdf.iterrows():
            st = str(r.get("status", ""))
            reason = str(r.get("classification_reason", ""))
            url = str(r.get("best_url", "")).strip()
            if st == "ACCESS_ERROR" and url.startswith("https://"):
                import re as _re
                m = _re.search(r"(ERR:[A-Za-z0-9_]+)", reason)
                err_code = m.group(1) if m else "ERR:FROZEN_ACCESS_ERROR"
                pref_err_map[url] = err_code
                rows.append(
                    {
                        "relative_path": f"OBSERVED_ERROR::{int(r['pref_code']):02d}_{str(r['pref_en']).lower()}",
                        "category": "observed_acquisition_error",
                        "dataset_id": f"pref_{int(r['pref_code']):02d}_{str(r['pref_en']).lower()}",
                        "source_url": url,
                        "year_or_version": "2024-2026_disclosure",
                        "retrieved_utc": "UNKNOWN",
                        "bytes": 0,
                        "sha256": "",
                        "license_terms": "Japanese Prefectural Police official public disclosure; access failed under strict HTTPS/TLS",
                        "observed_status": err_code,
                        "public_stage_allowed": False,
                    }
                )
    pref_urls_path = root / "config" / "pref47_official_urls.json"
    if pref_urls_path.exists():
        pdata = json.loads(pref_urls_path.read_text(encoding="utf-8"))
        for key_s, urls_list in pdata.items():
            code_i, pref_en = key_s.split("_", 1)
            code_i = int(code_i)
            for u in urls_list:
                tag = hashlib.sha256(u.encode("utf-8")).hexdigest()[:10]
                ext = ".pdf" if ".pdf" in u.lower() else (".csv" if ".csv" in u.lower() else ".html")
                cache_p = root / "data" / "raw" / "prefectures" / f"{code_i:02d}_{pref_en.lower()}_{tag}{ext}"
                if not cache_p.exists() or cache_p.stat().st_size <= 80:
                    if u not in pref_err_map:
                        pref_err_map[u] = "ERR:FROZEN_UNCACHED_ACQUISITION_ERROR"
                        rows.append(
                            {
                                "relative_path": f"OBSERVED_ERROR::{code_i:02d}_{pref_en.lower()}_{tag}",
                                "category": "observed_acquisition_error",
                                "dataset_id": f"pref_{code_i:02d}_{pref_en.lower()}_{tag}",
                                "source_url": u,
                                "year_or_version": "2024-2026_disclosure",
                                "retrieved_utc": "UNKNOWN",
                                "bytes": 0,
                                "sha256": "",
                                "license_terms": "Japanese Prefectural Police official public disclosure; secondary URL uncached/failed",
                                "observed_status": "ERR:FROZEN_UNCACHED_ACQUISITION_ERROR",
                                "public_stage_allowed": False,
                            }
                        )

    df = pd.DataFrame(rows)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST_PATH, index=False)
    PREF47_FROZEN_STATUS_PATH.write_text(json.dumps(pref_err_map, indent=2, sort_keys=True), encoding="utf-8")

    # Export sanitized public-safe acquisition ledger (EXCLUDING personal_orcid_cache rows!)
    sanitized = df[df["category"] != "personal_orcid_cache"].copy()
    sanitized.to_csv(DELIV_LEDGER_PATH, index=False)

    cat_counts = df["category"].value_counts().to_dict()
    print(f"Initialized frozen manifest: {len(df)} entries -> {cat_counts}")
    print(f"Frozen pref47 error statuses preserved: {len(pref_err_map)} URLs")
    print(f"Exported sanitized ledger (excluding personal/ORCID caches): {len(sanitized)} entries")


if __name__ == "__main__":
    if "--init-manifest" in sys.argv:
        init_frozen_manifest()
    else:
        res = verify_frozen_manifest()
        print(f"FROZEN_PREFLIGHT_OK: verified {res['checked']} analysis_required raw files (0 errors)")
