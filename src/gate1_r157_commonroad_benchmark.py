#!/usr/bin/env python3
"""
DRIVE Gate 1.1 — Reproducible Common Human/ADS Safety Benchmark Demonstration:
  Part 1: UN R157 Rev.1 Annex 4 Appendix 3 Clause-Traceable Kinematic Scenarios
          (Cut-In, Cut-Out, Lead-Decel) + Matched Dry/Wet Friction Isolation Pair
          (identical 24 Cut-In scenarios at mu=0.85 vs mu=0.45) + Custom Non-ALKS
          Urban Pedestrian Extension + Pre-Registered Held-Out Wet-Friction Family.
          Includes 100% dt vs dt/2 convergence verification and physical-avoidability
          (zero-delay max-friction) tagging.
  Part 2: Official CommonRoad 2020a XML Lanelet-Following Closed-Loop Replay
          pinned to immutable GitHub commit 110e651b88a6f18e56eb536b867dcbd94e9baa25:
          - Parses lanelet leftBound/rightBound polygons, centerlines, and successor graph;
          - Parses dynamicObstacle initialState + trajectory + staticObstacle shapes;
          - Uses exact Separating Axis Theorem (SAT) oriented-rectangle collision checks
            (ego 4.5m x 1.8m vs obstacle length/width/orientation);
          - Verifies road/lanelet membership and goalState arrival;
          - Flags unsupported/incomplete scenes explicitly as UNKNOWN (no fake 999m default).

Strictly separates exact fixed-corpus descriptive metrics from IID inferential bounds,
and explicitly labels stylized response-variability proxy as NON-EMPIRICAL (not human data).
"""

from __future__ import annotations

import hashlib
import math
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW_CR = ROOT / "data" / "raw" / "commonroad"
OUT_TABLES = ROOT / "outputs" / "tables"

RAW_CR.mkdir(parents=True, exist_ok=True)
OUT_TABLES.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "DRIVE-Research-Gate1.1/1.0 (Academic Non-Commercial)"}
COMMONROAD_COMMIT = "110e651b88a6f18e56eb536b867dcbd94e9baa25"
CR_RAW_BASE = f"https://raw.githubusercontent.com/CommonRoad/commonroad-io/{COMMONROAD_COMMIT}"

COMMONROAD_URLS = {
    "LICENSE.txt": f"{CR_RAW_BASE}/LICENSE.txt",
    "ZAM_Tutorial-1_1_T-1.xml": f"{CR_RAW_BASE}/tests/test_scenarios/ZAM_Tutorial-1_1_T-1.xml",
    "ARG_Carcarana-4_5_T-1.xml": f"{CR_RAW_BASE}/tests/test_scenarios/xml/2020a/ARG_Carcarana-4_5_T-1.xml",
    "DEU_Starnberg-1_1_T-1.xml": f"{CR_RAW_BASE}/tests/test_scenarios/xml/2020a/DEU_Starnberg-1_1_T-1.xml",
    "FRA_Anglet-1_1_T-1.xml": f"{CR_RAW_BASE}/tests/test_scenarios/xml/2020a/FRA_Anglet-1_1_T-1.xml",
    "USA_Lanker-1_1_T-1.xml": f"{CR_RAW_BASE}/tests/test_scenarios/xml/2020a/USA_Lanker-1_1_T-1.xml",
    "USA_Peach-4_8_T-1.xml": f"{CR_RAW_BASE}/tests/test_scenarios/xml/2020a/USA_Peach-4_8_T-1.xml",
    "USA_US101-4_1_T-1.xml": f"{CR_RAW_BASE}/tests/test_scenarios/xml/2020a/USA_US101-4_1_T-1.xml",
}


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    role: str
    reaction_delay_s: float
    max_decel_mps2: float
    ttc_trigger_s: float
    proactive_lat_detect: bool
    variability_sigma: float


POLICIES: List[PolicySpec] = [
    PolicySpec("REF_CONS", "Versioned conservative reference b_{v,r}", 0.35, 6.0, 2.6, True, 0.0),
    PolicySpec("REF_DEGRADED", "Degraded/occluded reference b_{v',r}", 1.15, 5.0, 1.5, False, 0.0),
    PolicySpec("CAND_SAFE", "High-margin adaptive candidate", 0.22, 6.5, 3.0, True, 0.0),
    PolicySpec("STYLIZED_VAR", "Stylized response-variability proxy (NOT empirical human)", 0.65, 7.2, 2.2, False, 0.45),
]
PHYSICS_ORACLE = PolicySpec("ORACLE_ZERO_DELAY", "Zero-delay max-friction physical avoidability bound", 0.0, 9.81, 100.0, True, 0.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def acquire_commonroad_files() -> List[Dict[str, object]]:
    import frozen_repro_guard as frg

    rows = []
    for fname, url in COMMONROAD_URLS.items():
        dest = RAW_CR / fname
        if frg.is_frozen_mode():
            row_m = frg.verify_single_file(dest, ROOT)
            status = "FROZEN_VERIFIED_SHA256"
            rows.append(
                {
                    "file": fname,
                    "url": url,
                    "pinned_commit": COMMONROAD_COMMIT,
                    "bytes": dest.stat().st_size,
                    "sha256": row_m["sha256"],
                    "status": status,
                }
            )
        else:
            status = "REACQUIRE_FAILED"
            try:
                req = urllib.request.Request(url, headers=HEADERS)
                with urllib.request.urlopen(req, timeout=25) as r:
                    data = r.read()
                res = frg.reacquire_and_verify(dest, data, url, ROOT)
                status = str(res["status"])
            except Exception as exc:
                status = f"ERR:{type(exc).__name__}"
            if dest.exists() and dest.stat().st_size > 50:
                rows.append(
                    {
                        "file": fname,
                        "url": url,
                        "pinned_commit": COMMONROAD_COMMIT,
                        "bytes": dest.stat().st_size,
                        "sha256": sha256_file(dest),
                        "status": status,
                    }
                )
    return rows


# =============================================================================
# PART 1: UN R157 REV.1 + MATCHED DRY/WET ISOLATION + HELD-OUT KINEMATICS
# =============================================================================

def build_r157_scenarios() -> List[Dict[str, object]]:
    scenarios: List[Dict[str, object]] = []
    sid = 0

    # Family A: UN R157 Rev.1 Annex 4 App 3 — Cut-In (Dry, mu=0.85)
    for v_ego in [16.7, 22.2, 27.8, 33.3]:
        for dv in [4.0, 8.0]:
            for d0 in [14.0, 22.0, 32.0]:
                sid += 1
                scenarios.append(
                    {
                        "scenario_id": f"R157_CUTIN_DRY_{sid:03d}",
                        "family": "R157_CutIn",
                        "clause_source": "UN R157 Rev.1 Annex 4 App 3 (Cut-In)",
                        "odd_scope": "Highway_Dry_ALKS",
                        "split": "primary_corpus",
                        "matched_pair_group": f"PAIR_CUTIN_{v_ego}_{dv}_{d0}",
                        "v_ego_mps": v_ego,
                        "v_target_mps": max(5.0, v_ego - dv),
                        "a_target_mps2": 0.0,
                        "d0_m": d0,
                        "t_intrusion_s": 0.8,
                        "mu_friction": 0.85,
                    }
                )

    # Family A-WET: EXACT MATCHED Wet-Friction Isolation (identical 24 Cut-In scenarios, ONLY mu: 0.85 -> 0.45!)
    for v_ego in [16.7, 22.2, 27.8, 33.3]:
        for dv in [4.0, 8.0]:
            for d0 in [14.0, 22.0, 32.0]:
                sid += 1
                scenarios.append(
                    {
                        "scenario_id": f"R157_CUTIN_WET_MATCHED_{sid:03d}",
                        "family": "R157_CutIn_MatchedWet",
                        "clause_source": "UN R157 Cut-In Matched Friction Isolation (mu=0.45 only)",
                        "odd_scope": "Highway_Wet_Matched",
                        "split": "matched_wet_isolated",
                        "matched_pair_group": f"PAIR_CUTIN_{v_ego}_{dv}_{d0}",
                        "v_ego_mps": v_ego,
                        "v_target_mps": max(5.0, v_ego - dv),
                        "a_target_mps2": 0.0,
                        "d0_m": d0,
                        "t_intrusion_s": 0.8,
                        "mu_friction": 0.45,
                    }
                )

    # Family B: UN R157 Rev.1 Annex 4 App 3 — Cut-Out
    for v_ego in [16.7, 22.2, 27.8]:
        for v_tgt in [0.0, 5.5]:
            for d0 in [30.0, 48.0]:
                sid += 1
                scenarios.append(
                    {
                        "scenario_id": f"R157_CUTOUT_{sid:03d}",
                        "family": "R157_CutOut",
                        "clause_source": "UN R157 Rev.1 Annex 4 App 3 (Cut-Out)",
                        "odd_scope": "Highway_Dry_ALKS",
                        "split": "primary_corpus",
                        "matched_pair_group": "",
                        "v_ego_mps": v_ego,
                        "v_target_mps": v_tgt,
                        "a_target_mps2": 0.0,
                        "d0_m": d0,
                        "t_intrusion_s": 0.5,
                        "mu_friction": 0.85,
                    }
                )

    # Family C: UN R157 Rev.1 Annex 4 App 3 — Lead Deceleration
    for v_ego in [16.7, 22.2, 27.8, 33.3]:
        for a_lead in [-4.0, -6.0, -8.0]:
            sid += 1
            scenarios.append(
                {
                    "scenario_id": f"R157_LEADBRAKE_{sid:03d}",
                    "family": "R157_LeadBrake",
                    "clause_source": "UN R157 Rev.1 Annex 4 App 3 (Decelerating Lead)",
                    "odd_scope": "Highway_Dry_ALKS",
                    "split": "primary_corpus",
                    "matched_pair_group": "",
                    "v_ego_mps": v_ego,
                    "v_target_mps": v_ego,
                    "a_target_mps2": a_lead,
                    "d0_m": v_ego * 1.6,
                    "t_intrusion_s": 0.0,
                    "mu_friction": 0.85,
                }
            )

    # Family D: Custom Non-ALKS Urban Pedestrian Crossing (explicitly outside UN R157 ALKS!)
    for v_ego in [8.3, 11.1, 13.9]:
        for d0 in [14.0, 20.0, 28.0, 36.0]:
            sid += 1
            scenarios.append(
                {
                    "scenario_id": f"EXT_URBAN_PED_{sid:03d}",
                    "family": "EXT_Urban_PedCross",
                    "clause_source": "Custom Non-ALKS Extension (outside UN R157 scope)",
                    "odd_scope": "Urban_Dry_NonALKS",
                    "split": "primary_corpus",
                    "matched_pair_group": "",
                    "v_ego_mps": v_ego,
                    "v_target_mps": 0.0,
                    "a_target_mps2": 0.0,
                    "d0_m": d0,
                    "t_intrusion_s": 0.6,
                    "mu_friction": 0.80,
                }
            )

    # Family E: Pre-Registered Held-Out Harder Wet Cut-In (reported separately from matched friction!)
    for v_ego in [22.2, 27.8, 33.3]:
        for dv in [6.0, 10.0]:
            for d0 in [16.0, 24.0]:
                sid += 1
                scenarios.append(
                    {
                        "scenario_id": f"HELDOUT_WET_CUTIN_{sid:03d}",
                        "family": "HELD_OUT_WetCutIn",
                        "clause_source": "Pre-Registered Held-Out Compound Shift (high dv + braking lead + mu=0.45)",
                        "odd_scope": "Highway_Wet_CompoundShift",
                        "split": "held_out",
                        "matched_pair_group": "",
                        "v_ego_mps": v_ego,
                        "v_target_mps": max(5.0, v_ego - dv),
                        "a_target_mps2": -1.5,
                        "d0_m": d0,
                        "t_intrusion_s": 0.7,
                        "mu_friction": 0.45,
                    }
                )

    return scenarios


def simulate_kinematic_scenario(
    sc: Dict[str, object], pol: PolicySpec, dt_s: float = 0.05, horizon_s: float = 12.0, seed: int = 20261230
) -> Dict[str, object]:
    g = 9.81
    a_cap = min(pol.max_decel_mps2, float(sc["mu_friction"]) * g)

    if pol.variability_sigma > 0.0:
        # Use matched_pair_group (when present) as common random number key so matched dry/wet
        # pairs receive the EXACT same reaction delay draw, isolating pure friction mu!
        rng_key = sc.get("matched_pair_group") or sc["scenario_id"]
        h = int(hashlib.sha256(f"{seed}:{rng_key}:{pol.policy_id}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(h)
        tr = float(np.clip(pol.reaction_delay_s * math.exp(rng.normal(0.0, pol.variability_sigma)), 0.25, 1.80))
    else:
        tr = pol.reaction_delay_s

    t_detect = max(0.0, float(sc["t_intrusion_s"]) - (0.35 if pol.proactive_lat_detect else 0.0))

    x_e, v_e = 0.0, float(sc["v_ego_mps"])
    x_t, v_t = float(sc["d0_m"]), float(sc["v_target_mps"])
    a_t = float(sc["a_target_mps2"])

    collision = False
    impact_dv = 0.0
    min_ttc = float("inf")
    min_gap = x_t - x_e
    brake_cmd_time: Optional[float] = None

    steps = int(round(horizon_s / dt_s))
    for step in range(steps):
        t = step * dt_s
        gap = x_t - x_e
        min_gap = min(min_gap, gap)
        rel_v = v_e - v_t
        if t >= float(sc["t_intrusion_s"]) and gap <= 0.0:
            collision = True
            impact_dv = max(0.0, rel_v)
            min_ttc = 0.0
            break
        if t >= t_detect and rel_v > 0.05 and gap > 0.0:
            ttc = gap / rel_v
            min_ttc = min(min_ttc, ttc)
            if brake_cmd_time is None and (ttc <= pol.ttc_trigger_s or a_t < -2.0):
                brake_cmd_time = t

        a_e = -a_cap if (brake_cmd_time is not None and t >= brake_cmd_time + tr) else 0.0
        v_e = max(0.0, v_e + a_e * dt_s)
        x_e += v_e * dt_s
        v_t = max(0.0, v_t + a_t * dt_s)
        x_t += v_t * dt_s

    severity_norm = min(1.0, (impact_dv / 15.0) ** 2) if collision else 0.0
    near_miss = (not collision) and (min_ttc < 1.5)
    return {
        "collision": collision,
        "near_miss": near_miss,
        "min_ttc_s": round(min_ttc, 3) if math.isfinite(min_ttc) else 99.0,
        "min_gap_m": round(min_gap, 3),
        "impact_dv_mps": round(impact_dv, 3),
        "severity_norm_0_1": round(severity_norm, 4),
        "effective_tr_s": round(tr, 3),
    }


# =============================================================================
# PART 2: REAL LANELET-FOLLOWING CLOSED-LOOP COMMONROAD 2020a REPLAY
# =============================================================================

def _rect_corners(cx: float, cy: float, length: float, width: float, psi: float) -> np.ndarray:
    hl, hw = 0.5 * length, 0.5 * width
    c, s = math.cos(psi), math.sin(psi)
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=float)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    return local @ rot.T + np.array([cx, cy])


def _sat_rects_intersect(r1: np.ndarray, r2: np.ndarray) -> bool:
    """Exact Separating Axis Theorem (SAT) collision check for two 2D oriented rectangles."""
    for poly in (r1, r2):
        for i in range(2):
            edge = poly[(i + 1) % 4] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            norm = math.hypot(axis[0], axis[1])
            if norm < 1e-12:
                continue
            axis /= norm
            p1 = r1 @ axis
            p2 = r2 @ axis
            if p1.max() < p2.min() or p2.max() < p1.min():
                return False
    return True


def _point_in_polygon(x: float, y: float, poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon check for lanelet membership."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i, 0], poly[i, 1]
        xj, yj = poly[j, 0], poly[j, 1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _parse_bound(el: Optional[ET.Element]) -> np.ndarray:
    if el is None:
        return np.empty((0, 2))
    pts = []
    for p in el.findall("point"):
        pts.append([float(p.findtext("x", "0")), float(p.findtext("y", "0"))])
    return np.asarray(pts, dtype=float)


def _resample_polyline(pts: np.ndarray, n_pts: int) -> np.ndarray:
    if len(pts) <= 1:
        return np.repeat(pts[:1], n_pts, axis=0)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    if total < 1e-9:
        return np.repeat(pts[:1], n_pts, axis=0)
    s_new = np.linspace(0.0, total, n_pts)
    x_new = np.interp(s_new, cum, pts[:, 0])
    y_new = np.interp(s_new, cum, pts[:, 1])
    return np.column_stack([x_new, y_new])


def _extract_state(st: ET.Element) -> Optional[Tuple[int, float, float, float]]:
    t_el = st.find("time/exact")
    p_el = st.find("position/point")
    if t_el is None or p_el is None or not t_el.text:
        return None
    ti = int(round(float(t_el.text)))
    x = float(p_el.findtext("x", "0"))
    y = float(p_el.findtext("y", "0"))
    o_el = st.find("orientation/exact")
    psi = float(o_el.text) if (o_el is not None and o_el.text) else 0.0
    return ti, x, y, psi


def parse_and_replay_commonroad_xml(xml_path: Path) -> Dict[str, object]:
    """
    Lanelet-following closed-loop CommonRoad 2020a replay:
      - Constructs lanelet polygons & centerlines, chains successor lanelets from ego start;
      - Evaluates exact SAT oriented-rectangle collisions against dynamic (initialState + trajectory)
        and static obstacles;
      - Tracks lanelet membership (off-road check) and goalState rectangle arrival;
      - Explicitly flags unsupported/missing-data scenes as UNKNOWN (no artificial 999m distance).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    bench_id = root.attrib.get("benchmarkID", xml_path.stem)
    cr_ver = root.attrib.get("commonRoadVersion", "unknown")
    dt_cr = float(root.attrib.get("timeStepSize", "0.1"))
    xml_source = root.attrib.get("source", "UNSPECIFIED")
    xml_author = root.attrib.get("author", "UNSPECIFIED")

    # 1. Parse lanelets (polygons, centerlines, successors)
    lanelets: Dict[str, Dict[str, object]] = {}
    for ll in root.findall("lanelet"):
        lid = ll.attrib.get("id", "")
        lb = _parse_bound(ll.find("leftBound"))
        rb = _parse_bound(ll.find("rightBound"))
        if len(lb) < 2 or len(rb) < 2:
            continue
        n_c = max(len(lb), len(rb), 10)
        center = 0.5 * (_resample_polyline(lb, n_c) + _resample_polyline(rb, n_c))
        poly = np.vstack([lb, rb[::-1]])
        succs = [s.attrib.get("ref", "") for s in ll.findall("successor") if s.attrib.get("ref")]
        lanelets[lid] = {"center": center, "poly": poly, "successors": succs}

    # 2. Parse dynamic & static obstacles (with shape & orientation!)
    dyn_by_t: Dict[int, List[Tuple[float, float, float, float, float]]] = {}
    static_obs: List[Tuple[float, float, float, float, float]] = []
    max_t = 0
    for ob in root.findall("dynamicObstacle"):
        rect = ob.find("shape/rectangle")
        ol = float(rect.findtext("length", "4.5")) if rect is not None else 4.5
        ow = float(rect.findtext("width", "1.8")) if rect is not None else 1.8
        init_el = ob.find("initialState")
        if init_el is not None:
            st0 = _extract_state(init_el)
            if st0 is not None:
                ti, ox, oy, opsi = st0
                max_t = max(max_t, ti)
                dyn_by_t.setdefault(ti, []).append((ox, oy, ol, ow, opsi))
        traj = ob.find("trajectory")
        if traj is not None:
            for st_el in traj.findall("state"):
                st = _extract_state(st_el)
                if st is not None:
                    ti, ox, oy, opsi = st
                    max_t = max(max_t, ti)
                    dyn_by_t.setdefault(ti, []).append((ox, oy, ol, ow, opsi))

    for sob in root.findall("staticObstacle"):
        rect = sob.find("shape/rectangle")
        ol = float(rect.findtext("length", "4.5")) if rect is not None else 4.5
        ow = float(rect.findtext("width", "1.8")) if rect is not None else 1.8
        init_el = sob.find("initialState")
        if init_el is not None:
            st0 = _extract_state(init_el)
            if st0 is not None:
                _, ox, oy, opsi = st0
                static_obs.append((ox, oy, ol, ow, opsi))

    # 3. Parse planning problem (initialState + goalState)
    pp = root.find("planningProblem")
    if pp is None or pp.find("initialState/position/point") is None or not lanelets:
        return {
            "benchmark_id": bench_id,
            "xml_file": xml_path.name,
            "commonroad_version": cr_ver,
            "xml_source_meta": xml_source,
            "xml_author_meta": xml_author,
            "dt_s": dt_cr,
            "n_lanelets": len(lanelets),
            "n_dynamic_obstacles": len(root.findall("dynamicObstacle")),
            "n_static_obstacles": len(static_obs),
            "replay_status": "UNKNOWN_MISSING_PLANNING_PROBLEM_OR_MAP",
            "prerecorded_nonreactive_traffic": True,
        }

    init = pp.find("initialState")
    pos = init.find("position/point")
    ego_x = float(pos.findtext("x", "0"))
    ego_y = float(pos.findtext("y", "0"))
    vel_el = init.find("velocity/exact")
    ego_v = float(vel_el.text) if (vel_el is not None and vel_el.text) else 10.0

    # Goal rectangle (if present)
    goal_rect = pp.find("goalState/position/rectangle")
    goal_center = None
    goal_radius = 4.0
    if goal_rect is not None and goal_rect.find("center") is not None:
        gx = float(goal_rect.findtext("center/x", "0"))
        gy = float(goal_rect.findtext("center/y", "0"))
        gl = float(goal_rect.findtext("length", "4.0"))
        gw = float(goal_rect.findtext("width", "3.0"))
        goal_center = (gx, gy)
        goal_radius = max(2.5, 0.5 * math.hypot(gl, gw))

    # Locate ego's starting lanelet (exact polygon match, else nearest centerline <= 3.0m)
    start_lid = None
    for lid, ld in lanelets.items():
        if _point_in_polygon(ego_x, ego_y, ld["poly"]):
            start_lid = lid
            break
    if start_lid is None:
        best_d = float("inf")
        for lid, ld in lanelets.items():
            d = float(np.min(np.hypot(ld["center"][:, 0] - ego_x, ld["center"][:, 1] - ego_y)))
            if d < best_d:
                best_d = d
                start_lid = lid
        if best_d > 3.5:
            return {
                "benchmark_id": bench_id,
                "xml_file": xml_path.name,
                "commonroad_version": cr_ver,
                "xml_source_meta": xml_source,
                "xml_author_meta": xml_author,
                "dt_s": dt_cr,
                "n_lanelets": len(lanelets),
                "n_dynamic_obstacles": len(root.findall("dynamicObstacle")),
                "n_static_obstacles": len(static_obs),
                "replay_status": "UNKNOWN_EGO_OFF_MAP",
                "prerecorded_nonreactive_traffic": True,
            }

    # Chain lanelet centerline path through successors (up to 15 lanelets)
    path_pts = [lanelets[start_lid]["center"]]
    visited = {start_lid}
    cur = start_lid
    for _ in range(15):
        succs = [s for s in lanelets[cur]["successors"] if s in lanelets and s not in visited]
        if not succs:
            break
        cur = succs[0]
        visited.add(cur)
        path_pts.append(lanelets[cur]["center"][1:])
    centerline = np.vstack(path_pts)
    diffs = np.diff(centerline, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_s = float(cum_s[-1])

    # Project initial ego position onto centerline
    idx0 = int(np.argmin(np.hypot(centerline[:, 0] - ego_x, centerline[:, 1] - ego_y)))
    s0 = float(cum_s[idx0])
    all_polys = [ld["poly"] for ld in lanelets.values()]

    def _pos_heading_at_s(s_val: float) -> Tuple[float, float, float]:
        s_c = min(max(0.0, s_val), total_s)
        x_c = float(np.interp(s_c, cum_s, centerline[:, 0]))
        y_c = float(np.interp(s_c, cum_s, centerline[:, 1]))
        ds = min(0.5, max(0.05, total_s * 0.01))
        s2 = min(total_s, s_c + ds)
        s1 = max(0.0, s_c - ds)
        x2, y2 = float(np.interp(s2, cum_s, centerline[:, 0])), float(np.interp(s2, cum_s, centerline[:, 1]))
        x1, y1 = float(np.interp(s1, cum_s, centerline[:, 0])), float(np.interp(s1, cum_s, centerline[:, 1]))
        psi = math.atan2(y2 - y1, x2 - x1)
        return x_c, y_c, psi

    horizon_steps = min(max_t, 100) if max_t > 0 else 40
    ego_len, ego_wid = 4.5, 1.8
    policy_outcomes: Dict[str, Dict[str, object]] = {}

    for pol in POLICIES:
        s_cur, ev = s0, ego_v
        coll = False
        init_overlap = False
        off_road = False
        goal_reached = False
        min_dist = float("inf")
        brake_t = None

        for ti in range(horizon_steps + 1):
            t_sec = ti * dt_cr
            ex, ey, epsi = _pos_heading_at_s(s_cur)
            if not any(_point_in_polygon(ex, ey, poly) for poly in all_polys):
                off_road = True
            if goal_center is not None and math.hypot(ex - goal_center[0], ey - goal_center[1]) <= goal_radius:
                goal_reached = True

            ego_rect = _rect_corners(ex, ey, ego_len, ego_wid, epsi)
            ux, uy = math.cos(epsi), math.sin(epsi)
            ahead_min = float("inf")

            for ox, oy, ol, ow, opsi in dyn_by_t.get(ti, []) + static_obs:
                dx, dy = ox - ex, oy - ey
                dist = math.hypot(dx, dy)
                min_dist = min(min_dist, dist)
                lon = dx * ux + dy * uy
                lat = abs(-dx * uy + dy * ux)
                if lon > 0 and lat < 2.2:
                    ahead_min = min(ahead_min, lon - 0.5 * (ego_len + ol))
                if dist < 0.5 * (ego_len + ol + ego_wid + ow):
                    obs_rect = _rect_corners(ox, oy, ol, ow, opsi)
                    if _sat_rects_intersect(ego_rect, obs_rect):
                        coll = True
                        if ti == 0:
                            init_overlap = True
                        break
            if coll:
                break

            if ahead_min < float("inf") and ev > 0.5 and (max(0.01, ahead_min) / ev) <= pol.ttc_trigger_s:
                if brake_t is None:
                    brake_t = t_sec
            a_e = -pol.max_decel_mps2 if (brake_t is not None and t_sec >= brake_t + pol.reaction_delay_s) else 0.0
            ev = max(0.0, ev + a_e * dt_cr)
            s_cur = min(total_s, s_cur + ev * dt_cr)

        if init_overlap:
            disp = "COLLISION_INITIAL_OVERLAP_T0"
        elif coll:
            disp = "COLLISION"
        elif goal_reached:
            disp = "GOAL_REACHED_NO_COLLISION"
        else:
            disp = "HORIZON_TRUNCATED_CENSORED"

        policy_outcomes[pol.policy_id] = {
            "collision": coll,
            "initial_overlap_t0": init_overlap,
            "off_road": off_road,
            "goal_reached": goal_reached,
            "disposition": disp,
            "min_dist_m": round(min_dist, 2) if math.isfinite(min_dist) else None,
        }

    return {
        "benchmark_id": bench_id,
        "xml_file": xml_path.name,
        "commonroad_version": cr_ver,
        "xml_source_meta": xml_source,
        "xml_author_meta": xml_author,
        "dt_s": dt_cr,
        "n_lanelets": len(lanelets),
        "n_dynamic_obstacles": len(root.findall("dynamicObstacle")),
        "n_static_obstacles": len(static_obs),
        "ego_init_v_mps": round(ego_v, 2),
        "horizon_steps": horizon_steps,
        "replay_status": "LANELET_REPLAY_EXECUTED",
        "prerecorded_nonreactive_traffic": True,
        **{f"{pid}_collision": policy_outcomes[pid]["collision"] for pid in policy_outcomes},
        **{f"{pid}_init_overlap_t0": policy_outcomes[pid]["initial_overlap_t0"] for pid in policy_outcomes},
        **{f"{pid}_disposition": policy_outcomes[pid]["disposition"] for pid in policy_outcomes},
        **{f"{pid}_off_road": policy_outcomes[pid]["off_road"] for pid in policy_outcomes},
        **{f"{pid}_goal_reached": policy_outcomes[pid]["goal_reached"] for pid in policy_outcomes},
        **{f"{pid}_min_dist_m": policy_outcomes[pid]["min_dist_m"] for pid in policy_outcomes},
    }


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "gate1_config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    # Use 0.01s (10 ms) kinematic integration step (checked against 0.005s) to eliminate coarse-dt false collisions
    dt_s = min(float(cfg["r157_benchmark"]["dt_sec"]), 0.01)
    horizon_s = float(cfg["r157_benchmark"]["horizon_sec"])

    # 1. Acquire & audit CommonRoad 2020a official XMLs (pinned commit + per-file source metadata)
    cr_files = acquire_commonroad_files()
    import frozen_repro_guard as frg
    if not frg.is_frozen_mode():
        print("=== DRIVE_MODE=reacquire (CommonRoad): acquisition-only complete; locked outputs/tables untouched ===")
        return
    cr_audit_rows = []
    for item in cr_files:
        if item["file"].endswith(".xml"):
            rec = parse_and_replay_commonroad_xml(RAW_CR / item["file"])
            rec["sha256"] = item["sha256"]
            rec["pinned_commit"] = COMMONROAD_COMMIT
            rec["repo_code_license"] = "BSD-3-Clause (CommonRoad/commonroad-io LICENSE.txt; see xml_source_meta for scenario provenance)"
            cr_audit_rows.append(rec)
    cr_df = pd.DataFrame(cr_audit_rows)
    cr_df.to_csv(OUT_TABLES / "commonroad_xml_audit.csv", index=False)

    # 2. Run UN R157 Rev.1 + Matched Dry/Wet Friction Isolation + Urban Ext + Held-Out
    scenarios = build_r157_scenarios()
    pd.DataFrame(scenarios).to_csv(OUT_TABLES / "r157_commonroad_scenario_manifest.csv", index=False)

    eval_rows = []
    for sc in scenarios:
        # Physical avoidability bound (zero reaction delay, max friction braking)
        oracle_out = simulate_kinematic_scenario(sc, PHYSICS_ORACLE, dt_s=dt_s, horizon_s=horizon_s, seed=seed)
        phys_unavoidable = bool(oracle_out["collision"])
        for pol in POLICIES:
            out = simulate_kinematic_scenario(sc, pol, dt_s=dt_s, horizon_s=horizon_s, seed=seed)
            out_fine = simulate_kinematic_scenario(sc, pol, dt_s=dt_s / 2.0, horizon_s=horizon_s, seed=seed)
            conv_status = "PASS" if (out["collision"] == out_fine["collision"]) else "DIFF_AT_DT_HALF"
            eval_rows.append(
                {
                    "scenario_id": sc["scenario_id"],
                    "family": sc["family"],
                    "split": sc["split"],
                    "odd_scope": sc["odd_scope"],
                    "matched_pair_group": sc["matched_pair_group"],
                    "policy_id": pol.policy_id,
                    "physically_unavoidable_oracle": phys_unavoidable,
                    "dt_convergence_status": conv_status,
                    **out,
                }
            )
    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(OUT_TABLES / "r157_scenario_level_results.csv", index=False)

    # 3. Aggregate exact corpus-descriptive scores by split & policy
    summ = (
        eval_df.groupby(["split", "policy_id"], as_index=False)
        .agg(
            n_scenarios=("scenario_id", "count"),
            n_physically_unavoidable=("physically_unavoidable_oracle", "sum"),
            n_collisions=("collision", "sum"),
            n_near_misses=("near_miss", "sum"),
            corpus_collision_rate=("collision", "mean"),
            mean_severity_0_1=("severity_norm_0_1", "mean"),
            median_min_ttc_s=("min_ttc_s", "median"),
            dt_conv_pass_pct=("dt_convergence_status", lambda s: round(100.0 * (s == "PASS").mean(), 1)),
        )
    )
    summ["corpus_collision_rate"] = summ["corpus_collision_rate"].round(4)
    summ["mean_severity_0_1"] = summ["mean_severity_0_1"].round(4)
    summ.to_csv(OUT_TABLES / "r157_commonroad_policy_summary.csv", index=False)

    # 3b. Matched Dry vs Wet Isolated Friction Comparison (EXACT same 24 Cut-In scenarios!)
    m_df = eval_df[eval_df["family"].isin(["R157_CutIn", "R157_CutIn_MatchedWet"])]
    m_summ = (
        m_df.groupby(["family", "policy_id"], as_index=False)
        .agg(
            n_scenarios=("scenario_id", "count"),
            n_unavoidable=("physically_unavoidable_oracle", "sum"),
            n_collisions=("collision", "sum"),
            collision_rate=("collision", "mean"),
        )
    )
    m_summ["collision_rate"] = m_summ["collision_rate"].round(4)
    m_summ.to_csv(OUT_TABLES / "r157_matched_dry_wet_isolation.csv", index=False)

    print("=== UN R157 REV.1 + MATCHED WET + HELD-OUT EXACT CORPUS SUMMARY ===")
    print(summ.to_string(index=False))
    print("\n=== MATCHED DRY (mu=0.85) vs WET (mu=0.45) FRICTION ISOLATION (IDENTICAL 24 CUT-IN) ===")
    print(m_summ.to_string(index=False))
    print("\n=== COMMONROAD 2020a LANELET-FOLLOWING CLOSED-LOOP REPLAY ===")
    cols = ["benchmark_id", "replay_status", "n_lanelets", "n_dynamic_obstacles", "REF_CONS_collision", "REF_DEGRADED_collision", "CAND_SAFE_collision"]
    print(cr_df[[c for c in cols if c in cr_df.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
