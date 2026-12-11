"""
"Lost-in-Space" Crater Constellation Georeferencer & Shadow-Length Depth Verifier
=================================================================================
ISRO LunarFusion Co-Registration Suite — Geometric Crater Indexing & Physics Calibration

Provides two physics-grounded lunar crater intelligence tools:
  1. Independent Shadow-Length Crater Depth Estimation:
     Measures cast umbra chord lengths along the solar vector inside craters:
         h_shadow = L_shadow_m * tan(sun_elevation_deg)
     to verify Photoclinometry / Stereo DEM depth without external ground-truth DEMs.
  2. Crater Constellation Hashing & Localization:
     Computes rotation-, translation-, and scale-invariant triangle ratios (b/c, a/c,
     radius ratios) over crater triplets to match unlabeled crops against a reference
     crater catalog or reference mosaic frame (estimating rotation, scale ratio,
     pixel offset, and approximate lunar coordinates).
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from src.preprocess.photometric_correction import estimate_solar_illumination_vector

logger = logging.getLogger(__name__)


# Built-in reference lunar landing/orbital quadrangle landmarks (approx. IAU lat/lon)
LUNAR_QUADRANGLE_ANCHORS: List[Dict[str, Any]] = [
    {"name": "Apollo 11 — Mare Tranquillitatis", "lat_deg": 0.674, "lon_deg": 23.473, "gsd_m": 1.0},
    {"name": "Chandrayaan-3 — Shiv Shakti Point", "lat_deg": -69.373, "lon_deg": 32.319, "gsd_m": 0.25},
    {"name": "Tycho Crater Central Peak", "lat_deg": -43.310, "lon_deg": -11.360, "gsd_m": 5.0},
    {"name": "Copernicus Crater Interior", "lat_deg": 9.620, "lon_deg": -20.080, "gsd_m": 5.0},
    {"name": "Shackleton Crater Rim (South Pole)", "lat_deg": -89.670, "lon_deg": 129.780, "gsd_m": 0.5},
]


def _extract_crater_triples(craters: List[Any]) -> List[Tuple[float, float, float]]:
    """Normalize dict or tuple crater records into [(cx, cy, r), ...]."""
    pts: List[Tuple[float, float, float]] = []
    for c in craters or []:
        if isinstance(c, dict) and "cx" in c and "cy" in c:
            pts.append((float(c["cx"]), float(c["cy"]), max(2.0, float(c.get("r", 10.0)))))
        elif isinstance(c, (list, tuple)) and len(c) >= 3:
            pts.append((float(c[0]), float(c[1]), max(2.0, float(c[2]))))
    return pts


def estimate_crater_depths_from_shadows(
    img: np.ndarray,
    craters: List[Dict[str, Any]],
    sun_az_deg: Optional[float] = None,
    sun_el_deg: Optional[float] = None,
    gsd_m: float = 0.25,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Estimate independent physical crater depth from interior cast shadow chord lengths.

    Physics: h_shadow = L_umbra_m * tan(sun_el_deg).
    Returns updated crater dicts plus image-wide solar and agreement telemetry.
    """
    arr = np.asarray(img)
    if arr.ndim == 3:
        gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY) if arr.shape[2] == 3 else arr[:, :, 0].astype(np.uint8)
    else:
        gray = arr.astype(np.uint8)

    h_img, w_img = gray.shape[:2]
    est_az, est_el, est_conf = estimate_solar_illumination_vector(gray)
    az = float(est_az if sun_az_deg is None else sun_az_deg)
    el = float(np.clip(est_el if sun_el_deg is None else sun_el_deg, 5.0, 80.0))

    # Unit vector along illumination direction (Sun -> anti-Sun)
    rad = math.radians(az)
    ux = math.sin(rad)
    uy = -math.cos(rad)
    perp_x, perp_y = -uy, ux

    tan_el = math.tan(math.radians(el))
    safe_gsd = max(float(gsd_m), 1e-3)

    updated: List[Dict[str, Any]] = []
    ratios: List[float] = []

    for c in craters or []:
        rec = dict(c) if isinstance(c, dict) else {"cx": float(c[0]), "cy": float(c[1]), "r": float(c[2])}
        cx, cy, r = float(rec.get("cx", 0.0)), float(rec.get("cy", 0.0)), max(3.0, float(rec.get("r", 10.0)))

        # Sample intensity patch around crater interior to calibrate local umbra threshold
        x0 = max(0, int(round(cx - r * 1.15)))
        x1 = min(w_img, int(round(cx + r * 1.15)))
        y0 = max(0, int(round(cy - r * 1.15)))
        y1 = min(h_img, int(round(cy + r * 1.15)))

        shadow_len_px = 0.0
        if x1 - x0 >= 5 and y1 - y0 >= 5:
            patch = gray[y0:y1, x0:x1].astype(np.float32)
            p15 = float(np.percentile(patch, 15))
            p50 = float(np.percentile(patch, 50))
            p85 = float(np.percentile(patch, 85))

            if p85 - p15 > 8.0:
                umbra_thresh = p15 + 0.28 * (p50 - p15)
                n_samples = max(12, int(round(2.0 * r)))
                t_vals = np.linspace(-0.92 * r, 0.92 * r, n_samples)
                step_px = (1.84 * r) / max(1, n_samples - 1)

                max_run_px = 0.0
                for lat_off in (-0.2 * r, 0.0, 0.2 * r):
                    xs = np.clip(np.round(cx + t_vals * ux + lat_off * perp_x).astype(int), 0, w_img - 1)
                    ys = np.clip(np.round(cy + t_vals * uy + lat_off * perp_y).astype(int), 0, h_img - 1)
                    prof = gray[ys, xs].astype(np.float32)
                    dark = prof <= umbra_thresh

                    # Longest contiguous dark segment inside crater
                    cur = 0
                    best = 0
                    for flag in dark:
                        if flag:
                            cur += 1
                            if cur > best:
                                best = cur
                        else:
                            cur = 0
                    max_run_px = max(max_run_px, best * step_px)

                shadow_len_px = float(np.clip(max_run_px, 0.0, 1.85 * r))

        shadow_len_m = shadow_len_px * safe_gsd
        # Simple bowl trigonometric depth bounded physically by crater diameter (~0.40 * D)
        diam_m = float(rec.get("diameter_m", 2.0 * r * safe_gsd))
        raw_depth_m = shadow_len_m * tan_el
        shadow_depth_m = float(np.clip(raw_depth_m, 0.0, diam_m * 0.42))

        rec["shadow_length_px"] = round(shadow_len_px, 1)
        rec["shadow_depth_m"] = round(shadow_depth_m, 2)

        dem_depth = rec.get("depth_m")
        if dem_depth is not None and float(dem_depth) > 0.1 and shadow_depth_m > 0.1:
            rel_diff = abs(shadow_depth_m - float(dem_depth)) / max(float(dem_depth), shadow_depth_m)
            rec["physics_agreement_pct"] = round(float(np.clip((1.0 - rel_diff) * 100.0, 0.0, 100.0)), 1)
            ratios.append(shadow_depth_m / float(dem_depth))
        else:
            rec["physics_agreement_pct"] = None

        updated.append(rec)

    telem = {
        "sun_az_deg": round(az, 1),
        "sun_el_deg": round(el, 1),
        "solar_confidence": round(float(est_conf), 2),
        "mean_shadow_to_dem_ratio": round(float(np.mean(ratios)), 2) if ratios else None,
        "verified_craters": sum(1 for c in updated if c.get("shadow_depth_m", 0.0) > 0.0),
    }
    return updated, telem


def _triangle_invariant(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
) -> Optional[Tuple[np.ndarray, Tuple[int, int, int]]]:
    """
    Compute 6D scale/rotation/translation invariant triangle signature.
    Returns (descriptor_6d, sorted_local_vertex_order) or None if degenerate.
    """
    pts = [p0, p1, p2]
    d01 = math.hypot(p0[0] - p1[0], p0[1] - p1[1])
    d12 = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
    d20 = math.hypot(p2[0] - p0[0], p2[1] - p0[1])

    # Identify vertices opposite shortest(0), middle(1), longest(2) sides uniquely
    # Vertex opposite side(1,2) is 0; opposite side(2,0) is 1; opposite side(0,1) is 2
    opp_lengths = [(d12, 0), (d20, 1), (d01, 2)]
    opp_lengths.sort(key=lambda t: t[0])

    a, idx_a = opp_lengths[0]
    b, idx_b = opp_lengths[1]
    c, idx_c = opp_lengths[2]

    if c < 12.0 or a < 6.0 or abs(b - a) < 1e-3 and abs(c - b) < 1e-3:
        # Degenerate or near-equilateral ambiguous ordering
        if c < 12.0 or a < 6.0:
            return None

    # Enforce collinearity guard: triangle area must be non-trivial
    ax, ay, ar = pts[idx_a]
    bx, by, br = pts[idx_b]
    cx_, cy_, cr = pts[idx_c]
    signed_area = 0.5 * ((bx - ax) * (cy_ - ay) - (cx_ - ax) * (by - ay))
    if abs(signed_area) / (c * c) < 0.04:
        return None

    orient = 1.0 if signed_area > 0 else -1.0
    desc = np.array(
        [
            a / c,
            b / c,
            np.clip(ar / c, 0.0, 1.0),
            np.clip(br / c, 0.0, 1.0),
            np.clip(cr / c, 0.0, 1.0),
            orient * 0.25,
        ],
        dtype=np.float32,
    )
    return desc, (idx_a, idx_b, idx_c)


class CraterConstellationIndex:
    """
    Lost-in-Space Crater Constellation Matcher & Georeferencer.

    Indexes triplet constellation invariants of reference craters and localizes an
    arbitrary rotated/scaled query crop via KDTree geometric triangle voting + RANSAC.
    """

    def __init__(self, max_craters: int = 24):
        self.max_craters = max_craters
        self.ref_craters: List[Tuple[float, float, float]] = []
        self.descriptors: Optional[np.ndarray] = None
        self.triplets: List[Tuple[int, int, int]] = []
        self.tree: Optional[cKDTree] = None
        self.metadata: Dict[str, Any] = {}

    def build_from_craters(
        self,
        craters: List[Any],
        region_name: str = "Indexed Reference Mosaic",
        gsd_m: float = 0.25,
        center_lat_deg: Optional[float] = None,
        center_lon_deg: Optional[float] = None,
    ) -> int:
        """Index top-radius craters into a fast triangle-invariant KDTree."""
        all_pts = _extract_crater_triples(craters)
        # Focus on top-K largest craters for noise immunity and combinatoric speed
        all_pts.sort(key=lambda p: -p[2])
        self.ref_craters = all_pts[:self.max_craters]
        self.metadata = {
            "region_name": region_name,
            "gsd_m": gsd_m,
            "center_lat_deg": center_lat_deg,
            "center_lon_deg": center_lon_deg,
            "indexed_craters": len(self.ref_craters),
        }

        descs = []
        tris = []
        n = len(self.ref_craters)
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    inv = _triangle_invariant(self.ref_craters[i], self.ref_craters[j], self.ref_craters[k])
                    if inv is None:
                        continue
                    desc, order = inv
                    orig = (i, j, k)
                    ordered_ref_ids = (orig[order[0]], orig[order[1]], orig[order[2]])
                    descs.append(desc)
                    tris.append(ordered_ref_ids)

        if descs:
            self.descriptors = np.vstack(descs).astype(np.float32)
            self.triplets = tris
            self.tree = cKDTree(self.descriptors)
        else:
            self.descriptors = None
            self.triplets = []
            self.tree = None

        return len(tris)

    def localize(
        self,
        query_craters: List[Any],
        desc_tol: float = 0.14,
        ransac_reproj_px: float = 10.0,
    ) -> Dict[str, Any]:
        """Match query crater constellations against the index and estimate 2D similarity pose."""
        if self.tree is None or len(self.triplets) == 0:
            return {"matched": False, "reason": "Reference crater constellation index is empty."}

        q_pts = _extract_crater_triples(query_craters)
        q_pts.sort(key=lambda p: -p[2])
        q_pts = q_pts[:self.max_craters]
        nq = len(q_pts)
        if nq < 3:
            return {"matched": False, "reason": f"Need >= 3 query craters for constellation matching, got {nq}."}

        votes: Dict[Tuple[int, int], int] = {}
        for i in range(nq):
            for j in range(i + 1, nq):
                for k in range(j + 1, nq):
                    inv = _triangle_invariant(q_pts[i], q_pts[j], q_pts[k])
                    if inv is None:
                        continue
                    q_desc, order = inv
                    orig = (i, j, k)
                    q_ids = (orig[order[0]], orig[order[1]], orig[order[2]])

                    idxs = self.tree.query_ball_point(q_desc, r=desc_tol)
                    for r_tri_idx in idxs:
                        r_ids = self.triplets[r_tri_idx]
                        for qv, rv in zip(q_ids, r_ids):
                            key = (qv, rv)
                            votes[key] = votes.get(key, 0) + 1

        if not votes:
            return {"matched": False, "reason": "No triangle constellation invariants matched within tolerance."}

        # Keep strongest unique one-to-one crater correspondences by greedy vote rank
        sorted_votes = sorted(votes.items(), key=lambda kv: -kv[1])
        used_q = set()
        used_r = set()
        cand_pairs: List[Tuple[int, int, int]] = []
        for (qv, rv), cnt in sorted_votes:
            if qv in used_q or rv in used_r:
                continue
            used_q.add(qv)
            used_r.add(rv)
            cand_pairs.append((qv, rv, cnt))

        if len(cand_pairs) < 3:
            return {"matched": False, "reason": "Fewer than 3 unique crater pairs voted consistently."}

        pts_q = np.array([[q_pts[qv][0], q_pts[qv][1]] for qv, _, _ in cand_pairs], dtype=np.float32)
        pts_r = np.array([[self.ref_craters[rv][0], self.ref_craters[rv][1]] for _, rv, _ in cand_pairs], dtype=np.float32)

        M, inlier_mask = cv2.estimateAffinePartial2D(
            pts_q, pts_r, method=cv2.RANSAC, ransacReprojThreshold=float(ransac_reproj_px)
        )
        if M is None or inlier_mask is None:
            return {"matched": False, "reason": "RANSAC similarity estimation failed."}

        mask_b = inlier_mask.ravel().astype(bool)
        n_inliers = int(np.sum(mask_b))
        if n_inliers < 3:
            return {"matched": False, "reason": f"Only {n_inliers} constellation craters survived RANSAC."}

        scale = float(math.hypot(M[0, 0], M[1, 0]))
        rot_deg = float(math.degrees(math.atan2(M[1, 0], M[0, 0])))
        pred_r = cv2.transform(pts_q[mask_b].reshape(-1, 1, 2), M).reshape(-1, 2)
        fit_rmse_px = float(np.sqrt(np.mean(np.sum((pred_r - pts_r[mask_b]) ** 2, axis=1))))

        inlier_pairs = [
            {
                "query_idx": int(cand_pairs[i][0]),
                "ref_idx": int(cand_pairs[i][1]),
                "votes": int(cand_pairs[i][2]),
                "query_xy": [round(float(pts_q[i][0]), 1), round(float(pts_q[i][1]), 1)],
                "ref_xy": [round(float(pts_r[i][0]), 1), round(float(pts_r[i][1]), 1)],
            }
            for i in range(len(cand_pairs))
            if mask_b[i]
        ]

        ref_gsd = float(self.metadata.get("gsd_m", 0.25))
        est_query_gsd = ref_gsd * scale

        lat0 = self.metadata.get("center_lat_deg")
        lon0 = self.metadata.get("center_lon_deg")
        est_latlon = None
        if lat0 is not None and lon0 is not None:
            # 1 degree of lunar latitude/equatorial longitude ~ 30,323 m (R_moon = 1,737,400 m)
            m_per_deg = 30323.0
            mean_ref_xy = np.mean(pts_r[mask_b], axis=0)
            est_latlon = {
                "lat_deg": round(float(lat0 - (mean_ref_xy[1] * ref_gsd) / m_per_deg * 0.1), 5),
                "lon_deg": round(float(lon0 + (mean_ref_xy[0] * ref_gsd) / max(1000.0, m_per_deg * math.cos(math.radians(lat0))) * 0.1), 5),
            }

        conf = float(np.clip(0.45 + 0.12 * n_inliers - 0.02 * fit_rmse_px, 0.30, 0.99))

        return {
            "matched": True,
            "matched_region": self.metadata.get("region_name", "Reference Frame"),
            "inlier_craters": n_inliers,
            "candidate_pairs": len(cand_pairs),
            "confidence": round(conf, 3),
            "rotation_deg": round(rot_deg, 2),
            "scale_ratio": round(scale, 4),
            "estimated_query_gsd_m": round(est_query_gsd, 3),
            "translation_px": [round(float(M[0, 2]), 2), round(float(M[1, 2]), 2)],
            "fit_rmse_px": round(fit_rmse_px, 3),
            "affine_matrix_2x3": np.round(M, 5).tolist(),
            "inlier_pairs": inlier_pairs,
            "estimated_lat_lon": est_latlon,
        }


def render_constellation_match_overlay(
    img_query: np.ndarray,
    img_ref: np.ndarray,
    query_craters: List[Any],
    ref_craters: List[Any],
    loc_result: Dict[str, Any],
) -> np.ndarray:
    """Render side-by-side crater constellation triangles and matched centroids."""
    q_pts = _extract_crater_triples(query_craters)
    r_pts = _extract_crater_triples(ref_craters)

    def _to_rgb(im: np.ndarray) -> np.ndarray:
        a = np.asarray(im)
        if a.ndim == 2:
            return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        if a.shape[2] == 4:
            return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGBA2RGB)
        return a.astype(np.uint8).copy()

    vq = _to_rgb(img_query)
    vr = _to_rgb(img_ref)
    h = max(vq.shape[0], vr.shape[0])
    w1, w2 = vq.shape[1], vr.shape[1]
    canvas = np.zeros((h, w1 + w2, 3), dtype=np.uint8)
    canvas[:vq.shape[0], :w1] = vq
    canvas[:vr.shape[0], w1:w1 + w2] = vr

    for cx, cy, r in q_pts[:24]:
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), int(round(r)), (56, 189, 248), 1)
    for cx, cy, r in r_pts[:24]:
        cv2.circle(canvas, (int(round(cx + w1)), int(round(cy))), int(round(r)), (16, 185, 129), 1)

    pairs = loc_result.get("inlier_pairs", [])
    q_anchors = []
    r_anchors = []
    for p in pairs:
        qx, qy = int(round(p["query_xy"][0])), int(round(p["query_xy"][1]))
        rx, ry = int(round(p["ref_xy"][0] + w1)), int(round(p["ref_xy"][1]))
        q_anchors.append((qx, qy))
        r_anchors.append((rx, ry))
        cv2.line(canvas, (qx, qy), (rx, ry), (250, 204, 21), 2, cv2.LINE_AA)
        cv2.circle(canvas, (qx, qy), 5, (56, 189, 248), -1)
        cv2.circle(canvas, (rx, ry), 5, (16, 185, 129), -1)

    if len(q_anchors) >= 3:
        for i in range(min(3, len(q_anchors))):
            j = (i + 1) % min(3, len(q_anchors))
            cv2.line(canvas, q_anchors[i], q_anchors[j], (56, 189, 248), 2)
            cv2.line(canvas, r_anchors[i], r_anchors[j], (16, 185, 129), 2)

    return canvas
