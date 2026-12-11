"""
Multi-Temporal Lunar Surface Change Detection Engine
===================================================
ISRO LunarFusion Co-Registration Suite — Temporal Anomaly & Impact Detector

Compares two co-registered orbital lunar acquisitions captured at different epochs
(after optional Hapke BRDF + Dual-Pass Cross-Sun illumination decoupling) to detect:
  1. Newly formed impact craters and fresh bright ejecta blankets
  2. Surface disturbances (lander blast halos, rover tracks, regolith overturn)
  3. Crater-wall rockfalls, slumps, and structural morphological shifts

Outputs anomaly bitmaps, quantitative MAD z-score / structural dissimilarity maps,
classified change polygon telemetry, annotated overlays, and standard GeoJSON.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.preprocess.photometric_correction import (
    apply_dual_pass_cross_sun_normalization,
    invert_hapke_to_albedo,
)

logger = logging.getLogger(__name__)


def _to_gray_u8(img: np.ndarray) -> np.ndarray:
    """Convert any 2D/3D image array into a 2D uint8 grayscale image."""
    arr = np.asarray(img)
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2GRAY)
        else:
            arr = arr[:, :, 0]
    if arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        if np.max(arr_f) <= 1.0 and np.min(arr_f) >= 0.0 and arr_f.max() > 0:
            arr_f = arr_f * 255.0
        arr = np.clip(arr_f, 0.0, 255.0).astype(np.uint8)
    return arr


def _local_ssim_dissimilarity(a: np.ndarray, b: np.ndarray, ksize: int = 11) -> np.ndarray:
    """Compute vectorized local structural dissimilarity (1 - SSIM) / 2 in [0, 1]."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    a_f = a.astype(np.float32)
    b_f = b.astype(np.float32)
    k = (ksize, ksize)

    mu_a = cv2.blur(a_f, k)
    mu_b = cv2.blur(b_f, k)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = np.maximum(cv2.blur(a_f * a_f, k) - mu_a2, 0.0)
    sigma_b2 = np.maximum(cv2.blur(b_f * b_f, k) - mu_b2, 0.0)
    sigma_ab = cv2.blur(a_f * b_f, k) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = np.maximum((mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2), 1e-6)
    ssim_map = np.clip(num / den, -1.0, 1.0)
    return np.clip((1.0 - ssim_map) * 0.5, 0.0, 1.0)


def _match_new_craters(
    craters_before: Optional[List[Dict[str, Any]]],
    craters_after: Optional[List[Dict[str, Any]]],
    match_tol_px: float = 12.0,
) -> List[Dict[str, Any]]:
    """Find newly appeared craters present in Epoch 2 that lack a counterpart in Epoch 1."""
    if not craters_after:
        return []
    before_pts = []
    for c in craters_before or []:
        if isinstance(c, dict) and "cx" in c and "cy" in c:
            before_pts.append((float(c["cx"]), float(c["cy"]), float(c.get("r", 10.0))))
        elif isinstance(c, (list, tuple)) and len(c) >= 2:
            before_pts.append((float(c[0]), float(c[1]), float(c[2]) if len(c) > 2 else 10.0))

    new_craters = []
    for c in craters_after:
        if isinstance(c, dict) and "cx" in c and "cy" in c:
            cx, cy, r = float(c["cx"]), float(c["cy"]), float(c.get("r", 10.0))
        elif isinstance(c, (list, tuple)) and len(c) >= 2:
            cx, cy, r = float(c[0]), float(c[1]), float(c[2]) if len(c) > 2 else 10.0
        else:
            continue

        tol = max(match_tol_px, 0.65 * r)
        matched = any(np.hypot(cx - bx, cy - by) <= tol for bx, by, _ in before_pts)
        if not matched:
            new_craters.append({"cx": cx, "cy": cy, "r": r})
    return new_craters


def _classify_change_event(
    cx: float,
    cy: float,
    eq_radius_px: float,
    signed_delta: float,
    new_craters: List[Dict[str, Any]],
) -> str:
    """Assign a physical planetary surface classification to a detected anomaly cluster."""
    for nc in new_craters:
        if np.hypot(cx - nc["cx"], cy - nc["cy"]) <= max(14.0, nc["r"] + eq_radius_px):
            return "NEW_IMPACT_CRATER"
    if signed_delta > 12.0:
        return "FRESH_EJECTA_OR_DISTURBANCE"
    if signed_delta < -12.0:
        return "SHADOWED_PIT_OR_SLUMP"
    return "REGOLITH_MORPHOLOGY_SHIFT"


def detect_surface_changes(
    img_before: np.ndarray,
    img_after: np.ndarray,
    craters_before: Optional[List[Dict[str, Any]]] = None,
    craters_after: Optional[List[Dict[str, Any]]] = None,
    gsd_m: float = 0.25,
    z_change_thresh: float = 2.4,
    min_area_px: int = 16,
    normalize_hapke: bool = True,
) -> Dict[str, Any]:
    """
    Detect true physical surface changes between two co-registered lunar frames.

    Uses Hapke/cross-sun photometric normalization, robust median/MAD z-score
    radiometric residuals, and structural dissimilarity (1 - SSIM) so changes in
    solar azimuth do not cause spurious shadow false alarms.
    """
    a = _to_gray_u8(img_before)
    b = _to_gray_u8(img_after)
    if a.size == 0 or b.size == 0:
        return {
            "change_events": [],
            "change_count": 0,
            "changed_area_m2": 0.0,
            "changed_fraction_pct": 0.0,
            "anomaly_map": np.zeros((1, 1), dtype=np.float32),
            "change_mask": np.zeros((1, 1), dtype=np.uint8),
            "signed_delta_map": np.zeros((1, 1), dtype=np.float32),
            "norm_before": a,
            "norm_after": b,
            "illumination_telemetry": {},
        }

    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    a_crop = a[:h, :w]
    b_crop = b[:h, :w]

    illum_telem: Dict[str, Any] = {}
    if normalize_hapke and h >= 32 and w >= 32:
        try:
            norm_a, norm_b, illum_telem = apply_dual_pass_cross_sun_normalization(a_crop, b_crop)
        except Exception as exc:
            logger.debug("Cross-sun normalization fallback to single-frame Hapke inversion: %s", exc)
            norm_a = invert_hapke_to_albedo(a_crop)
            norm_b = invert_hapke_to_albedo(b_crop)
    else:
        norm_a, norm_b = a_crop.copy(), b_crop.copy()

    # Robust global gain/offset alignment between normalized epochs
    a_f = cv2.GaussianBlur(norm_a.astype(np.float32), (3, 3), 0.7)
    b_f = cv2.GaussianBlur(norm_b.astype(np.float32), (3, 3), 0.7)
    med_a, std_a = float(np.median(a_f)), float(np.std(a_f))
    med_b, std_b = float(np.median(b_f)), float(np.std(b_f))
    if std_a > 1e-3 and std_b > 1e-3:
        a_aligned = (a_f - med_a) * (std_b / std_a) + med_b
    else:
        a_aligned = a_f

    # Mask valid overlapping pixels (ignore black border regions)
    valid_overlap = (a_crop > 2) & (b_crop > 2)
    if np.sum(valid_overlap) < 32:
        valid_overlap = np.ones((h, w), dtype=bool)

    signed_diff = b_f - a_aligned
    abs_diff = np.abs(signed_diff)

    med_diff = float(np.median(abs_diff[valid_overlap]))
    mad_diff = float(np.median(np.abs(abs_diff[valid_overlap] - med_diff)))
    # Consistent scale estimator (floor prevents zero division on identical frames)
    sigma_rad = max(1.4826 * mad_diff, 4.0)
    z_rad = np.maximum(0.0, (abs_diff - med_diff) / sigma_rad)

    dissim = _local_ssim_dissimilarity(np.clip(a_aligned, 0, 255).astype(np.uint8), norm_b)
    med_dis = float(np.median(dissim[valid_overlap]))
    mad_dis = float(np.median(np.abs(dissim[valid_overlap] - med_dis)))
    sigma_dis = max(1.4826 * mad_dis, 0.04)
    z_dis = np.maximum(0.0, (dissim - med_dis) / sigma_dis)

    # Combined multi-signal z-score smoothed to reject isolated sensor hot pixels
    raw_anomaly = 0.65 * z_rad + 0.35 * z_dis
    anomaly_map = cv2.GaussianBlur(raw_anomaly.astype(np.float32), (5, 5), 1.1)
    anomaly_map = anomaly_map * valid_overlap.astype(np.float32)

    binary_mask = (anomaly_map >= float(z_change_thresh)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    new_craters = _match_new_craters(craters_before, craters_after)

    clean_mask = np.zeros_like(binary_mask)
    events: List[Dict[str, Any]] = []
    px_area_m2 = float(gsd_m * gsd_m)

    for lbl in range(1, num_labels):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < int(min_area_px):
            continue

        comp_mask = labels == lbl
        clean_mask[comp_mask] = 1

        cx = float(centroids[lbl, 0])
        cy = float(centroids[lbl, 1])
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        peak_z = float(np.max(anomaly_map[comp_mask]))
        mean_signed = float(np.mean(signed_diff[comp_mask]))
        eq_r_px = float(np.sqrt(area_px / np.pi))
        category = _classify_change_event(cx, cy, eq_r_px, mean_signed, new_craters)
        confidence = float(np.clip(0.5 + 0.1 * (peak_z - z_change_thresh), 0.55, 0.995))

        # Approximate outer polygon contour in pixels for GeoJSON / UI rendering
        contours, _ = cv2.findContours(comp_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly_px: List[List[float]] = []
        if contours:
            largest = max(contours, key=cv2.contourArea)
            eps = 0.03 * cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, eps, True)
            poly_px = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]

        events.append({
            "id": len(events) + 1,
            "category": category,
            "cx_px": round(cx, 1),
            "cy_px": round(cy, 1),
            "bbox_px": [x0, y0, x0 + bw, y0 + bh],
            "area_px": area_px,
            "area_m2": round(area_px * px_area_m2, 2),
            "eq_diameter_m": round(2.0 * eq_r_px * gsd_m, 2),
            "peak_z_score": round(peak_z, 2),
            "mean_radiometric_delta": round(mean_signed, 2),
            "confidence": round(confidence, 3),
            "polygon_px": poly_px,
        })

    # Rank largest / most confident surface changes first
    events.sort(key=lambda e: -(e["peak_z_score"] * np.sqrt(e["area_px"])))
    for idx, ev in enumerate(events):
        ev["id"] = idx + 1

    changed_px = int(np.sum(clean_mask > 0))
    total_valid_px = max(1, int(np.sum(valid_overlap)))

    return {
        "change_events": events,
        "change_count": len(events),
        "new_crater_count": sum(1 for e in events if e["category"] == "NEW_IMPACT_CRATER"),
        "changed_area_m2": round(changed_px * px_area_m2, 2),
        "changed_fraction_pct": round(100.0 * changed_px / total_valid_px, 3),
        "anomaly_map": anomaly_map,
        "change_mask": clean_mask,
        "signed_delta_map": signed_diff.astype(np.float32),
        "norm_before": norm_a,
        "norm_after": norm_b,
        "illumination_telemetry": illum_telem,
    }


def render_change_overlay(
    img_after: np.ndarray,
    change_result: Dict[str, Any],
) -> np.ndarray:
    """Render semi-transparent anomaly masks and classification badges on Epoch 2 image."""
    base_gray = _to_gray_u8(img_after)
    h, w = base_gray.shape[:2]
    vis = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2RGB)

    mask = change_result.get("change_mask")
    if isinstance(mask, np.ndarray) and mask.shape[:2] == (h, w):
        highlight = np.zeros_like(vis)
        highlight[mask > 0] = (239, 68, 68)
        vis = cv2.addWeighted(vis, 1.0, highlight, 0.35, 0)

    color_map = {
        "NEW_IMPACT_CRATER": (239, 68, 68),          # Red
        "FRESH_EJECTA_OR_DISTURBANCE": (56, 189, 248),  # Cyan
        "SHADOWED_PIT_OR_SLUMP": (245, 158, 11),      # Amber
        "REGOLITH_MORPHOLOGY_SHIFT": (16, 185, 129),  # Emerald
    }

    for ev in change_result.get("change_events", []):
        color = color_map.get(ev["category"], (239, 68, 68))
        x0, y0, x1, y1 = ev["bbox_px"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
        tag = f"#{ev['id']} {ev['category'][:10]} ({ev['area_m2']:.0f}m2)"
        cv2.putText(
            vis,
            tag,
            (x0, max(14, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


def export_changes_geojson(change_result: Dict[str, Any], gsd_m: float = 0.25) -> str:
    """Export detected multi-temporal surface change polygons as RFC 7946 GeoJSON."""
    features = []
    for ev in change_result.get("change_events", []):
        poly = ev.get("polygon_px", [])
        if len(poly) >= 3:
            coords_m = [[round(pt[0] * gsd_m, 3), round(-pt[1] * gsd_m, 3)] for pt in poly]
            coords_m.append(coords_m[0])
            geometry = {"type": "Polygon", "coordinates": [coords_m]}
        else:
            geometry = {
                "type": "Point",
                "coordinates": [round(ev["cx_px"] * gsd_m, 3), round(-ev["cy_px"] * gsd_m, 3)],
            }
        features.append({
            "type": "Feature",
            "geometry": geometry,
            "properties": {
                "id": ev["id"],
                "category": ev["category"],
                "area_m2": ev["area_m2"],
                "eq_diameter_m": ev["eq_diameter_m"],
                "peak_z_score": ev["peak_z_score"],
                "confidence": ev["confidence"],
            },
        })
    return json.dumps({"type": "FeatureCollection", "features": features}, indent=2)
