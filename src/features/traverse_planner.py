"""
Autonomous Lunar Rover Traverse & Landing Corridor Pathfinder
==============================================================
ISRO LunarFusion Co-Registration Suite — Surface Mobility & Navigation

Fuses calibrated 3D DEM slope gradients, YOLO11/SAM2 crater exclusion buffers,
and Landing Safety Index (LSI) maps into an 8-connected A* optimal pathfinder
between any touchdown landing pad and science target region.
"""

from __future__ import annotations

import heapq
import json
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _rasterize_crater_barriers(
    dem_shape: Tuple[int, int],
    craters: Optional[List[Any]],
    img_shape: Optional[Tuple[int, int]] = None,
    crater_buffer_scale: float = 1.15,
) -> np.ndarray:
    """Build a boolean exclusion mask on the DEM grid covering hazardous crater interiors."""
    dh, dw = dem_shape
    mask = np.zeros((dh, dw), dtype=bool)
    if not craters:
        return mask

    ih, iw = img_shape if img_shape is not None else (dh, dw)
    sx = dw / max(1.0, float(iw))
    sy = dh / max(1.0, float(ih))
    yy, xx = np.mgrid[0:dh, 0:dw]

    for c in craters:
        if isinstance(c, dict):
            cx = float(c.get("cx", 0.0)) * sx
            cy = float(c.get("cy", 0.0)) * sy
            r = float(c.get("r", 8.0)) * ((sx + sy) * 0.5)
        elif isinstance(c, (list, tuple)) and len(c) >= 3:
            cx = float(c[0]) * sx
            cy = float(c[1]) * sy
            r = float(c[2]) * ((sx + sy) * 0.5)
        else:
            continue

        r_eff = max(1.5, r * float(crater_buffer_scale))
        dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
        mask |= dist_sq <= (r_eff ** 2)
    return mask


def _run_astar_costmap(
    z: np.ndarray,
    slope_deg: np.ndarray,
    cost_map: np.ndarray,
    blocked: np.ndarray,
    start_rc: Tuple[int, int],
    goal_rc: Tuple[int, int],
    gsd_m: float,
) -> Optional[List[Tuple[int, int]]]:
    """8-connected A* shortest weighted trajectory search over a DEM cost surface."""
    h, w = z.shape
    sr, sc = start_rc
    gr, gc = goal_rc

    if blocked[sr, sc] or blocked[gr, gc]:
        return None

    # Precomputed 8-neighbor offsets and Euclidean planar lengths in cells
    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
    ]

    g_score = np.full((h, w), np.inf, dtype=np.float64)
    g_score[sr, sc] = 0.0

    # Store parent row/col as integer indices (-1 = unset)
    parent_r = np.full((h, w), -1, dtype=np.int32)
    parent_c = np.full((h, w), -1, dtype=np.int32)

    heap: List[Tuple[float, int, int]] = [(math.hypot(gr - sr, gc - sc) * gsd_m, sr, sc)]
    visited = np.zeros((h, w), dtype=bool)

    while heap:
        _, r, c = heapq.heappop(heap)
        if visited[r, c]:
            continue
        if (r, c) == (gr, gc):
            # Reconstruct path
            path: List[Tuple[int, int]] = []
            cr, cc = gr, gc
            while cr != -1 and cc != -1:
                path.append((cr, cc))
                if (cr, cc) == (sr, sc):
                    break
                pr, pc = int(parent_r[cr, cc]), int(parent_c[cr, cc])
                cr, cc = pr, pc
            path.reverse()
            return path

        visited[r, c] = True
        z_cur = float(z[r, c])
        g_cur = float(g_score[r, c])

        for dr, dc, step_cells in neighbors:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= h or nc < 0 or nc >= w or visited[nr, nc] or blocked[nr, nc]:
                continue

            step_dist_m = step_cells * gsd_m
            dz = max(0.0, float(z[nr, nc]) - z_cur)
            terrain_mult = 0.5 * (float(cost_map[r, c]) + float(cost_map[nr, nc]))
            # Traversal energy cost = metric distance * terrain difficulty + uphill penalty
            step_cost = step_dist_m * terrain_mult + 0.35 * dz

            tentative_g = g_cur + step_cost
            if tentative_g < g_score[nr, nc]:
                g_score[nr, nc] = tentative_g
                parent_r[nr, nc] = r
                parent_c[nr, nc] = c
                h_est = math.hypot(gr - nr, gc - nc) * gsd_m
                heapq.heappush(heap, (tentative_g + h_est, nr, nc))

    return None


def plan_safe_rover_traverse(
    dem: np.ndarray,
    start_xy_px: Tuple[int, int],
    goal_xy_px: Tuple[int, int],
    gsd_m: float = 5.0,
    max_slope_deg: float = 12.0,
    craters: Optional[List[Any]] = None,
    safety_map: Optional[np.ndarray] = None,
    img_shape: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """
    Compute the lowest-energy, slope-constrained rover traverse path from a
    Touchdown Landing Site to a target Science ROI on a 3D Lunar DEM.
    """
    z = np.asarray(dem, dtype=np.float32)
    h, w = z.shape[:2]
    safe_gsd = max(float(gsd_m), 0.1)

    sx_px = int(np.clip(round(start_xy_px[0]), 0, w - 1))
    sy_px = int(np.clip(round(start_xy_px[1]), 0, h - 1))
    gx_px = int(np.clip(round(goal_xy_px[0]), 0, w - 1))
    gy_px = int(np.clip(round(goal_xy_px[1]), 0, h - 1))

    gy, gx = np.gradient(z, safe_gsd, safe_gsd)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)

    # Smooth multiplier favoring flat regolith + high landing safety zones
    cost_map = 1.0 + 3.0 * np.square(slope / max(float(max_slope_deg), 1.0))
    if safety_map is not None and safety_map.shape[:2] == (h, w):
        s_norm = np.clip(safety_map.astype(np.float32) / 100.0, 0.0, 1.0)
        cost_map += 2.0 * (1.0 - s_norm)

    crater_mask = _rasterize_crater_barriers((h, w), craters, img_shape=img_shape, crater_buffer_scale=1.10)

    # Carve small 2-pixel entry pads around start/goal so science rims inside edges stay reachable
    for px, py in ((sx_px, sy_px), (gx_px, gy_px)):
        r0, r1 = max(0, py - 1), min(h, py + 2)
        c0, c1 = max(0, px - 1), min(w, px + 2)
        crater_mask[r0:r1, c0:c1] = False

    # Pass 1: Strict slope + crater clearance constraint
    strict_blocked = (slope > float(max_slope_deg)) | crater_mask
    strict_blocked[sy_px, sx_px] = False
    strict_blocked[gy_px, gx_px] = False

    path_rc = _run_astar_costmap(z, slope, cost_map, strict_blocked, (sy_px, sx_px), (gy_px, gx_px), safe_gsd)
    feasible = path_rc is not None
    used_relaxed = False

    # Pass 2: Emergency Contingency (relaxes slope ceiling to 1.5x with heavy penalty)
    if path_rc is None:
        used_relaxed = True
        abort_slope = max(float(max_slope_deg) * 1.5, 22.0)
        contingency_cost = cost_map + np.where(slope > float(max_slope_deg), 25.0, 0.0) + np.where(crater_mask, 40.0, 0.0)
        hard_blocked = slope > abort_slope
        hard_blocked[sy_px, sx_px] = False
        hard_blocked[gy_px, gx_px] = False
        path_rc = _run_astar_costmap(z, slope, contingency_cost, hard_blocked, (sy_px, sx_px), (gy_px, gx_px), safe_gsd)
        feasible = path_rc is not None and not np.any([slope[r, c] > float(max_slope_deg) for r, c in path_rc])

    if not path_rc:
        # Final fallback direct line telemetry so caller receives structured error
        direct_dist = math.hypot((gx_px - sx_px) * safe_gsd, (gy_px - sy_px) * safe_gsd)
        return {
            "feasible": False,
            "used_relaxed_slope": True,
            "waypoints_px": [(sx_px, sy_px), (gx_px, gy_px)],
            "waypoints_m": [(sx_px * safe_gsd, sy_px * safe_gsd), (gx_px * safe_gsd, gy_px * safe_gsd)],
            "total_distance_m": round(direct_dist, 1),
            "direct_distance_m": round(direct_dist, 1),
            "detour_ratio": 1.0,
            "elevation_gain_m": 0.0,
            "elevation_loss_m": 0.0,
            "max_slope_deg": round(float(max(slope[sy_px, sx_px], slope[gy_px, gx_px])), 1),
            "mean_slope_deg": round(float(np.mean([slope[sy_px, sx_px], slope[gy_px, gx_px]])), 1),
            "elevation_profile": [float(z[sy_px, sx_px]), float(z[gy_px, gx_px])],
            "slope_profile": [float(slope[sy_px, sx_px]), float(slope[gy_px, gx_px])],
            "distance_profile_m": [0.0, round(direct_dist, 1)],
            "hazard_barrier_mask": strict_blocked.astype(np.uint8),
        }

    waypoints_px = [(int(c), int(r)) for r, c in path_rc]
    waypoints_m = [(round(c * safe_gsd, 2), round(r * safe_gsd, 2)) for r, c in path_rc]

    cum_dist = [0.0]
    elev_gain = 0.0
    elev_loss = 0.0
    elev_prof = [float(z[path_rc[0][0], path_rc[0][1]])]
    slope_prof = [float(slope[path_rc[0][0], path_rc[0][1]])]

    for i in range(1, len(path_rc)):
        r0, c0 = path_rc[i - 1]
        r1, c1 = path_rc[i]
        step_m = math.hypot((c1 - c0) * safe_gsd, (r1 - r0) * safe_gsd)
        cum_dist.append(round(cum_dist[-1] + step_m, 2))
        dz = float(z[r1, c1]) - float(z[r0, c0])
        if dz > 0:
            elev_gain += dz
        else:
            elev_loss += abs(dz)
        elev_prof.append(round(float(z[r1, c1]), 2))
        slope_prof.append(round(float(slope[r1, c1]), 2))

    total_dist = cum_dist[-1]
    direct_dist = max(0.1, math.hypot((gx_px - sx_px) * safe_gsd, (gy_px - sy_px) * safe_gsd))

    return {
        "feasible": feasible,
        "used_relaxed_slope": used_relaxed,
        "waypoints_px": waypoints_px,
        "waypoints_m": waypoints_m,
        "total_distance_m": round(total_dist, 1),
        "direct_distance_m": round(direct_dist, 1),
        "detour_ratio": round(total_dist / direct_dist, 2),
        "elevation_gain_m": round(elev_gain, 1),
        "elevation_loss_m": round(elev_loss, 1),
        "max_slope_deg": round(float(max(slope_prof)), 1),
        "mean_slope_deg": round(float(np.mean(slope_prof)), 1),
        "elevation_profile": elev_prof,
        "slope_profile": slope_prof,
        "distance_profile_m": cum_dist,
        "hazard_barrier_mask": strict_blocked.astype(np.uint8),
    }


def render_traverse_overlay(
    ref_img: np.ndarray,
    traverse_result: Dict[str, Any],
    dem_shape: Tuple[int, int],
) -> np.ndarray:
    """Render hazard barriers and the optimal rover trajectory over the optical reference frame."""
    arr = np.asarray(ref_img)
    if arr.ndim == 2:
        vis = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif arr.shape[2] == 4:
        vis = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGBA2RGB)
    else:
        vis = arr.astype(np.uint8).copy()

    ih, iw = vis.shape[:2]
    dh, dw = dem_shape
    sx = iw / max(1.0, float(dw))
    sy = ih / max(1.0, float(dh))

    barrier = traverse_result.get("hazard_barrier_mask")
    if isinstance(barrier, np.ndarray) and barrier.shape[:2] == (dh, dw):
        barrier_big = cv2.resize(barrier.astype(np.uint8), (iw, ih), interpolation=cv2.INTER_NEAREST)
        red_mask = np.zeros_like(vis)
        red_mask[barrier_big > 0] = (239, 68, 68)
        vis = cv2.addWeighted(vis, 1.0, red_mask, 0.28, 0)

    pts = traverse_result.get("waypoints_px", [])
    if len(pts) >= 2:
        scaled = [(int(round(x * sx)), int(round(y * sy))) for x, y in pts]
        route_color = (16, 185, 129) if traverse_result.get("feasible", False) else (245, 158, 11)
        for p1, p2 in zip(scaled[:-1], scaled[1:]):
            cv2.line(vis, p1, p2, route_color, 3, cv2.LINE_AA)

        # Start marker (Landing Pad = Cyan) and Goal marker (Science ROI = Amber/Gold)
        p_start = scaled[0]
        p_goal = scaled[-1]
        cv2.circle(vis, p_start, 8, (56, 189, 248), -1)
        cv2.circle(vis, p_start, 9, (255, 255, 255), 2)
        cv2.putText(vis, "LANDING", (p_start[0] + 10, max(16, p_start[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1, cv2.LINE_AA)

        cv2.circle(vis, p_goal, 8, (250, 204, 21), -1)
        cv2.circle(vis, p_goal, 9, (255, 255, 255), 2)
        cv2.putText(vis, "SCIENCE ROI", (p_goal[0] + 10, max(16, p_goal[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (250, 204, 21), 1, cv2.LINE_AA)

    return vis


def export_traverse_geojson(traverse_result: Dict[str, Any]) -> str:
    """Export rover traverse waypoints as an RFC 7946 LineString GeoJSON."""
    coords_m = [[round(x, 2), round(-y, 2)] for x, y in traverse_result.get("waypoints_m", [])]
    payload = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords_m},
            "properties": {
                "feasible": traverse_result.get("feasible", False),
                "total_distance_m": traverse_result.get("total_distance_m", 0.0),
                "elevation_gain_m": traverse_result.get("elevation_gain_m", 0.0),
                "max_slope_deg": traverse_result.get("max_slope_deg", 0.0),
                "mean_slope_deg": traverse_result.get("mean_slope_deg", 0.0),
            },
        }],
    }
    return json.dumps(payload, indent=2)
