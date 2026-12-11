"""
Lunar Solar Illumination & Water-Ice PSR Ray-Tracer
====================================================
ISRO LunarFusion Co-Registration Suite — Topographic Insolation & Cold-Trap Analysis

Vectorized directional horizon ray-marching over calibrated 3D Digital Elevation Models
(DEMs) to simulate solar illumination across an entire lunar synodic cycle:
  - Horizon elevation profiles along N azimuth rays per pixel
  - Spherical solar ephemeris sweeping hour angles at target lunar latitude & obliquity
  - Sunlight fraction map (0-100%) separating Permanently Shadowed Regions (PSRs) from
    Peaks of Eternal Light
  - Radiative equilibrium peak temperature estimate (K) flagging ice cold traps (< 110 K)
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def compute_horizon_elevation_angles(
    dem: np.ndarray,
    gsd_m: float = 5.0,
    n_azimuths: int = 36,
    max_radius_px: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute maximum terrain horizon elevation angle (degrees) along `n_azimuths` directions.

    Azimuth convention: 0° = North (-y), 90° = East (+x), 180° = South (+y), 270° = West (-x).

    Returns
    -------
    azimuths_deg : (n_azimuths,) ndarray
    horizon_deg  : (n_azimuths, H, W) float32 ndarray of obstruction angles in [-90, 90].
    """
    z = np.asarray(dem, dtype=np.float32)
    h, w = z.shape[:2]
    n_az = max(4, int(n_azimuths))
    r_max = int(max_radius_px) if max_radius_px is not None else max(8, int(max(h, w) * 0.75))

    azimuths_deg = np.linspace(0.0, 360.0, n_az, endpoint=False, dtype=np.float32)
    horizon_deg = np.zeros((n_az, h, w), dtype=np.float32)
    safe_gsd = max(float(gsd_m), 1e-3)

    for k, az in enumerate(azimuths_deg):
        rad = math.radians(float(az))
        dx = math.sin(rad)
        dy = -math.cos(rad)

        max_tan = np.full((h, w), -1.0, dtype=np.float32)  # floor below local horizontal
        visited_offsets = set()

        for step in range(1, r_max + 1):
            sx = int(round(step * dx))
            sy = int(round(step * dy))
            if (sx, sy) == (0, 0) or (sx, sy) in visited_offsets:
                continue
            visited_offsets.add((sx, sy))

            if abs(sx) >= w or abs(sy) >= h:
                break

            dist_m = math.hypot(sx, sy) * safe_gsd

            # Source pixel p inspects neighbor terrain p + (sx, sy) along sun ray
            y0_s = max(0, -sy)
            y1_s = h - max(0, sy)
            x0_s = max(0, -sx)
            x1_s = w - max(0, sx)

            y0_t = max(0, sy)
            y1_t = h - max(0, -sy)
            x0_t = max(0, sx)
            x1_t = w - max(0, -sx)

            dz = z[y0_t:y1_t, x0_t:x1_t] - z[y0_s:y1_s, x0_s:x1_s]
            tan_ang = dz / dist_m
            np.maximum(max_tan[y0_s:y1_s, x0_s:x1_s], tan_ang, out=max_tan[y0_s:y1_s, x0_s:x1_s])

        horizon_deg[k] = np.degrees(np.arctan(max_tan))

    return azimuths_deg, horizon_deg


def _solar_position_lunar(
    hour_angle_rad: float,
    latitude_deg: float,
    declination_deg: float,
) -> Tuple[float, float]:
    """Return (solar_elevation_deg, solar_azimuth_deg) on an airless lunar sphere."""
    lat = math.radians(float(latitude_deg))
    dec = math.radians(float(declination_deg))

    sin_el = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(hour_angle_rad)
    sin_el = max(-1.0, min(1.0, sin_el))
    el_rad = math.asin(sin_el)

    # Azimuth clockwise from North
    y_term = -math.cos(dec) * math.sin(hour_angle_rad)
    x_term = math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(hour_angle_rad)
    az_deg = math.degrees(math.atan2(y_term, x_term)) % 360.0
    return math.degrees(el_rad), az_deg


def compute_illumination_and_psr_map(
    dem: np.ndarray,
    gsd_m: float = 5.0,
    latitude_deg: float = -86.5,
    solar_obliquity_deg: float = 1.54,
    n_azimuths: int = 36,
    n_time_steps: int = 72,
    psr_threshold_pct: float = 2.0,
    peak_light_threshold_pct: float = 70.0,
) -> Dict[str, Any]:
    """
    Simulate seasonal synodic illumination over a 3D lunar DEM and detect PSRs.

    At polar latitudes (e.g., Chandrayaan-3 / Shackleton -85° to -89°), solar elevation
    stays near the horizon (+/-1.54° lunar obliquity), allowing deep craters to form
    Permanently Shadowed Regions (PSRs) with volatile water-ice cold traps (< 110 K).
    """
    z = np.asarray(dem, dtype=np.float32)
    h, w = z.shape[:2]
    if h < 4 or w < 4:
        empty_f = np.zeros((h, w), dtype=np.float32)
        empty_u8 = np.zeros((h, w), dtype=np.uint8)
        return {
            "sunlight_fraction_pct": empty_f,
            "horizon_mean_deg": empty_f,
            "temperature_max_k": np.full((h, w), 40.0, dtype=np.float32),
            "psr_mask": empty_u8,
            "eternal_light_mask": empty_u8,
            "cold_trap_mask": empty_u8,
            "psr_area_pct": 0.0,
            "cold_trap_area_pct": 0.0,
            "peak_light_pct": 0.0,
            "mean_sunlight_pct": 0.0,
            "psr_zones": [],
        }

    azimuths_deg, horizon_deg = compute_horizon_elevation_angles(
        z, gsd_m=gsd_m, n_azimuths=n_azimuths
    )

    # Local surface unit normals for radiative cosine heating calculation
    gy, gx = np.gradient(z, gsd_m, gsd_m)
    norm_len = np.sqrt(gx * gx + gy * gy + 1.0)
    nx = -gx / norm_len
    ny = -gy / norm_len
    nz = 1.0 / norm_len

    hour_angles = np.linspace(0.0, 2.0 * math.pi, n_time_steps, endpoint=False)
    # Sample winter, equinox, and summer obliquities across lunar precession
    declinations = (-abs(solar_obliquity_deg), 0.0, abs(solar_obliquity_deg))

    lit_accum = np.zeros((h, w), dtype=np.float32)
    cos_i_max = np.zeros((h, w), dtype=np.float32)
    total_samples = 0

    az_step = 360.0 / float(len(azimuths_deg))

    for dec in declinations:
        for omega in hour_angles:
            sun_el_deg, sun_az_deg = _solar_position_lunar(omega, latitude_deg, dec)
            total_samples += 1

            # Below global spherical horizon (lunar night)
            if sun_el_deg <= -0.266:  # Solar angular radius correction (0.533° / 2)
                continue

            # Nearest azimuth horizon sector with linear interpolation would be marginal;
            # 10° sector resolution with finite 0.266° solar disk angular radius captures ridges accurately
            k_bin = int(round(sun_az_deg / az_step)) % len(azimuths_deg)
            local_horizon = horizon_deg[k_bin]

            # Sun visible if center + solar angular disk radius clears terrain crest
            unobstructed = (sun_el_deg + 0.266) > local_horizon
            lit_accum += unobstructed.astype(np.float32)

            if np.any(unobstructed):
                el_rad = math.radians(max(0.0, sun_el_deg))
                az_rad = math.radians(sun_az_deg)
                # Sun vector pointing toward Sun: east=+x, north=-y, up=+z
                sx_vec = math.cos(el_rad) * math.sin(az_rad)
                sy_vec = -math.cos(el_rad) * math.cos(az_rad)
                sz_vec = math.sin(el_rad)
                cos_i = np.maximum(0.0, nx * sx_vec + ny * sy_vec + nz * sz_vec)
                cos_i = np.where(unobstructed, cos_i, 0.0)
                np.maximum(cos_i_max, cos_i, out=cos_i_max)

    sunlight_pct = (lit_accum / max(1, total_samples)) * 100.0
    horizon_mean = np.mean(np.maximum(0.0, horizon_deg), axis=0).astype(np.float32)

    # Lunar bolometric equilibrium temperature scaling:
    # Direct nadir at 1 AU yields T_sub ~ 390 K; indirect crater bounce + regolith heat ~ 42 K floor
    t_eq = 390.0 * np.power(np.clip(cos_i_max, 0.0, 1.0), 0.25)
    # Approximate secondary infrared scatter warming inside shallow shadowed bowls
    scatter_warm = 28.0 + 35.0 * (sunlight_pct / 100.0)
    temp_max_k = np.maximum(t_eq, np.minimum(108.0, scatter_warm + 12.0)).astype(np.float32)

    psr_mask = (sunlight_pct <= float(psr_threshold_pct)).astype(np.uint8)
    eternal_light_mask = (sunlight_pct >= float(peak_light_threshold_pct)).astype(np.uint8)
    cold_trap_mask = ((psr_mask > 0) & (temp_max_k < 110.0)).astype(np.uint8)

    # Extract connected PSR basins with metric coordinates
    n_lbl, lbl_map, stats, centroids = cv2.connectedComponentsWithStats(psr_mask, connectivity=8)
    psr_zones: List[Dict[str, Any]] = []
    px_area_m2 = float(gsd_m * gsd_m)

    for lbl in range(1, n_lbl):
        area_px = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_px < 4:
            continue
        comp = lbl_map == lbl
        mean_t = float(np.mean(temp_max_k[comp]))
        mean_elev = float(np.mean(z[comp]))
        psr_zones.append({
            "zone_id": f"PSR-{len(psr_zones) + 1:02d}",
            "cx_m": round(float(centroids[lbl, 0]) * gsd_m, 1),
            "cy_m": round(float(centroids[lbl, 1]) * gsd_m, 1),
            "area_m2": round(area_px * px_area_m2, 1),
            "mean_temp_max_k": round(mean_t, 1),
            "mean_elevation_m": round(mean_elev, 1),
            "ice_stability": "VOLATILE COLD TRAP (<110K)" if mean_t < 110.0 else "SEASONAL SHADOW",
        })

    psr_zones.sort(key=lambda item: -item["area_m2"])
    for i, zone in enumerate(psr_zones):
        zone["zone_id"] = f"PSR-{i + 1:02d}"

    return {
        "sunlight_fraction_pct": sunlight_pct.astype(np.float32),
        "horizon_mean_deg": horizon_mean,
        "temperature_max_k": temp_max_k,
        "psr_mask": psr_mask,
        "eternal_light_mask": eternal_light_mask,
        "cold_trap_mask": cold_trap_mask,
        "psr_area_pct": round(float(np.mean(psr_mask) * 100.0), 2),
        "cold_trap_area_pct": round(float(np.mean(cold_trap_mask) * 100.0), 2),
        "peak_light_pct": round(float(np.mean(eternal_light_mask) * 100.0), 2),
        "mean_sunlight_pct": round(float(np.mean(sunlight_pct)), 2),
        "psr_zones": psr_zones[:12],
    }
