"""
Planetary Science & Autonomous Surface Endpoints
================================================
ISRO LunarFusion Co-Registration Suite — Change Detection, PSR Solar, Traverse & Localization
"""

import os
from typing import List, Optional, Tuple
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.pipeline import robust_read
from src.evaluate.change_detection import detect_surface_changes
from src.features.solar_illumination import compute_illumination_and_psr_map
from src.features.traverse_planner import plan_safe_rover_traverse
from src.features.crater_constellation import (
    CraterConstellationIndex,
    estimate_crater_depths_from_shadows,
)

router = APIRouter(prefix="/api/v1/science", tags=["Planetary Science"])


class ChangeDetectRequest(BaseModel):
    before_path: str
    after_path: str
    gsd_m: float = 0.25
    z_thresh: float = 2.4
    min_area_px: int = 16
    normalize_hapke: bool = True


class SolarPSRRequest(BaseModel):
    dem_matrix: Optional[List[List[float]]] = None
    image_path: Optional[str] = None
    gsd_m: float = 5.0
    latitude_deg: float = -86.5


class TraverseRequest(BaseModel):
    dem_matrix: List[List[float]]
    start_xy_px: Tuple[int, int]
    goal_xy_px: Tuple[int, int]
    gsd_m: float = 5.0
    max_slope_deg: float = 12.0


class CraterLocalizeRequest(BaseModel):
    query_craters: List[dict]
    reference_craters: List[dict]
    region_name: str = "Indexed Reference"
    gsd_m: float = 0.25
    desc_tol: float = 0.14


@router.post("/change-detect")
async def api_change_detect(req: ChangeDetectRequest):
    if not os.path.exists(req.before_path) or not os.path.exists(req.after_path):
        raise HTTPException(status_code=404, detail="Input image path does not exist.")
    img_a = robust_read(req.before_path, max_dim=1024)
    img_b = robust_read(req.after_path, max_dim=1024)
    res = detect_surface_changes(
        img_a,
        img_b,
        gsd_m=req.gsd_m,
        z_change_thresh=req.z_thresh,
        min_area_px=req.min_area_px,
        normalize_hapke=req.normalize_hapke,
    )
    return {
        "change_count": res["change_count"],
        "new_crater_count": res.get("new_crater_count", 0),
        "changed_area_m2": res["changed_area_m2"],
        "changed_fraction_pct": res["changed_fraction_pct"],
        "change_events": res["change_events"],
    }


@router.post("/psr-illumination")
async def api_psr_illumination(req: SolarPSRRequest):
    if req.dem_matrix is not None:
        dem = np.asarray(req.dem_matrix, dtype=np.float32)
    elif req.image_path and os.path.exists(req.image_path):
        from src.features.dem_builder import compute_photoclinometry_sfs
        img = robust_read(req.image_path, max_dim=128)
        dem = compute_photoclinometry_sfs(img.astype(np.float32), gsd_m=req.gsd_m)
    else:
        raise HTTPException(status_code=400, detail="Provide dem_matrix or valid image_path.")

    out = compute_illumination_and_psr_map(
        dem,
        gsd_m=req.gsd_m,
        latitude_deg=req.latitude_deg,
    )
    return {
        "psr_area_pct": out["psr_area_pct"],
        "cold_trap_area_pct": out["cold_trap_area_pct"],
        "peak_light_pct": out["peak_light_pct"],
        "mean_sunlight_pct": out["mean_sunlight_pct"],
        "psr_zones": out["psr_zones"],
    }


@router.post("/traverse")
async def api_plan_traverse(req: TraverseRequest):
    dem = np.asarray(req.dem_matrix, dtype=np.float32)
    res = plan_safe_rover_traverse(
        dem,
        start_xy_px=req.start_xy_px,
        goal_xy_px=req.goal_xy_px,
        gsd_m=req.gsd_m,
        max_slope_deg=req.max_slope_deg,
    )
    return {
        "feasible": res["feasible"],
        "total_distance_m": res["total_distance_m"],
        "direct_distance_m": res["direct_distance_m"],
        "elevation_gain_m": res["elevation_gain_m"],
        "max_slope_deg": res["max_slope_deg"],
        "waypoints_m": res["waypoints_m"],
    }


@router.post("/crater-localize")
async def api_crater_localize(req: CraterLocalizeRequest):
    indexer = CraterConstellationIndex()
    indexer.build_from_craters(req.reference_craters, region_name=req.region_name, gsd_m=req.gsd_m)
    return indexer.localize(req.query_craters, desc_tol=req.desc_tol)
