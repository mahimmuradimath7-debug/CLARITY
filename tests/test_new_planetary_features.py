"""Unit tests for all 6 new planetary science, navigation, and mosaic upgrades."""

import json
import math
import cv2
import numpy as np
from fastapi.testclient import TestClient


def _make_crater_dem(size: int = 96, depth_m: float = 45.0, rim_m: float = 12.0) -> np.ndarray:
    """Create a symmetric crater DEM surrounded by rough highlands."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy, r = size / 2.0, size / 2.0, size * 0.24
    d = np.hypot(xx - cx, yy - cy)
    dem = -depth_m * np.exp(-((d / r) ** 3)) + rim_m * np.exp(-(((d - r) / (0.22 * r)) ** 2))
    # Add secondary smaller craters for rich features
    for scx, scy, sr in [(size * 0.22, size * 0.22, 7.0), (size * 0.78, size * 0.78, 8.0), (size * 0.22, size * 0.78, 6.0)]:
        sd = np.hypot(xx - scx, yy - scy)
        dem -= 14.0 * np.exp(-((sd / sr) ** 2))
    return dem.astype(np.float32)


def test_change_detection_identifies_new_impact_crater():
    from src.evaluate.change_detection import detect_surface_changes, export_changes_geojson

    rng = np.random.default_rng(7)
    base = np.clip(110.0 + rng.normal(0, 4.0, (128, 128)), 0, 255).astype(np.uint8)
    for (cx, cy, r) in [(32, 32, 12), (96, 92, 14)]:
        yy, xx = np.mgrid[0:128, 0:128]
        d = np.hypot(xx - cx, yy - cy)
        base = np.clip(base.astype(np.float32) - 45.0 * np.exp(-(d / r) ** 3), 0, 255).astype(np.uint8)

    epoch2 = base.copy()
    # Inject new fresh impact crater + bright ejecta halo at (68, 64)
    yy, xx = np.mgrid[0:128, 0:128]
    d_new = np.hypot(xx - 68.0, yy - 64.0)
    epoch2 = np.clip(
        epoch2.astype(np.float32) + 85.0 * np.exp(-((d_new - 8.0) / 3.5) ** 2) - 55.0 * np.exp(-(d_new / 5.5) ** 2),
        0,
        255,
    ).astype(np.uint8)

    res = detect_surface_changes(
        base,
        epoch2,
        craters_before=[{"cx": 32, "cy": 32, "r": 12}, {"cx": 96, "cy": 92, "r": 14}],
        craters_after=[{"cx": 32, "cy": 32, "r": 12}, {"cx": 96, "cy": 92, "r": 14}, {"cx": 68, "cy": 64, "r": 8}],
        gsd_m=0.5,
        z_change_thresh=2.2,
        min_area_px=12,
        normalize_hapke=False,
    )
    assert res["change_count"] >= 1
    assert res["new_crater_count"] >= 1
    assert res["changed_area_m2"] > 0.0
    geojson_obj = json.loads(export_changes_geojson(res, gsd_m=0.5))
    assert geojson_obj["type"] == "FeatureCollection"
    assert len(geojson_obj["features"]) == res["change_count"]


def test_solar_illumination_psr_raytracer_polar_vs_equatorial():
    from src.features.solar_illumination import compute_illumination_and_psr_map

    dem = _make_crater_dem(size=64, depth_m=60.0, rim_m=15.0)
    polar = compute_illumination_and_psr_map(dem, gsd_m=10.0, latitude_deg=-88.0, n_azimuths=24, n_time_steps=36)
    equator = compute_illumination_and_psr_map(dem, gsd_m=10.0, latitude_deg=0.0, n_azimuths=24, n_time_steps=36)

    # Polar deep crater interior must trap permanent shadow with cold traps (<110 K), unlike equatorial sun
    assert polar["psr_area_pct"] > 0.0
    assert polar["cold_trap_area_pct"] > 0.0
    assert polar["mean_sunlight_pct"] < equator["mean_sunlight_pct"]
    assert float(polar["temperature_max_k"].min()) < 110.0


def test_rover_traverse_planner_avoids_crater_obstacle():
    from src.features.traverse_planner import plan_safe_rover_traverse, export_traverse_geojson

    # Build mostly flat DEM with a single steep barrier crater right in the middle
    dem = np.zeros((64, 64), dtype=np.float32)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    d = np.hypot(xx - 32.0, yy - 32.0)
    dem -= 80.0 * np.exp(-((d / 10.0) ** 3))

    res = plan_safe_rover_traverse(
        dem=dem,
        start_xy_px=(6, 32),
        goal_xy_px=(57, 32),
        gsd_m=5.0,
        max_slope_deg=12.0,
        craters=[{"cx": 32.0, "cy": 32.0, "r": 10.0}],
    )
    assert res["feasible"] is True
    assert res["max_slope_deg"] <= 12.0
    # Path must detour around the central crater rather than crossing straight through (32, 32)
    assert res["detour_ratio"] > 1.02
    assert not any(abs(x - 32) <= 4 and abs(y - 32) <= 4 for x, y in res["waypoints_px"])

    gj = json.loads(export_traverse_geojson(res))
    assert gj["features"][0]["geometry"]["type"] == "LineString"


def test_crater_constellation_localization_and_shadow_depth():
    from src.features.crater_constellation import (
        CraterConstellationIndex,
        estimate_crater_depths_from_shadows,
    )
    from src.evaluate.synthetic_benchmark import render_shaded_lunar_frame

    dem = _make_crater_dem(size=128, depth_m=50.0, rim_m=10.0)
    shaded = render_shaded_lunar_frame(dem, sun_az_deg=90.0, sun_el_deg=22.0, gsd_m=5.0)
    craters_in = [{"cx": 64.0, "cy": 64.0, "r": 30.0, "diameter_m": 300.0, "depth_m": 50.0}]
    updated, telem = estimate_crater_depths_from_shadows(shaded, craters_in, sun_az_deg=90.0, sun_el_deg=22.0, gsd_m=5.0)
    assert updated[0]["shadow_depth_m"] > 5.0
    assert telem["verified_craters"] == 1

    # Build Lost-in-Space reference constellation and recover known 25-degree rotation
    ref_craters = [
        {"cx": 60.0, "cy": 55.0, "r": 22.0},
        {"cx": 180.0, "cy": 70.0, "r": 18.0},
        {"cx": 110.0, "cy": 165.0, "r": 26.0},
        {"cx": 210.0, "cy": 195.0, "r": 14.0},
        {"cx": 50.0, "cy": 190.0, "r": 16.0},
    ]
    theta = math.radians(25.0)
    scale = 0.85
    tx, ty = 40.0, -15.0
    M_gt = np.array([
        [scale * math.cos(theta), -scale * math.sin(theta), tx],
        [scale * math.sin(theta), scale * math.cos(theta), ty],
    ], dtype=np.float32)

    q_pts_arr = cv2.transform(
        np.array([[c["cx"], c["cy"]] for c in ref_craters], dtype=np.float32).reshape(-1, 1, 2),
        M_gt,
    ).reshape(-1, 2)
    query_craters = [
        {"cx": float(q_pts_arr[i, 0]), "cy": float(q_pts_arr[i, 1]), "r": float(ref_craters[i]["r"] * scale)}
        for i in range(len(ref_craters))
    ]

    indexer = CraterConstellationIndex()
    n_tris = indexer.build_from_craters(ref_craters, region_name="Test Quadrangle", gsd_m=1.0, center_lat_deg=-43.3, center_lon_deg=-11.3)
    assert n_tris >= 4
    loc = indexer.localize(query_craters, desc_tol=0.12, ransac_reproj_px=6.0)
    assert loc["matched"] is True
    assert loc["inlier_craters"] >= 4
    assert abs(loc["rotation_deg"] - (-25.0)) < 2.0


def test_mosaic_v2_bundle_adjustment_and_gain_leveling():
    from src.mosaic import MosaicEngine

    rng = np.random.default_rng(12)
    base_canvas = np.clip(120.0 + rng.normal(0, 12.0, (160, 240)), 15, 245).astype(np.uint8)
    for cx, cy, r in [(50, 50, 14), (105, 85, 16), (160, 55, 12), (195, 110, 15), (75, 120, 11), (140, 125, 13)]:
        cv2.circle(base_canvas, (cx, cy), r, 210, 2)
        cv2.circle(base_canvas, (cx + 2, cy + 2), max(4, r // 2), 45, -1)

    strip1 = base_canvas[:, :150].copy()
    strip2 = base_canvas[:, 45:195].copy()
    strip3 = np.clip(base_canvas[:, 90:240].astype(np.float32) * 0.80, 0, 255).astype(np.uint8)

    eng = MosaicEngine()
    eng.add_image(strip1, "strip_1")
    eng.add_image(strip2, "strip_2")
    eng.add_image(strip3, "strip_3")

    mosaic, meta = eng.compute_mosaic(base_idx=0, global_ba=True, multiband_blend=True, gain_compensate=True)
    assert meta["success"] is True
    assert meta["count"] == 3
    assert mosaic.shape[1] >= 200
    assert meta["multiband_blended"] is True


def test_cross_sun_synthetic_gt_benchmark():
    from src.evaluate.synthetic_benchmark import generate_cross_sun_gt_pair, evaluate_matcher_on_cross_sun_gt

    dem = _make_crater_dem(size=256, depth_m=45.0, rim_m=14.0)
    rng = np.random.default_rng(9)
    albedo = np.clip(0.55 + 0.14 * rng.standard_normal((256, 256)), 0.1, 0.95).astype(np.float32)
    bundle = generate_cross_sun_gt_pair(
        dem, albedo=albedo, src_sun_az=65.0, ref_sun_az=245.0, shift_xy=(12.0, -8.0), rotation_deg=3.0, scale=1.02, out_size=256
    )
    assert bundle["delta_azimuth_deg"] == 180.0
    assert len(bundle["gt_pts_src"]) >= 25

    res = evaluate_matcher_on_cross_sun_gt(bundle, matcher_type="rootsift", use_cross_sun_norm=True)
    assert res["raw_matches"] >= 4
    assert res["delta_azimuth_deg"] == 180.0


def test_fastapi_science_router_endpoints():
    from api.main import app

    client = TestClient(app)
    dem = _make_crater_dem(size=32, depth_m=30.0, rim_m=8.0)

    resp_psr = client.post("/api/v1/science/psr-illumination", json={"dem_matrix": dem.tolist(), "gsd_m": 10.0, "latitude_deg": -88.0})
    assert resp_psr.status_code == 200
    assert resp_psr.json()["psr_area_pct"] > 0.0

    flat = np.zeros((24, 24), dtype=np.float32)
    resp_tr = client.post("/api/v1/science/traverse", json={"dem_matrix": flat.tolist(), "start_xy_px": [2, 2], "goal_xy_px": [20, 20], "gsd_m": 5.0})
    assert resp_tr.status_code == 200
    assert resp_tr.json()["feasible"] is True
