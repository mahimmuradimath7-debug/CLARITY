from __future__ import annotations
"""Screen 06: Multi-Image Mosaic v2, Lost-in-Space Georeferencer, and Triplet Closure."""
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from config import GSD_REF, PRESETS
from components.header import sample_badge
import services


def render() -> None:
    st.title("Multi-Scene Mosaic, Constellation Georeferencing & Closure")
    st.caption("Global N-view bundle-adjusted strip mosaicking, invariant crater constellation localization, and 3-frame loop closure validation.")

    res = st.session_state.get("result")
    sample_badge(res)

    tab_mos, tab_loc, tab_trip = st.tabs([
        ":material/auto_awesome_mosaic: Global Mosaic v2 (Bundle Adjustment)",
        ":material/explore: Lost-in-Space Crater Georeferencer",
        ":material/loop: Triplet Cycle-Closure Validator",
    ])

    # ---------------- 1. MOSAIC ENGINE V2 ----------------
    with tab_mos:
        with st.container(border=True):
            st.subheader("Continuous lunar strip mosaic synthesizer", anchor=False)
            st.caption("All-pairs RootSIFT matching with joint Huber Levenberg-Marquardt Bundle Adjustment, radiometric gain compensation, and Laplacian pyramid blending.")

            datasets = services.discover_local_lunar_datasets()
            uploads = st.file_uploader(
                "Upload 2 or more overlapping strips (optional — overrides dataset picker)",
                type=["png", "jpg", "tif", "tiff", "img"],
                accept_multiple_files=True,
                key="mosaic_uploads",
            )

            mc1, mc2, mc3 = st.columns(3)
            use_ba = mc1.toggle("Global bundle adjustment", value=True, key="mosaic_ba")
            use_gain = mc2.toggle("Radiometric gain leveling", value=True, key="mosaic_gain")
            use_mb = mc3.toggle("Multi-band pyramid blend", value=True, key="mosaic_mb")

            selected_paths = []
            if not uploads and datasets:
                labels = [d["label"] for d in datasets]
                chosen = st.multiselect(
                    "Select >= 2 local orbital frames to stitch (defaults to preset pair if left empty)",
                    options=range(len(labels)),
                    default=[],
                    format_func=lambda i: labels[i],
                    key="mosaic_pick",
                )
                selected_paths = [(datasets[i]["name"], datasets[i]["path"]) for i in chosen]

            if st.button("Synthesize global mosaic", type="primary", icon=":material/auto_awesome_mosaic:"):
                named_imgs = []
                if uploads and len(uploads) >= 2:
                    for up in uploads:
                        named_imgs.append((up.name, services.to_gray512(up)))
                elif len(selected_paths) >= 2:
                    for name, p in selected_paths:
                        named_imgs.append((name, services.to_gray512(p)))
                else:
                    # Synthesize 3 overlapping orbital strips from active session/preset
                    preset_name = st.session_state.get("preset", list(PRESETS)[0])
                    s_im, r_im = services.get_pair(preset_name)
                    h_s, w_s = r_im.shape[:2]
                    crop_w = int(w_s * 0.72)
                    strip1 = r_im[:, :crop_w].copy()
                    strip2 = r_im[:, int(w_s * 0.14):int(w_s * 0.14) + crop_w].copy()
                    strip3 = np.clip(r_im[:, w_s - crop_w:].astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
                    named_imgs = [("Orbit_Strip_A", strip1), ("Orbit_Strip_B", strip2), ("Orbit_Strip_C_GainDrift", strip3)]

                with st.spinner("Running all-pairs matching, global bundle adjustment, and Laplacian pyramid blending..."):
                    mosaic_img, meta = services.run_mosaic_v2(
                        named_imgs,
                        global_ba=use_ba,
                        multiband_blend=use_mb,
                        gain_compensate=use_gain,
                    )
                    st.session_state["mosaic_v2_res"] = (mosaic_img, meta)

            m_state = st.session_state.get("mosaic_v2_res")
            if m_state:
                m_img, m_meta = m_state
                ba = m_meta.get("bundle_adjustment", {})
                mk1, mk2, mk3, mk4 = st.columns(4)
                mk1.metric("Aligned strips", f"{m_meta.get('count', 0)} / {m_meta.get('total_images', 0)}", border=True)
                mk2.metric("Canvas dimensions", f"{m_meta.get('canvas_width', 0)}×{m_meta.get('canvas_height', 0)}", border=True)
                mk3.metric(
                    "Post-BA RMSE",
                    f"{ba.get('post_ba_rmse_px', '--')} px" if ba.get("applied") else "Single-edge pair",
                    border=True,
                )
                mk4.metric("Gain factors", str(m_meta.get("gain_factors", [1.0])), border=True)

                st.image(m_img, caption="Globally Bundle-Adjusted & Multi-Band Blended Composite Mosaic", width="stretch")

                ok, buf = cv2.imencode(".tif", m_img)
                if ok:
                    st.download_button(
                        "Download stitched mosaic (TIFF)",
                        data=buf.tobytes(),
                        file_name="clarity_mosaic_v2.tif",
                        mime="image/tiff",
                        icon=":material/download:",
                    )

    # ---------------- 2. LOST-IN-SPACE CRATER CONSTELLATION GEOREFERENCER ----------------
    with tab_loc:
        with st.container(border=True):
            st.subheader("Blind rotated/scaled crater constellation matching", anchor=False)
            st.caption("Indexes scale-, rotation-, and translation-invariant triplet ratios across macro craters via KDTree voting + RANSAC.")

            preset_name = st.session_state.get("preset", list(PRESETS)[0])
            images = st.session_state.get("images")
            base_ref = images[1] if (images is not None and len(images) > 1) else services.get_pair(preset_name)[1]

            col_q1, col_q2 = st.columns([1.4, 1.4])
            up_query = col_q1.file_uploader("Upload unlabelled query crop (optional)", type=["png", "jpg", "tif", "tiff", "img"], key="const_query_up")
            sim_rot = col_q2.slider("Test rotation when simulating blind query (°)", -60, 60, 28, 4, key="const_sim_rot")

            if st.button("Run crater constellation localization", type="primary", icon=":material/explore:"):
                if up_query is not None:
                    q_im = services.to_gray512(up_query)
                else:
                    # Synthesize rotated & rescaled crop from reference basemap to verify Lost-in-Space recovery
                    h_r, w_r = base_ref.shape[:2]
                    M_sim = cv2.getRotationMatrix2D((w_r / 2.0, h_r / 2.0), float(sim_rot), 0.92)
                    q_im = cv2.warpAffine(base_ref, M_sim, (w_r, h_r), borderMode=cv2.BORDER_REFLECT101)

                loc = services.run_crater_constellation_localization(q_im, base_ref, gsd_m=GSD_REF, region_name=preset_name)
                st.session_state["const_loc_res"] = loc

            loc = st.session_state.get("const_loc_res")
            if loc:
                if loc.get("matched"):
                    lk1, lk2, lk3, lk4 = st.columns(4)
                    lk1.metric("Inlier craters", f"{loc['inlier_craters']}", f"{loc['indexed_triangles']} tris indexed", border=True)
                    lk2.metric("Recovered rotation", f"{loc['rotation_deg']}°", border=True)
                    lk3.metric("Scale ratio / Est GSD", f"{loc['scale_ratio']}×", f"{loc['estimated_query_gsd_m']} m/px", border=True)
                    lk4.metric("Fit RMSE", f"{loc['fit_rmse_px']} px", f"Conf {int(loc['confidence']*100)}%", border=True)

                    if loc.get("estimated_lat_lon"):
                        ll = loc["estimated_lat_lon"]
                        st.info(f":material/location_on: **Georeferenced Lunar Fix:** Latitude **{ll['lat_deg']}°**, Longitude **{ll['lon_deg']}°** ({loc['matched_region']})")

                    st.image(loc["overlay_img"], caption="Matched Crater Triplet Constellations (Cyan = Query, Emerald = Reference)", width="stretch")
                else:
                    st.warning(f"Localization did not find a valid constellation match: {loc.get('reason')}")
                    if loc.get("overlay_img") is not None:
                        st.image(loc["overlay_img"], width="stretch")

    # ---------------- 3. TRIPLET CYCLE-CLOSURE VALIDATOR ----------------
    with tab_trip:
        with st.container(border=True):
            st.subheader("3-Frame loop closure topology audit (A → B → C → A)", anchor=False)
            st.caption("Evaluates cumulative projective drift `H_cycle = H_CA @ H_BC @ H_AB` across a uniform 16×16 orbital coordinate grid.")

            t_col1, t_col2 = st.columns(2)
            drift_inject_px = t_col1.slider("Simulated loop closure drift noise (px)", 0.0, 12.0, 1.2, 0.2, key="triplet_drift_px")
            tol_px = t_col2.slider("Acceptance tolerance ceiling (px)", 1.0, 10.0, 5.0, 0.5, key="triplet_tol_px")

            if st.button("Evaluate 3-frame cycle closure", type="primary", icon=":material/loop:"):
                h_ab = np.array([[1.0, 0.002, 24.0], [-0.002, 1.0, -12.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                h_bc = np.array([[1.0, -0.001, -10.0], [0.001, 1.0, 18.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                # Exact inverse with optional simulated closing error
                h_ca_ideal = np.linalg.inv(h_bc @ h_ab)
                h_ca_ideal[0, 2] += float(drift_inject_px)
                h_ca_ideal[1, 2] += float(drift_inject_px) * 0.5

                rep = services.run_triplet_validation(h_ab, h_bc, h_ca_ideal, image_shape=(1024, 1024), tolerance_px=float(tol_px))
                st.session_state["triplet_val_res"] = rep

            rep = st.session_state.get("triplet_val_res")
            if rep:
                tk1, tk2, tk3, tk4 = st.columns(4)
                tk1.metric("Mean closure residual", f"{rep.get('mean_residual_px', 0):.3f} px", border=True)
                tk2.metric("Max closure residual", f"{rep.get('max_residual_px', 0):.3f} px", border=True)
                tk3.metric("Loop RMSE", f"{rep.get('rmse_px', 0):.3f} px", border=True)
                tk4.metric("Loop verdict", "CONSISTENT" if rep.get("passed") else "DRIFT REJECTED", border=True)
                st.json(rep)
