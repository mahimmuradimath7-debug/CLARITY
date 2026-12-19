# 🌔 CLARITY* — Chandrayaan Lunar AI Registration & 3D Mapping Suite (SIH26166)

**CLARITY\*** (*Chandrayaan Lunar AI Registration & 3D Topography Mapping*) is a multi-modal lunar co-registration, photoclinometry 3D reconstruction, crater hazard AI, and autonomous navigation workbench built for orbital imagery from **Chandrayaan-1**, **Chandrayaan-2 (OHRC, TMC-2)**, and heritage missions.

> Engineered with a strict 5-gate mathematical integrity firewall (`AGENTS.md`), decoupling FastAPI asynchronous compute (`:8000`) from a 6-screen lavender-themed Streamlit workspace (`ui_clean/app.py`, `:8501`), Docker Compose orchestration, Kubernetes HPA deployment, and Blender 5.2 LTS planetary rendering.

---

## 🏗️ System Architecture

<p align="center">
  <img src="assets/screenshots/system_architecture.png" alt="CLARITY System Architecture Diagram" width="680"/>
</p>

---

## 📸 Screenshots & Visual Showcase

> Screenshots below are extracted directly from the live application and [CLARITY_Final_report_with_border.pdf](CLARITY_Final_report_with_border.pdf), alongside verified pipeline outputs in [`Report/`](Report/), [`plots/`](plots/), and [`runs/`](runs/).

### 1. Co-Registration Studio & Mathematical Quality Gates (Screen 02)

Six-engine **Super-Ensemble** matching (**RoMa v2**, **LoFTR**, **RootSIFT**, **Tile-SIFT**, **YOLO11**, **RIFT2**) with dual-pass **Hapke BRDF** cross-sun shadow normalization, **MAGSAC++** outlier rejection, **Thin-Plate Spline (TPS)** pushbroom jitter correction, and continuous soft-argmax sub-pixel refinement.

| Pair Ingestion & Super-Ensemble Controls | Quality Gate Certification & Cross-Sun Audit |
| :---: | :---: |
| <img src="assets/screenshots/01_coregistration_studio.png" alt="Co-registration Studio UI" width="100%"/> | <img src="assets/screenshots/02_quality_gate_certification.png" alt="Mathematical Quality Gate Certification" width="100%"/> |
| **Tie-Point Vectors Across Opposing Shadows** | **48 px Checkerboard Seam Verification** |
| <img src="assets/screenshots/03_tie_point_vectors.png" alt="Tie-Point Vectors" width="100%"/> | <img src="assets/screenshots/04_checkerboard_overlay.png" alt="Checkerboard Overlay" width="100%"/> |

---

### 2. 3D Topography, Solar PSR & Blender 5.2 Studio (Screen 03)

Hybrid **Stereo-SfS variational fusion** for 3D Digital Elevation Models (`GeoTIFF`, `.ply`, `.obj`), **SPICE** south-polar solar illumination ray-tracing for **Permanently Shadowed Regions (PSRs)** and volatile water-ice cold traps (`< 110 K`), and automated **Blender 5.2 LTS** EEVEE Next / Cycles terrain rendering.

| Solar PSR & Water-Ice Cold-Trap Analysis (`-86.50°`) | Blender 5.2 LTS 3D Studio & Planetary GIS Export |
| :---: | :---: |
| <img src="assets/screenshots/06_solar_psr_water_ice.png" alt="Solar PSR and Water-Ice Analysis" width="100%"/> | <img src="assets/screenshots/07_blender_3d_studio.png" alt="Blender 3D Studio and GIS Export" width="100%"/> |

| Hybrid Stereo-SfS 3D DEM Mesh | Photorealistic Blender 5.2 Crater Render | Tangent-Space Photoclinometry Normal Map |
| :---: | :---: | :---: |
| <img src="assets/screenshots/08_dem_3d_surface.png" alt="Reconstructed 3D DEM Surface" width="100%"/> | <img src="Report/blender_preview.png" alt="Photorealistic Blender 5.2 Lunar Terrain Render" width="100%"/> | <img src="Report/lunar_normal.png" alt="Tangent-Space Normal Map" width="100%"/> |

---

### 3. Crater & Hazard AI, Landing Selection & Autonomous A* Traverse (Screen 04)

Fine-tuned **YOLO11** + **SAM 2** crater detection fused with 3D topographic slope (`12°` safe limit / `15°` abort ceiling), **Pike (1977)** shadow-physics calibration, autonomous landing site ranking, and minimum-energy **8-connected A\*** rover trajectory planning.

| Crater Detection & Landing Hazard Dashboard | Autonomous 8-Connected A* Rover Trajectory & Profile |
| :---: | :---: |
| <img src="assets/screenshots/09_crater_hazard_dashboard.png" alt="Crater Detection and Landing Hazard AI Dashboard" width="100%"/> | <img src="assets/screenshots/11_rover_astar_traverse.png" alt="Autonomous A* Rover Trajectory and Elevation Profile" width="100%"/> |

**Autonomous Landing Candidate Sites Ranking & Telemetry Export**

<p align="center">
  <img src="assets/screenshots/10_landing_sites_ranking.png" alt="Autonomous Landing Candidate Sites Ranking" width="880"/>
</p>

| YOLO11 Crater Training & Validation Metrics (`lunar_crater_yolo11`) | YOLO11 Validation Batch Predictions |
| :---: | :---: |
| <img src="runs/detect/runs/train_lunar/lunar_crater_yolo11/results.png" alt="YOLO11 Crater Detection Training Curves" width="100%"/> | <img src="runs/detect/runs/train_lunar/lunar_crater_yolo11/val_batch0_pred.jpg" alt="YOLO11 Validation Predictions" width="100%"/> |

---

### 4. Evaluation, Benchmarks & Aerospace PDF Telemetry (Screen 05)

| Matcher Quantitative Comparison (`Methodology` Suite) | Four-Panel Accuracy & Inlier/Latency Dashboard |
| :---: | :---: |
| <img src="assets/screenshots/13_matcher_benchmark_table.png" alt="Methodology Benchmark Table" width="100%"/> | <img src="plots/algorithm_accuracy_dashboard.png" alt="Algorithm Accuracy Benchmark Dashboard" width="100%"/> |

| Empirical History Accuracy Trend | Automated Aerospace PDF Verification Report |
| :---: | :---: |
| <img src="plots/empirical_history_accuracy.png" alt="Empirical Pipeline History Accuracy" width="100%"/> | <img src="plots/test_lunarfusion_report_p1.png" alt="Automated PDF Verification Report" width="85%"/> |

---

### 5. Multi-Scene Change Detection & Lost-in-Space Navigation (Screen 06)

Multi-temporal anomaly detection (`MAD` / `SSIM` + Hapke cross-sun shadow filtering) for fresh ejecta & slumps, global N-view bundle-adjusted mosaicking with 3-frame loop-closure verification, and scale/rotation-invariant **crater-triplet constellation KD-tree localization**.

| Multi-Temporal Surface Change & Impact Events | Lost-in-Space Crater Constellation Georeferencing |
| :---: | :---: |
| <img src="assets/screenshots/05_multi_temporal_change_detection.png" alt="Multi-Temporal Change Detection" width="100%"/> | <img src="assets/screenshots/12_lost_in_space_constellation.png" alt="Lost-in-Space Crater Constellation Matching" width="100%"/> |

---

## 🎯 Core Features & Mathematical Integrity Gates

1. **6-Engine Super-Ensemble & Deep Feature Matchers:** Combines **RoMa v2**, **LoFTR**, **RootSIFT**, **Tile-SIFT**, **YOLO11**, and **RIFT2**, plus **NASA-IBM Lunar Foundation Model (NI-LFM)**, **LightGlue + DISK**, **SuperPoint + SuperGlue**, **ASIFT**, **AKAZE**, and deterministic CPU **SIFT** fallback.
2. **5 Mathematical Integrity Gates (`AGENTS.md`):**
   - **Gate 1 — Overfit Trap:** Rejects 4-point exact fits or `RMSE == 0.000 px` with `< 15` inliers as Grade F.
   - **Gate 2 — Minimum Viable Registration (MVR):** Enforces `>= 15` verified inliers regardless of RANSAC score.
   - **Gate 3 — Spatial Distribution & Entropy:** Requires verified tie points covering `>= 15%` of the crater grid.
   - **Gate 4 — Zero-Hallucination Weighting:** Forces `0%` fusion weight for any engine with `0` raw matches.
   - **Gate 5 — Autonomous Recovery Loop:** Upscaling (`4096 px`) and deterministic CPU fallback (`SIFT` / Phase Correlation FFT) if Gates 1–3 trigger.
3. **Photometric & Geometric Normalization:** Hapke BRDF shadow inversion, monogenic phase congruency (`RIFT2`), SAR-optical adaptation, and PDS4 XML ingestion.
4. **3D Topography, PSR & Blender 5.2 Bridge:** Hybrid Stereo-SfS DEM generation, SPICE solar ephemeris ray-tracing for water-ice cold traps, tangent-space normal maps, GeoTIFF / PLY / OBJ export, and `.blend` scene packaging.
5. **Crater AI & Autonomous Navigation:** Fine-tuned YOLO11 (`imgsz=640`, `epochs=10`, peak `mAP@0.5 = 0.585` at epoch 8, `0.573` at epoch 10; `mAP@0.5:0.95 = 0.246`) + SAM 2 crater segmentation, landing site suitability scoring, and 8-connected A\* rover path planning (`GeoJSON` export).
6. **NASA ASP & Planetary GIS Exports:** Exports ASP-compatible tie-point CSVs, GeoTIFFs (`rasterio`), RFC 7946 GeoJSON layers, canonical audit JSONs (`transform.json`, `quality.json`, `provenance.json`), and ReportLab PDF reports.
7. **Cloud-Native Deployment:** Multi-stage Docker Compose stack (`api`, `ui`, `ui-classic`), Kubernetes manifests with Horizontal Pod Autoscaler (`k8s/`), and interactive 3D cluster topology visualizer ([`Report/clarity_k8s_3d_cluster.html`](Report/clarity_k8s_3d_cluster.html)).

---

## 🛠️ Tools & Technologies

- **Frontend Workbench (`ui_clean/`, `ui/`):** Streamlit (Lavender design system via CSS variables), Plotly, custom HTML/Three.js cosmic & K8s stages
- **Backend Service (`api/`):** FastAPI, Uvicorn, Pydantic v2, bounded async worker pool, REST routers (`registration`, `science`, `triplet`, `jobs`, `export`, `auth`, `health`)
- **Vision & Deep Learning (`src/`):** PyTorch, Kornia (LoFTR, LightGlue), Ultralytics YOLO11, SAM 2, OpenCV, `rasterio`, `scipy`, `numpy`, `pandas`
- **3D & Reporting:** Blender 5.2 LTS (`scripts/blender_lunar_map.py`), `reportlab`
- **Infrastructure & Testing:** Docker, Docker Compose, Kubernetes + Kustomize (`k8s/`), `pytest`, `streamlit.testing.v1.AppTest`

---

## 📂 Codebase Architecture

- `ui_clean/`: 6-screen Streamlit frontend (`app.py`, `theme.py`, `config.py`, `services.py`, `components/`, `views/` covering Overview, Co-registration Studio, 3D Topography & DEM, Crater & Hazard AI, Evaluation & Benchmarks, Multi-Scene & Navigation).
- `ui/`: Classic Streamlit frontend (`app.py`, static stages, theme).
- `api/`: FastAPI REST server (`main.py`, `worker.py`, `state.py`, `routers/` for registration, science modules, triplet loop-closure, jobs, export, auth, health).
- `src/pipeline.py` & `src/dual_pair_pipeline.py`: Core 8-stage orchestration, Gate 1–5 audit, and autonomous recovery.
- `src/preprocess/`: Hapke photometric correction, cross-sun shadow normalization, SAR-optical adapter, histogram utilities, Gaussian pyramids.
- `src/features/`: RoMa v2, LoFTR, NI-LFM, LightGlue/DISK, SuperPoint/SuperGlue, RIFT2, RootSIFT, Tile-SIFT, YOLO11 crater detector, SAM 2 segmenter, Stereo-SfS DEM builder, solar illumination PSR engine, crater constellation matching, A\* rover traverse planner.
- `src/matching/`: Epipolar Sampson filtering, MAGSAC++ outlier rejection, TPS warping.
- `src/evaluate/`: Quality Gates 1–5, sub-pixel metrics, triplet loop-closure consistency, multi-temporal change detection, synthetic benchmark harness.
- `src/registration/` & `src/reporting/`: Sub-pixel ICLK/soft-argmax refinement, ASP tie-point & canonical artifact exporters, PDF report generation.
- `k8s/` & `scripts/deploy_k8s.sh`: Kubernetes namespace, API gateway, Streamlit UI, AI worker HPA, Blender 3D worker, Ingress, and Kustomize manifests.
- `Report/`: Formal HSIT/VTU project report (`PROJECT_REPORT_HSIT_VTU.md`), presentation deck (`PROJECT_PRESENTATION.md`), 3D K8s visualizer (`clarity_k8s_3d_cluster.html`), Blender renders, and [`CLARITY_Final_report_with_border.pdf`](CLARITY_Final_report_with_border.pdf).
- `tests/`: Pytest suite for API contracts, quality gates, triplet closure, 3D DEM/Blender binding, and planetary science modules.

---

## 🚀 How to Run

### Option 1: Docker Compose (Recommended)

Starts both the FastAPI REST backend (`http://localhost:8000`) and the Streamlit Clean UI (`http://localhost:8501`):

```bash
docker compose up --build
```

Optional classic UI (`http://localhost:8502`):

```bash
docker compose --profile classic up --build
```

Single container manual build:

```bash
docker build -t clarity-lunar .
docker run -p 8501:8501 -p 8000:8000 clarity-lunar
```

### Option 2: Single-Command Local Launch

```bash
pip install -r requirements.txt
./start_servers.sh
```

Or launch individually:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
streamlit run ui_clean/app.py --server.port 8501
```

Access the Dashboard UI at `http://localhost:8501` and Swagger API docs at `http://localhost:8000/docs`.

### Option 3: Command Line Pipeline

```bash
python3 src/pipeline.py samples/source/ch2_ohr_ncp_20260103T1005176450_b_brw_d18.png samples/reference/ch2_ohr_ncp_20260103T0609041371_b_brw_d18.png
```

### Option 4: Kubernetes Deployment

```bash
./scripts/deploy_k8s.sh
```

### Run Tests

```bash
python3 -m pytest tests/
```
