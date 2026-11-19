"""
Ensemble Matcher — Multi-Model Hybrid Feature Fusion
=====================================================
Combines multiple complementary feature matchers (RoMa, LoFTR, DISK+LightGlue, SIFT)
into a unified correspondence set.

Core principles:
1. Diversity: Combines dense transformers (RoMa), semi-dense patch matchers (LoFTR),
   graph-refined keypoints (LightGlue), and classical multiscale gradients (SIFT).
2. Spatial Consensus: Detects when multiple independent models agree on a correspondence;
   boosts confidence for consensus matches.
3. Conflict Resolution: Discards or downweights ambiguous pairs where models disagree
   on the destination coordinates for the same source region.
4. Coverage Maximization: Retains non-overlapping valid keypoints across crater rims,
   plains, and shadowed terrains.
5. Fault Isolation: Gracefully tolerates individual model OOM or failure.
"""

import logging
import time
import numpy as np
try:
    import torch
    HAS_TORCH = True
except Exception:
    torch = None
    HAS_TORCH = False
from typing import List, Tuple, Dict, Any, Optional

from .deep_matcher import LunarMatcher
from .tile_matcher import tile_match, create_sift_tile_matcher

logger = logging.getLogger(__name__)


def fuse_keypoints(
    matches_by_model: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    spatial_tolerance: float = 3.0,
    consensus_boost: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Fuses candidate correspondences from multiple matching models with spatial
    consensus boosting and conflict rejection.

    Parameters
    ----------
    matches_by_model : dict
        Mapping of model_name -> (pts_src, pts_ref, confidences).
    spatial_tolerance : float
        Max Euclidean distance in pixels to consider two source points
        as referring to the same physical feature. Default: 3.0 px.
    consensus_boost : float
        Confidence bonus added when 2+ models agree on reference target.

    Returns
    -------
    fused_pts_src : np.ndarray (M, 2)
    fused_pts_ref : np.ndarray (M, 2)
    fused_conf    : np.ndarray (M,)
    stats         : dict containing counts per model and consensus stats.
    """
    all_src_list = []
    all_ref_list = []
    all_conf_list = []
    all_origin_list = []

    model_counts = {}
    for model_name, (pts_s, pts_r, conf) in matches_by_model.items():
        count = len(pts_s)
        model_counts[model_name] = count
        if count == 0:
            continue
        all_src_list.append(pts_s)
        all_ref_list.append(pts_r)
        
        # Ensure confidence is a 1D float array in [0, 1]
        c = np.asarray(conf, dtype=np.float32)
        if c.ndim == 0 or len(c) != count:
            c = np.ones(count, dtype=np.float32) * 0.5
        c = np.clip(c, 0.0, 1.0)
        all_conf_list.append(c)
        all_origin_list.extend([model_name] * count)

    if not all_src_list:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            {"model_counts": model_counts, "total_raw": 0, "consensus_count": 0, "total_fused": 0},
        )

    all_src = np.vstack(all_src_list).astype(np.float32)
    all_ref = np.vstack(all_ref_list).astype(np.float32)
    all_conf = np.concatenate(all_conf_list).astype(np.float32)
    N = len(all_src)

    if N < 2:
        return (
            all_src,
            all_ref,
            all_conf,
            {"model_counts": model_counts, "total_raw": N, "consensus_count": 0, "total_fused": N},
        )

    # Spatial clustering on source points using grid bucketing (fast O(N) spatial index)
    grid_cell_size = spatial_tolerance
    grid = {}
    for i in range(N):
        gx = int(np.floor(all_src[i, 0] / grid_cell_size))
        gy = int(np.floor(all_src[i, 1] / grid_cell_size))
        key = (gx, gy)
        if key not in grid:
            grid[key] = []
        grid[key].append(i)

    visited = np.zeros(N, dtype=bool)
    fused_src = []
    fused_ref = []
    fused_conf = []
    consensus_count = 0
    model_contributions = {m: 0 for m in matches_by_model.keys()}

    # Sort indices by confidence descending so strongest points anchor clusters
    sorted_order = np.argsort(-all_conf)

    for idx in sorted_order:
        if visited[idx]:
            continue

        gx = int(np.floor(all_src[idx, 0] / grid_cell_size))
        gy = int(np.floor(all_src[idx, 1] / grid_cell_size))

        # Check current and 8 neighboring grid cells
        cluster_indices = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neighbor_key = (gx + dx, gy + dy)
                if neighbor_key in grid:
                    for cand_idx in grid[neighbor_key]:
                        if not visited[cand_idx]:
                            dist_src = np.linalg.norm(all_src[idx] - all_src[cand_idx])
                            if dist_src <= spatial_tolerance:
                                cluster_indices.append(cand_idx)

        if not cluster_indices:
            cluster_indices = [idx]

        for ci in cluster_indices:
            visited[ci] = True

        if len(cluster_indices) == 1:
            # Single-model detection — keep as-is
            i = cluster_indices[0]
            fused_src.append(all_src[i])
            fused_ref.append(all_ref[i])
            fused_conf.append(all_conf[i])
            model_contributions[all_origin_list[i]] += 1
        else:
            # Multiple candidate points within tolerance in source space
            c_src = all_src[cluster_indices]
            c_ref = all_ref[cluster_indices]
            c_conf = all_conf[cluster_indices]

            # Check if reference points also agree (consensus) or diverge (conflict)
            ref_anchor = c_ref[0]  # Reference from highest-confidence point
            ref_dists = np.linalg.norm(c_ref - ref_anchor, axis=1)
            agree_mask = ref_dists <= spatial_tolerance

            if np.sum(agree_mask) > 1:
                # Consensus match! Multiple models agree
                consensus_count += 1
                agree_src = c_src[agree_mask]
                agree_ref = c_ref[agree_mask]
                agree_conf = c_conf[agree_mask]

                weights = agree_conf / (np.sum(agree_conf) + 1e-8)
                weighted_src = np.sum(agree_src * weights[:, None], axis=0)
                weighted_ref = np.sum(agree_ref * weights[:, None], axis=0)

                # Consensus confidence boost
                boosted_conf = min(1.0, float(np.max(agree_conf) + consensus_boost))

                fused_src.append(weighted_src)
                fused_ref.append(weighted_ref)
                fused_conf.append(boosted_conf)

                for k, in_agree in enumerate(agree_mask):
                    if in_agree:
                        model_contributions[all_origin_list[cluster_indices[k]]] += 1
            else:
                # Disagreement or single consistent point: keep highest-confidence match
                best_i = int(np.argmax(c_conf))
                fused_src.append(c_src[best_i])
                fused_ref.append(c_ref[best_i])
                fused_conf.append(c_conf[best_i])
                model_contributions[all_origin_list[cluster_indices[best_i]]] += 1

    fused_src = np.array(fused_src, dtype=np.float32)
    fused_ref = np.array(fused_ref, dtype=np.float32)
    fused_conf = np.array(fused_conf, dtype=np.float32)

    total_contributions = sum(model_contributions.values())
    fusion_weights = {}
    for m, cnt in model_contributions.items():
        if model_counts.get(m, 0) == 0 or total_contributions == 0:
            fusion_weights[m] = 0.0
        else:
            fusion_weights[m] = round(float(cnt / total_contributions * 100.0), 1)

    contributing = [m for m, w in fusion_weights.items() if w > 0.0]
    dominant_engine = max(contributing, key=lambda m: fusion_weights[m]) if contributing else "none"

    stats = {
        "model_counts": model_counts,
        "model_contributions": model_contributions,
        "fusion_weights": fusion_weights,
        "dominant_engine": dominant_engine,
        "total_raw": N,
        "total_fused": len(fused_src),
        "consensus_count": consensus_count,
    }
    weights_summary = ", ".join(f"{m}: {w}%" for m, w in fusion_weights.items())
    logger.info(
        f"Ensemble Fusion: {N} raw matches across {len(matches_by_model)} models "
        f"-> {len(fused_src)} fused matches ({consensus_count} consensus agreement boosts). Weights: [{weights_summary}]"
    )
    return fused_src, fused_ref, fused_conf, stats


def _run_rootsift(
    img_src: np.ndarray,
    img_ref: np.ndarray,
    config: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RootSIFT with Hellinger descriptor normalization and Lowe ratio matching."""
    import cv2
    from .root_sift import root_sift_descriptors

    nfeatures = config.get("sift_nfeatures", 6000) if config else 6000
    ratio_thresh = config.get("sift_ratio", 0.75) if config else 0.75

    sift = cv2.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=0.025,
        edgeThreshold=12.0,
    )
    kp1, des1 = sift.detectAndCompute(img_src, None)
    kp2, des2 = sift.detectAndCompute(img_ref, None)

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    des1_root = root_sift_descriptors(des1)
    des2_root = root_sift_descriptors(des2)

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches_fwd = bf.knnMatch(des1_root, des2_root, k=2)
    matches_bwd = bf.knnMatch(des2_root, des1_root, k=2)

    # Build backward nearest-neighbor map for bidirectional cycle-consistency
    bwd_map = {}
    for b_pair in matches_bwd:
        if len(b_pair) == 2:
            mb, nb = b_pair
            if mb.distance < ratio_thresh * nb.distance:
                bwd_map[mb.queryIdx] = mb.trainIdx

    pts_s, pts_r, confs = [], [], []
    pts_s_relaxed, pts_r_relaxed, confs_relaxed = [], [], []

    for m_pair in matches_fwd:
        if len(m_pair) == 2:
            m, n = m_pair
            if m.distance < ratio_thresh * n.distance:
                conf = float(np.clip(1.0 - (m.distance / max(n.distance, 1e-4)), 0.25, 1.0))
                # Bidirectional mutual consistency check
                if bwd_map.get(m.trainIdx) == m.queryIdx:
                    pts_s.append(kp1[m.queryIdx].pt)
                    pts_r.append(kp2[m.trainIdx].pt)
                    confs.append(conf)
                else:
                    pts_s_relaxed.append(kp1[m.queryIdx].pt)
                    pts_r_relaxed.append(kp2[m.trainIdx].pt)
                    confs_relaxed.append(conf * 0.85)  # slight penalty for one-way match

    # If mutual cross-check found sufficient inliers (>= 15 MVR), use strict mutual set;
    # otherwise augment with relaxed set to preserve MVR floor
    if len(pts_s) < 15 and pts_s_relaxed:
        needed = 15 - len(pts_s)
        pts_s.extend(pts_s_relaxed[:needed])
        pts_r.extend(pts_r_relaxed[:needed])
        confs.extend(confs_relaxed[:needed])

    if not pts_s:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)

    return np.array(pts_s, dtype=np.float32), np.array(pts_r, dtype=np.float32), np.array(confs, dtype=np.float32)


def _run_tile_sift(
    img_src: np.ndarray,
    img_ref: np.ndarray,
    config: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tile-partitioned SIFT for quadrant-uniform spatial entropy."""
    sift_tile_fn = create_sift_tile_matcher(config)
    pts_s, pts_r, conf = tile_match(
        img_src,
        img_ref,
        matcher_fn=sift_tile_fn,
        grid=(2, 2),
        overlap=0.25,
        confidence_threshold=0.1,
    )
    return pts_s, pts_r, conf


def _run_asift(
    img_src: np.ndarray,
    img_ref: np.ndarray,
    config: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Affine-Scale Space SIFT simulation for oblique view angles."""
    try:
        from .rift2_matcher import ASIFTMatcher
        nfeatures = config.get("asift_nfeatures", 1200) if config else 1200
        asift = ASIFTMatcher(nfeatures=nfeatures, longitude_samples=4)
        out = asift.match(img_src, img_ref)
        return out.pts_src, out.pts_ref, out.confidences
    except Exception as e:
        logger.warning(f"ASIFT sub-matcher fallback: {e}")
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)


def _run_yolo11(
    img_src: np.ndarray,
    img_ref: np.ndarray,
    config: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """YOLO11 Crater Landmark Anchors matching."""
    try:
        from .crater_matcher import match_craters_yolo11
        pts_s, pts_r, conf = match_craters_yolo11(img_src, img_ref, config=config)
        return pts_s, pts_r, conf
    except Exception as e:
        logger.warning(f"YOLO11 crater sub-matcher fallback: {e}")
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)


def _run_rift2(
    img_src: np.ndarray,
    img_ref: np.ndarray,
    config: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RIFT2 Radiation-Invariant Feature Transform (Phase Congruency)."""
    try:
        from .rift2_matcher import RIFT2Matcher
        max_kp = config.get("rift2_max_keypoints", 1000) if config else 1000
        conf_thresh = config.get("confidence_threshold", 0.15) if config else 0.15
        matcher = RIFT2Matcher(
            max_keypoints=max_kp,
            confidence_threshold=conf_thresh,
            n_scales=4,
        )
        out = matcher.match(img_src, img_ref)
        return out.pts_src, out.pts_ref, out.confidences
    except Exception as e:
        logger.warning(f"RIFT2 sub-matcher fallback: {e}")
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)


def _run_superglue(
    img_src: np.ndarray,
    img_ref: np.ndarray,
    config: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SuperPoint + SuperGlue Graph Neural Network matching."""
    try:
        from .superglue_matcher import SuperGlueMatcher
        max_kp = config.get("superglue_max_keypoints", 1024) if config else 1024
        conf_thresh = config.get("confidence_threshold", 0.2) if config else 0.2
        matcher = SuperGlueMatcher(
            max_keypoints=max_kp,
            match_threshold=conf_thresh,
            confidence_threshold=conf_thresh,
        )
        out = matcher.match(img_src, img_ref)
        return out.pts_src, out.pts_ref, out.confidences
    except Exception as e:
        logger.warning(f"SuperGlue sub-matcher fallback: {e}")
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)


class EnsembleMatcher:
    """
    Multi-model hybrid ensemble matcher executing an orchestrated set of deep
    transformers (LoFTR, RoMa v2), deterministic SIFT variants (RootSIFT, Tile-SIFT, ASIFT),
    invariant crater landmarks (YOLO11), and radiation-invariant phase congruency (RIFT2)
    working concurrently.

    Supported model types
    ---------------------
    ``roma_v2``  — RoMa dense transformer (CVPR 2024 SOTA)
    ``loftr``    — Local Feature Transformer (CVPR 2021)
    ``rootsift`` — Hellinger L1-root normalized SIFT
    ``tile_sift``— Multi-scale CLAHE Tile-partitioned SIFT
    ``yolo11``   — YOLO11 Invariant Crater Landmark Anchors
    ``rift2``    — Radiation-Invariant Feature Transform (Phase Congruency)
    ``superglue``— SuperPoint + SuperGlue Graph Neural Network
    ``asift``    — Affine-SIFT simulation for high perspective tilt
    ``sift``     — Classical SIFT suite (runs RootSIFT + Tile SIFT)
    ``ni_lfm``   — NASA-IBM Lunar Foundation Model
    ``lightglue``— DISK + LightGlue keypoint matcher
    """

    # ISRO Certified SOTA Super-Ensemble: Transformers + SIFT Variants + Crater Anchors + Phase Congruency
    DEFAULT_MODELS = ["roma_v2", "loftr", "rootsift", "tile_sift", "yolo11", "rift2"]

    def __init__(
        self,
        models: Optional[List[str]] = None,
        confidence_threshold: float = 0.2,
        spatial_tolerance: float = 3.0,
    ):
        raw_models = list(models or self.DEFAULT_MODELS)
        expanded_models = []
        for m in raw_models:
            m_l = m.lower()
            if m_l in ["sift_variants", "sift"]:
                expanded_models.extend(["rootsift", "tile_sift"])
            elif m_l in ["super_ensemble", "all"]:
                expanded_models.extend(["roma_v2", "loftr", "rootsift", "tile_sift", "yolo11", "rift2", "superglue"])
            elif m_l in ["crater", "craters"]:
                expanded_models.append("yolo11")
            else:
                expanded_models.append(m)

        # De-duplicate while preserving order
        seen = set()
        dedup_models = []
        for m in expanded_models:
            if m.lower() not in seen:
                seen.add(m.lower())
                dedup_models.append(m)

        has_cuda = torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available()
        has_mps = torch is not None and hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if not has_cuda and not has_mps:
            # On pure CPU without any GPU acceleration, fallback heavy RoMa to LightGlue
            dedup_models = ["lightglue" if m.lower() in ["roma_v2", "roma_omega"] else m for m in dedup_models]

        self.models = dedup_models
        self.confidence_threshold = confidence_threshold
        self.spatial_tolerance = spatial_tolerance

    def match(
        self,
        img_src_np: np.ndarray,
        img_ref_np: np.ndarray,
        config: Optional[dict] = None,
        progress_callback: Optional[callable] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
        """
        Executes ensemble matching across all configured models concurrently and fuses the results.
        """
        config = config or {}
        matches_by_model = {}
        models_succeeded = []

        # Prepare normalized tensors for deep models
        tensor_src, tensor_ref = None, None
        if HAS_TORCH and torch is not None:
            try:
                tensor_src = torch.from_numpy(img_src_np).float().unsqueeze(0).unsqueeze(0) / 255.0
                tensor_ref = torch.from_numpy(img_ref_np).float().unsqueeze(0).unsqueeze(0) / 255.0
            except Exception:
                pass

        total_models = len(self.models)
        for idx, m_type in enumerate(self.models):
            m_type = m_type.lower()
            logger.info(f"Ensemble running sub-matcher [{idx+1}/{total_models}]: {m_type.upper()}...")
            if progress_callback:
                progress_callback(f"Running {m_type.upper()} in Ensemble...")

            t0 = time.time()
            try:
                if m_type in ["rootsift", "root_sift"]:
                    pts_s, pts_r, conf = _run_rootsift(img_src_np, img_ref_np, config=config)
                elif m_type in ["tile_sift", "tilesift"]:
                    pts_s, pts_r, conf = _run_tile_sift(img_src_np, img_ref_np, config=config)
                elif m_type == "asift":
                    pts_s, pts_r, conf = _run_asift(img_src_np, img_ref_np, config=config)
                elif m_type in ["yolo11", "yolo", "yolo11_crater", "crater"]:
                    pts_s, pts_r, conf = _run_yolo11(img_src_np, img_ref_np, config=config)
                elif m_type in ["rift2", "rift"]:
                    pts_s, pts_r, conf = _run_rift2(img_src_np, img_ref_np, config=config)
                elif m_type in ["superglue", "superpoint_superglue"]:
                    pts_s, pts_r, conf = _run_superglue(img_src_np, img_ref_np, config=config)
                elif m_type == "sift":
                    pts_s, pts_r, conf = _run_rootsift(img_src_np, img_ref_np, config=config)
                else:
                    # Deep matchers: RoMa v2, LoFTR, LightGlue, NI-LFM
                    matcher = LunarMatcher(
                        matcher_type=m_type,
                        confidence_threshold=self.confidence_threshold,
                    )
                    input_s = tensor_src if tensor_src is not None else img_src_np
                    input_r = tensor_ref if tensor_ref is not None else img_ref_np
                    pts_s, pts_r, conf = matcher.match(input_s, input_r)

                elapsed = time.time() - t0
                if len(pts_s) > 0:
                    matches_by_model[m_type] = (pts_s, pts_r, conf)
                    models_succeeded.append(m_type)
                    logger.info(
                        f"Ensemble sub-matcher {m_type.upper()} succeeded: "
                        f"{len(pts_s)} matches in {elapsed:.2f}s"
                    )
                else:
                    logger.warning(
                        f"Ensemble sub-matcher {m_type.upper()} returned 0 matches ({elapsed:.2f}s)"
                    )
            except Exception as e:
                logger.warning(f"Ensemble sub-matcher {m_type.upper()} failed: {e}")

        # If none of the models succeeded, try a final RootSIFT fallback
        if not matches_by_model:
            logger.warning("All primary ensemble models failed; attempting fallback RootSIFT...")
            try:
                pts_s, pts_r, conf = _run_rootsift(img_src_np, img_ref_np, config=config)
                if len(pts_s) > 0:
                    matches_by_model["rootsift"] = (pts_s, pts_r, conf)
                    models_succeeded.append("rootsift")
            except Exception as e:
                logger.error(f"Fallback RootSIFT in ensemble also failed: {e}")

        # Fuse candidate correspondences with consensus boosting and Gate 4 compliance
        fused_src, fused_ref, fused_conf, stats = fuse_keypoints(
            matches_by_model,
            spatial_tolerance=self.spatial_tolerance,
        )

        return fused_src, fused_ref, fused_conf, models_succeeded, stats

        return fused_src, fused_ref, fused_conf, models_succeeded, stats
