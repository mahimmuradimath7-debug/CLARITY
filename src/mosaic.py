"""
Multi-Image Mosaicking Engine v2 (Global Bundle Adjustment & Multi-Band Blending)
================================================================================
Registers and stitches multiple overlapping lunar orbital strips into a continuous
composite using:
  1. All-pairs RootSIFT matching + progressive MAGSAC++ verification
  2. Global N-view sparse Levenberg-Marquardt homography Bundle Adjustment
  3. Linear radiometric gain compensation across overlapping strips
  4. Voronoi optimal seamline masks + Laplacian pyramid multi-band blending
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from .evaluate.triplet_consistency import check_triplet_closure
from .features.root_sift import root_sift_descriptors
from .matching.outlier_rejection import estimate_transform

logger = logging.getLogger(__name__)


def _apply_h(pts: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Apply 3x3 homography to (N, 2) points."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    h_pts = np.column_stack([p, np.ones(len(p), dtype=np.float64)])
    proj = (H @ h_pts.T).T
    denom = np.where(np.abs(proj[:, 2:3]) > 1e-8, proj[:, 2:3], 1e-8)
    return proj[:, :2] / denom


def _laplacian_pyramid_blend(
    canvas: np.ndarray,
    weight_canvas: np.ndarray,
    warped_imgs: List[np.ndarray],
    seam_masks: List[np.ndarray],
    levels: int = 4,
) -> np.ndarray:
    """Blend warped strips on canvas using Laplacian multi-band pyramids over seam masks."""
    h, w = canvas.shape[:2]
    max_levels = min(levels, int(np.floor(np.log2(max(min(h, w), 8)))) - 1)
    if max_levels < 2 or min(h, w) < 16:
        valid = weight_canvas > 1e-4
        out = canvas.copy()
        out[valid] /= weight_canvas[valid]
        return np.clip(out, 0, 255).astype(np.uint8)

    # Pad dimensions to multiples of 2**max_levels for exact pyramid reconstruction
    step = 1 << max_levels
    pad_h = (step - (h % step)) % step
    pad_w = (step - (w % step)) % step

    def _pad(arr: np.ndarray) -> np.ndarray:
        if pad_h == 0 and pad_w == 0:
            return arr
        return cv2.copyMakeBorder(arr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT101)

    norm_weights = np.sum(np.stack(seam_masks, axis=0), axis=0)
    norm_weights = np.maximum(norm_weights, 1e-6)

    blended_pyr: Optional[List[np.ndarray]] = None

    for img, mask in zip(warped_imgs, seam_masks):
        w_norm = _pad((mask / norm_weights).astype(np.float32))
        im_pad = _pad(img.astype(np.float32))

        gp_img = [im_pad]
        gp_w = [w_norm]
        for _ in range(max_levels):
            gp_img.append(cv2.pyrDown(gp_img[-1]))
            gp_w.append(cv2.pyrDown(gp_w[-1]))

        lp_img = [gp_img[max_levels]]
        for lvl in range(max_levels - 1, -1, -1):
            up = cv2.pyrUp(gp_img[lvl + 1])
            lp_img.append(gp_img[lvl] - up)
        lp_img.reverse()  # index 0 = finest, max_levels = coarsest

        if blended_pyr is None:
            blended_pyr = [lp * gp_w[i] for i, lp in enumerate(lp_img)]
        else:
            for i, lp in enumerate(lp_img):
                blended_pyr[i] += lp * gp_w[i]

    assert blended_pyr is not None
    recon = blended_pyr[max_levels]
    for lvl in range(max_levels - 1, -1, -1):
        recon = cv2.pyrUp(recon) + blended_pyr[lvl]

    recon = recon[:h, :w]
    return np.clip(recon, 0, 255).astype(np.uint8)


class MosaicEngine:
    def __init__(self):
        self.images: List[np.ndarray] = []
        self.image_names: List[str] = []
        self.transforms: List[Optional[np.ndarray]] = []
        self.last_telemetry: Dict[str, Any] = {}

    def add_image(self, img: np.ndarray, name: str = ""):
        """Add an image array (grayscale uint8) to the mosaic collection."""
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.images.append(img.astype(np.uint8))
        self.image_names.append(name or f"image_{len(self.images)}")

    def _match_pair_with_pts(
        self, img_src: np.ndarray, img_ref: np.ndarray
    ) -> Tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
        """Extract RootSIFT tie-points and estimate pairwise homography H (src -> ref)."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        src_proc = clahe.apply(img_src)
        ref_proc = clahe.apply(img_ref)

        sift = cv2.SIFT_create(nfeatures=5000)
        kp1, des1 = sift.detectAndCompute(src_proc, None)
        kp2, des2 = sift.detectAndCompute(ref_proc, None)
        if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
            return None, np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)

        des1 = root_sift_descriptors(des1)
        des2 = root_sift_descriptors(des2)

        bf = cv2.BFMatcher(cv2.NORM_L2)
        matches = bf.knnMatch(des1, des2, k=2)
        good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.80 * m[1].distance]

        if len(good) < 4:
            return None, np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
        ref_pts = np.float32([kp2[m.trainIdx].pt for m in good])

        H, inliers = estimate_transform(src_pts, ref_pts, use_tps=False)
        if H is not None and inliers is not None and np.sum(inliers) >= 4:
            if hasattr(H, "shape") and H.shape == (3, 3):
                return H.astype(np.float64), src_pts[inliers], ref_pts[inliers]
        return None, np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)

    def _match_pair(self, img_src: np.ndarray, img_ref: np.ndarray) -> Optional[np.ndarray]:
        """Backwards-compatible wrapper returning only H."""
        H, _, _ = self._match_pair_with_pts(img_src, img_ref)
        return H

    def _global_bundle_adjust(
        self,
        transforms: List[Optional[np.ndarray]],
        base_idx: int,
        edges: List[Tuple[int, int, np.ndarray, np.ndarray]],
    ) -> Tuple[List[Optional[np.ndarray]], Dict[str, Any]]:
        """
        Jointly refine all valid strip-to-base homographies via robust Huber
        Levenberg-Marquardt over every aligned tie-point observation across all edges.
        """
        opt_indices = [i for i, H in enumerate(transforms) if i != base_idx and H is not None]
        if not opt_indices or len(edges) < 2:
            return transforms, {"applied": False, "reason": "insufficient_edges"}

        idx_to_slot = {i: slot for slot, i in enumerate(opt_indices)}
        x0 = []
        for i in opt_indices:
            H = transforms[i]
            assert H is not None
            Hn = H / (H[2, 2] if abs(H[2, 2]) > 1e-10 else 1.0)
            x0.extend(Hn.ravel()[:8])
        x0_arr = np.array(x0, dtype=np.float64)

        def _unpack(params: np.ndarray) -> Dict[int, np.ndarray]:
            hm = {base_idx: np.eye(3, dtype=np.float64)}
            for i, slot in idx_to_slot.items():
                p = params[slot * 8:(slot + 1) * 8]
                hm[i] = np.array(
                    [[p[0], p[1], p[2]], [p[3], p[4], p[5]], [p[6], p[7], 1.0]],
                    dtype=np.float64,
                )
            return hm

        def _residuals(params: np.ndarray) -> np.ndarray:
            hm = _unpack(params)
            errs = []
            for src_i, ref_j, pts_s, pts_r in edges:
                if src_i not in hm or ref_j not in hm or len(pts_s) == 0:
                    continue
                # Project both strips into the shared global base frame so H_src(p_s) == H_ref(p_r)
                proj_s = _apply_h(pts_s, hm[src_i])
                proj_r = _apply_h(pts_r, hm[ref_j])
                errs.append((proj_s - proj_r).ravel())
            return np.concatenate(errs) if errs else np.zeros(1, dtype=np.float64)

        init_err = _residuals(x0_arr)
        init_rmse = float(np.sqrt(np.mean(init_err ** 2))) if len(init_err) > 0 else 0.0

        try:
            sol = least_squares(
                _residuals,
                x0_arr,
                method="trf",
                loss="huber",
                f_scale=1.5,
                max_nfev=80,
                ftol=1e-5,
            )
            final_err = _residuals(sol.x)
            final_rmse = float(np.sqrt(np.mean(final_err ** 2))) if len(final_err) > 0 else init_rmse
            if final_rmse <= init_rmse * 1.02:
                refined_map = _unpack(sol.x)
                out_transforms = list(transforms)
                for i, H in refined_map.items():
                    out_transforms[i] = H
                return out_transforms, {
                    "applied": True,
                    "edges_count": len(edges),
                    "pre_ba_rmse_px": round(init_rmse, 3),
                    "post_ba_rmse_px": round(final_rmse, 3),
                }
        except Exception as exc:
            logger.debug("Mosaic global bundle adjustment skipped: %s", exc)

        return transforms, {"applied": False, "reason": "kept_initial", "pre_ba_rmse_px": round(init_rmse, 3)}

    def compute_mosaic(
        self,
        base_idx: int = 0,
        global_ba: bool = True,
        multiband_blend: bool = True,
        gain_compensate: bool = True,
    ) -> Tuple[np.ndarray, dict]:
        """
        Align all strips with global bundle adjustment, apply radiometric gain
        balancing, and stitch via optimal Voronoi seamlines + multi-band blending.
        """
        n = len(self.images)
        if n == 0:
            raise ValueError("No images provided for mosaic generation.")
        if n == 1:
            return self.images[0], {"success": True, "count": 1, "canvas_size": self.images[0].shape}

        # Step 1: Build match graph across pairs and span initial transforms from base_idx
        transforms: List[Optional[np.ndarray]] = [None] * n
        transforms[base_idx] = np.eye(3, dtype=np.float64)
        edges: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
        pairwise_H: Dict[Tuple[int, int], np.ndarray] = {}

        # Compute direct pairs and neighbor links
        for i in range(n):
            for j in range(i + 1, n):
                H_ij, ps, pr = self._match_pair_with_pts(self.images[i], self.images[j])
                if H_ij is not None and len(ps) >= 4:
                    # Subsample very dense point clouds to keep bundle adjustment real-time
                    step = max(1, len(ps) // 80)
                    edges.append((i, j, ps[::step], pr[::step]))
                    pairwise_H[(i, j)] = H_ij
                    try:
                        pairwise_H[(j, i)] = np.linalg.inv(H_ij)
                    except np.linalg.LinAlgError:
                        pass

        # Breadth-first propagation from base_idx to align any strip via strongest path
        visited = {base_idx}
        queue = [base_idx]
        while queue:
            cur = queue.pop(0)
            H_cur = transforms[cur]
            if H_cur is None:
                continue
            for nxt in range(n):
                if nxt not in visited and (nxt, cur) in pairwise_H:
                    transforms[nxt] = H_cur @ pairwise_H[(nxt, cur)]
                    visited.add(nxt)
                    queue.append(nxt)

        # Fallback: direct pairwise match for any disconnected node
        for i in range(n):
            if transforms[i] is None:
                H_dir = self._match_pair(self.images[i], self.images[base_idx])
                if H_dir is not None:
                    transforms[i] = H_dir

        # Step 2: Optional Global N-View Bundle Adjustment
        ba_telemetry: Dict[str, Any] = {"applied": False}
        if global_ba and len(edges) >= 2:
            transforms, ba_telemetry = self._global_bundle_adjust(transforms, base_idx, edges)

        # Evaluate triplet closure if 3+ images form a closed loop (0 -> 1 -> 2 -> 0)
        closure_report = None
        if n >= 3 and (0, 1) in pairwise_H and (1, 2) in pairwise_H and (2, 0) in pairwise_H:
            try:
                closure_report = check_triplet_closure(
                    pairwise_H[(0, 1)],
                    pairwise_H[(1, 2)],
                    H_CA=pairwise_H[(2, 0)],
                    image_shape=self.images[0].shape[:2],
                )
            except Exception:
                closure_report = None

        self.transforms = transforms

        # Step 3: Compute overall bounding canvas
        corners_list = []
        valid_indices = []
        for i in range(n):
            H = transforms[i]
            if H is None:
                continue
            valid_indices.append(i)
            h_i, w_i = self.images[i].shape[:2]
            corners = np.array([[0, 0, 1], [w_i, 0, 1], [w_i, h_i, 1], [0, h_i, 1]], dtype=np.float64).T
            wc = np.dot(H, corners)
            denom = np.where(np.abs(wc[2:3, :]) > 1e-8, wc[2:3, :], 1e-8)
            wc /= denom
            corners_list.append(wc[:2, :])

        if not corners_list:
            return self.images[0], {"success": False, "count": 1, "msg": "Alignment failed"}

        all_corners = np.hstack(corners_list)
        min_x = float(np.min(all_corners[0, :]))
        max_x = float(np.max(all_corners[0, :]))
        min_y = float(np.min(all_corners[1, :]))
        max_y = float(np.max(all_corners[1, :]))

        canvas_w = int(np.ceil(max_x - min_x))
        canvas_h = int(np.ceil(max_y - min_y))
        max_limit = 8192
        if canvas_w <= 0 or canvas_h <= 0 or canvas_w > max_limit or canvas_h > max_limit:
            canvas_w = min(max(canvas_w, 256), max_limit)
            canvas_h = min(max(canvas_h, 256), max_limit)

        T = np.array([[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]], dtype=np.float64)

        warped_imgs: List[np.ndarray] = []
        dist_maps: List[np.ndarray] = []
        valid_masks: List[np.ndarray] = []

        for idx in valid_indices:
            H_final = np.dot(T, transforms[idx])
            warped = cv2.warpPerspective(self.images[idx], H_final, (canvas_w, canvas_h))
            mask = (warped > 0).astype(np.uint8)
            dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            warped_imgs.append(warped.astype(np.float32))
            dist_maps.append(dist)
            valid_masks.append(mask)

        # Step 4: Radiometric Gain Compensation relative to base anchor strip
        gains = [1.0] * len(warped_imgs)
        if gain_compensate and len(warped_imgs) > 1:
            base_pos = valid_indices.index(base_idx) if base_idx in valid_indices else 0
            base_im = warped_imgs[base_pos]
            base_m = valid_masks[base_pos] > 0
            for k in range(len(warped_imgs)):
                if k == base_pos:
                    continue
                ov = base_m & (valid_masks[k] > 0)
                if np.sum(ov) >= 32:
                    med_ref = float(np.median(base_im[ov]))
                    med_cur = float(np.median(warped_imgs[k][ov]))
                    if med_cur > 5.0:
                        g = float(np.clip(med_ref / med_cur, 0.6, 1.6))
                        gains[k] = round(g, 3)
                        warped_imgs[k] = np.clip(warped_imgs[k] * g, 0.0, 255.0)

        # Step 5: Voronoi Seamline + Cosine Feather Masks & Multi-Band Pyramid Blend
        seam_masks: List[np.ndarray] = []
        max_dist_stack = np.max(np.stack(dist_maps, axis=0), axis=0)
        canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)
        weight_sum = np.zeros((canvas_h, canvas_w), dtype=np.float32)

        for k, (warped, dist, mask) in enumerate(zip(warped_imgs, dist_maps, valid_masks)):
            max_d = float(np.max(dist))
            if max_d > 0:
                norm_d = dist / max_d
                cos_w = 0.5 * (1.0 - np.cos(np.pi * norm_d))
            else:
                cos_w = mask.astype(np.float32)

            # Emphasize Voronoi dominance near strip centers to avoid ghosting in overlap zone
            voronoi_bias = np.where(dist >= max_dist_stack - 1.5, 1.0, 0.35).astype(np.float32)
            w_eff = cos_w * voronoi_bias * mask.astype(np.float32)
            seam_masks.append(w_eff)
            canvas += warped * w_eff
            weight_sum += w_eff

        if multiband_blend and len(warped_imgs) >= 2:
            try:
                mosaic_out = _laplacian_pyramid_blend(canvas, weight_sum, warped_imgs, seam_masks, levels=4)
            except Exception as exc:
                logger.debug("Multiband pyramid blend fallback to weighted feathering: %s", exc)
                valid_px = weight_sum > 1e-4
                canvas[valid_px] /= weight_sum[valid_px]
                mosaic_out = np.clip(canvas, 0, 255).astype(np.uint8)
        else:
            valid_px = weight_sum > 1e-4
            canvas[valid_px] /= weight_sum[valid_px]
            mosaic_out = np.clip(canvas, 0, 255).astype(np.uint8)

        meta = {
            "success": True,
            "count": len(valid_indices),
            "total_images": n,
            "canvas_width": canvas_w,
            "canvas_height": canvas_h,
            "aligned_images": [self.image_names[i] for i in valid_indices],
            "bundle_adjustment": ba_telemetry,
            "gain_factors": gains,
            "multiband_blended": bool(multiband_blend and len(warped_imgs) >= 2),
            "triplet_closure": closure_report,
        }
        self.last_telemetry = meta
        return mosaic_out, meta
