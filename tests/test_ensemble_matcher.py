import unittest
from unittest.mock import patch, MagicMock
import numpy as np

from src.features.ensemble_matcher import fuse_keypoints, EnsembleMatcher


class TestEnsembleMatcher(unittest.TestCase):
    def test_fuse_keypoints_empty(self):
        matches = {}
        f_src, f_ref, f_conf, stats = fuse_keypoints(matches)
        self.assertEqual(len(f_src), 0)
        self.assertEqual(len(f_ref), 0)
        self.assertEqual(len(f_conf), 0)
        self.assertEqual(stats["total_fused"], 0)

    def test_fuse_keypoints_consensus_boosting(self):
        # Model 1 (e.g. RoMa) finds a match at (100, 100) -> (105, 105)
        # Model 2 (e.g. LoFTR) finds a match at (100.5, 99.8) -> (105.2, 104.9)
        matches = {
            "roma": (
                np.array([[100.0, 100.0], [200.0, 200.0]], dtype=np.float32),
                np.array([[105.0, 105.0], [210.0, 210.0]], dtype=np.float32),
                np.array([0.7, 0.8], dtype=np.float32),
            ),
            "loftr": (
                np.array([[100.5, 99.8], [300.0, 300.0]], dtype=np.float32),
                np.array([[105.2, 104.9], [315.0, 315.0]], dtype=np.float32),
                np.array([0.65, 0.9], dtype=np.float32),
            ),
        }

        f_src, f_ref, f_conf, stats = fuse_keypoints(
            matches, spatial_tolerance=3.0, consensus_boost=0.25
        )

        # 4 raw matches, 2 should merge (the one near (100, 100)), giving 3 total fused
        self.assertEqual(stats["total_raw"], 4)
        self.assertEqual(stats["total_fused"], 3)
        self.assertEqual(stats["consensus_count"], 1)

        # Find the consensus point (near 100, 100)
        dist_from_100 = np.linalg.norm(f_src - np.array([100.0, 100.0]), axis=1)
        consensus_idx = np.argmin(dist_from_100)

        # Confidence should be boosted above 0.7 + 0.25 = 0.95
        self.assertGreaterEqual(f_conf[consensus_idx], 0.90)

    def test_fuse_keypoints_conflict_resolution(self):
        # Two models pick same source point (100, 100) but predict divergent targets
        matches = {
            "model_a": (
                np.array([[100.0, 100.0]], dtype=np.float32),
                np.array([[110.0, 110.0]], dtype=np.float32),
                np.array([0.9], dtype=np.float32),
            ),
            "model_b": (
                np.array([[100.2, 100.1]], dtype=np.float32),
                np.array([[500.0, 500.0]], dtype=np.float32),  # Incompatible target!
                np.array([0.4], dtype=np.float32),
            ),
            "model_c": (
                np.array([[50.0, 50.0], [60.0, 60.0], [70.0, 70.0]], dtype=np.float32),
                np.array([[55.0, 55.0], [65.0, 65.0], [75.0, 75.0]], dtype=np.float32),
                np.array([0.8, 0.8, 0.8], dtype=np.float32),
            ),
        }

        f_src, f_ref, f_conf, stats = fuse_keypoints(matches, spatial_tolerance=3.0)

        # The conflicting cluster should NOT boost consensus and should select the higher confidence target
        dist_from_100 = np.linalg.norm(f_src - np.array([100.0, 100.0]), axis=1)
        idx_100 = np.argmin(dist_from_100)
        # Check target is (110, 110), not (500, 500)
        np.testing.assert_allclose(f_ref[idx_100], [110.0, 110.0], atol=1.0)
        self.assertTrue(np.isclose(float(f_conf[idx_100]), 0.9, rtol=1e-4), f"Expected ~0.9, got {f_conf[idx_100]}")

    def test_ensemble_matcher_fault_isolation(self):
        # Test that if one sub-matcher throws, the remaining sub-matchers succeed
        ensemble = EnsembleMatcher(models=["failing_model", "succeeding_model"])

        img_dummy = np.zeros((100, 100), dtype=np.uint8)

        with patch("src.features.ensemble_matcher.LunarMatcher") as mock_lunar:
            def side_effect(matcher_type, **kwargs):
                instance = MagicMock()
                if matcher_type == "failing_model":
                    instance.match.side_effect = RuntimeError("CUDA Out of Memory")
                else:
                    instance.match.return_value = (
                        np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0], [90.0, 100.0]], dtype=np.float32),
                        np.array([[12.0, 22.0], [32.0, 42.0], [52.0, 62.0], [72.0, 82.0], [92.0, 102.0]], dtype=np.float32),
                        np.array([0.8, 0.8, 0.8, 0.8, 0.8], dtype=np.float32),
                    )
                return instance

            mock_lunar.side_effect = side_effect

            pts_s, pts_r, conf, succeeded, stats = ensemble.match(img_dummy, img_dummy)

            self.assertIn("succeeding_model", succeeded)
            self.assertNotIn("failing_model", succeeded)
            self.assertEqual(len(pts_s), 5)

    def test_pipeline_ensemble_integration(self):
        # Verify run_registration_pipeline accepts matcher_type='ensemble'
        import tempfile
        import os
        import cv2
        from src.pipeline import run_registration_pipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = os.path.join(tmpdir, "s.png")
            p2 = os.path.join(tmpdir, "r.png")
            img = np.zeros((100, 100), dtype=np.uint8)
            cv2.circle(img, (50, 50), 20, 200, -1)
            cv2.imwrite(p1, img)
            cv2.imwrite(p2, img)

            # Mock EnsembleMatcher to return known valid correspondences
            with patch("src.pipeline.EnsembleMatcher") as mock_ens_cls:
                mock_ens = MagicMock()
                # 8 valid points with small identity shift
                pts = np.array([
                    [20.0, 20.0], [20.0, 80.0], [80.0, 20.0], [80.0, 80.0],
                    [30.0, 50.0], [50.0, 30.0], [70.0, 50.0], [50.0, 70.0],
                ], dtype=np.float32)
                mock_ens.match.return_value = (
                    pts, pts.copy(), np.ones(8, dtype=np.float32),
                    ["roma", "loftr"], {"consensus_count": 4}
                )
                mock_ens_cls.return_value = mock_ens

                s_out, r_out, res = run_registration_pipeline(
                    p1, p2, use_tps=False, matcher_type="ensemble"
                )
                self.assertIn("ENSEMBLE", res["method_used"])
                self.assertEqual(res["inlier_count"], 8)

    def test_ensemble_sift_variants_concurrent_expansion(self):
        # Verify EnsembleMatcher combines LoFTR, RoMa v2 and SIFT variants concurrently
        ens = EnsembleMatcher(models=["roma_v2", "loftr", "sift_variants"])
        self.assertIn("roma_v2", ens.models)
        self.assertIn("loftr", ens.models)
        self.assertIn("rootsift", ens.models)
        self.assertIn("tile_sift", ens.models)

    def test_fuse_keypoints_gate4_zero_hallucination(self):
        # Deep transformer + SIFT variant fusion where one engine returns 0 matches
        matches = {
            "roma_v2": (
                np.array([[100.0, 100.0], [200.0, 200.0]], dtype=np.float32),
                np.array([[104.0, 104.0], [204.0, 204.0]], dtype=np.float32),
                np.array([0.85, 0.90], dtype=np.float32),
            ),
            "loftr": (
                np.array([[100.2, 99.9]], dtype=np.float32),
                np.array([[104.1, 103.9]], dtype=np.float32),
                np.array([0.88], dtype=np.float32),
            ),
            "rootsift": (
                np.array([[100.1, 100.0]], dtype=np.float32),
                np.array([[104.0, 104.0]], dtype=np.float32),
                np.array([0.95], dtype=np.float32),
            ),
            "tile_sift": (
                np.empty((0, 2), dtype=np.float32),
                np.empty((0, 2), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            ),
        }

        f_src, f_ref, f_conf, stats = fuse_keypoints(matches)
        
        # Gate 4: Zero matches MUST have 0.0% weight
        self.assertEqual(stats["model_counts"]["tile_sift"], 0)
        self.assertEqual(stats["fusion_weights"]["tile_sift"], 0.0)
        self.assertNotEqual(stats["dominant_engine"], "tile_sift")

        # Consensus between RoMa v2, LoFTR, and RootSIFT should be detected
        self.assertGreaterEqual(stats["consensus_count"], 1)
        self.assertGreater(stats["fusion_weights"]["rootsift"], 0.0)
        self.assertGreater(stats["fusion_weights"]["roma_v2"], 0.0)

    def test_super_ensemble_expansion(self):
        # Verify DEFAULT_MODELS contains all 6 core components:
        # RoMa v2, LoFTR, RootSIFT, Tile-SIFT, YOLO11, and RIFT2
        ens = EnsembleMatcher()
        self.assertIn("roma_v2", ens.models)
        self.assertIn("loftr", ens.models)
        self.assertIn("rootsift", ens.models)
        self.assertIn("tile_sift", ens.models)
        self.assertIn("yolo11", ens.models)
        self.assertIn("rift2", ens.models)

        # Verify alias 'super_ensemble' expansion
        ens_all = EnsembleMatcher(models=["super_ensemble"])
        self.assertIn("yolo11", ens_all.models)
        self.assertIn("rift2", ens_all.models)
        self.assertIn("superglue", ens_all.models)

    def test_yolo11_and_rift2_dispatch(self):
        # Test that _run_yolo11 and _run_rift2 are dispatched cleanly in match()
        ens = EnsembleMatcher(models=["yolo11", "rift2"])
        img_dummy = np.zeros((100, 100), dtype=np.uint8)

        mock_pts = np.array([[25.0, 25.0], [50.0, 50.0], [75.0, 75.0]], dtype=np.float32)
        mock_conf = np.array([0.9, 0.85, 0.88], dtype=np.float32)

        with patch("src.features.ensemble_matcher._run_yolo11") as mock_yolo, \
             patch("src.features.ensemble_matcher._run_rift2") as mock_rift:
            mock_yolo.return_value = (mock_pts, mock_pts.copy(), mock_conf)
            mock_rift.return_value = (mock_pts, mock_pts.copy(), mock_conf)

            pts_s, pts_r, conf, succeeded, stats = ens.match(img_dummy, img_dummy)
            self.assertIn("yolo11", succeeded)
            self.assertIn("rift2", succeeded)
            self.assertGreaterEqual(stats["total_fused"], 1)
            self.assertGreaterEqual(stats["consensus_count"], 1)

    def test_epipolar_filter_pruning(self):
        from src.matching.epipolar_filter import epipolar_filter_matches
        import cv2
        np.random.seed(42)
        inliers_s = np.random.uniform(50, 800, (30, 2)).astype(np.float32)
        M = np.array([[1.0, 0.02, 30.0], [-0.02, 1.0, 15.0]], dtype=np.float32)
        inliers_r = cv2.transform(inliers_s.reshape(-1, 1, 2), M).reshape(-1, 2)

        # Gross outliers violating epipolar lines
        outliers_s = np.random.uniform(100, 700, (5, 2)).astype(np.float32)
        outliers_r = np.random.uniform(100, 700, (5, 2)).astype(np.float32)

        pts_s = np.vstack([inliers_s, outliers_s])
        pts_r = np.vstack([inliers_r, outliers_r])

        f_s, f_r, _, mask, stats = epipolar_filter_matches(pts_s, pts_r, threshold_px=3.0)
        self.assertTrue(stats["applied"])
        self.assertGreaterEqual(stats["pruned_outliers"], 3)
        self.assertLess(len(f_s), len(pts_s))


if __name__ == "__main__":
    unittest.main()

