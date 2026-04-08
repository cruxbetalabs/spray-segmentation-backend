import json
import os
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from app.main import filter_masks_by_paths


class FilterMasksByPathsTests(unittest.TestCase):
    def test_returns_only_masks_that_intersect_paths(self):
        pred_masks = np.zeros((3, 20, 20), dtype=bool)
        pred_masks[0, 2:6, 2:6] = True
        pred_masks[1, 10:15, 10:15] = True
        pred_masks[2, 5:10, 14:18] = True
        pred_scores = np.array([0.4, 0.95, 0.7], dtype=np.float32)
        paths = [[[11, 11], [14, 14]]]

        matched_masks, matched_scores = filter_masks_by_paths(
            pred_masks=pred_masks,
            pred_scores=pred_scores,
            paths=paths,
            image_shape=(20, 20),
            path_thickness=1,
        )

        self.assertEqual(len(matched_masks), 1)
        assert_allclose(matched_scores.tolist(), [0.95], rtol=1e-6, atol=1e-6)
        self.assertTrue(np.array_equal(matched_masks[0], pred_masks[1]))

    def test_sorts_multiple_matches_by_score_descending(self):
        pred_masks = np.zeros((3, 20, 20), dtype=bool)
        pred_masks[0, 1:4, 1:4] = True
        pred_masks[1, 4:7, 4:7] = True
        pred_masks[2, 7:10, 7:10] = True
        pred_scores = np.array([0.6, 0.98, 0.8], dtype=np.float32)
        paths = [[[2, 2], [8, 8]]]

        matched_masks, matched_scores = filter_masks_by_paths(
            pred_masks=pred_masks,
            pred_scores=pred_scores,
            paths=paths,
            image_shape=(20, 20),
            path_thickness=1,
        )

        self.assertEqual(len(matched_masks), 3)
        assert_allclose(matched_scores.tolist(), [0.98, 0.8, 0.6], rtol=1e-6, atol=1e-6)
        self.assertTrue(np.array_equal(matched_masks[0], pred_masks[1]))
        self.assertTrue(np.array_equal(matched_masks[1], pred_masks[2]))
        self.assertTrue(np.array_equal(matched_masks[2], pred_masks[0]))

    def test_path_thickness_can_capture_nearby_mask(self):
        pred_masks = np.zeros((1, 20, 20), dtype=bool)
        pred_masks[0, 10:13, 10:13] = True
        pred_scores = np.array([0.9], dtype=np.float32)
        paths = [[[8, 7], [8, 15]]]

        matched_masks, _ = filter_masks_by_paths(
            pred_masks=pred_masks,
            pred_scores=pred_scores,
            paths=paths,
            image_shape=(20, 20),
            path_thickness=1,
        )
        self.assertEqual(len(matched_masks), 0)

        matched_masks, matched_scores = filter_masks_by_paths(
            pred_masks=pred_masks,
            pred_scores=pred_scores,
            paths=paths,
            image_shape=(20, 20),
            path_thickness=5,
        )
        self.assertEqual(len(matched_masks), 1)
        assert_allclose(matched_scores.tolist(), [0.9], rtol=1e-6, atol=1e-6)


@unittest.skipUnless(
    os.getenv("RUN_DETECTRON_INTEGRATION_TEST") == "1",
    "set RUN_DETECTRON_INTEGRATION_TEST=1 to run local Detectron2 replay",
)
class PathFilterIntegrationReplayTests(unittest.TestCase):
    def test_saved_request_replays_with_non_empty_matches(self):
        try:
            from app.main import process_path_filter_image
        except ImportError as exc:
            self.skipTest(f"app import failed: {exc}")

        repo_root = Path(__file__).resolve().parents[1]
        request_dir = repo_root / "output" / "20260407_183951_237"
        image_path = request_dir / "image.png"
        result_path = request_dir / "segmentation_result.json"

        if not image_path.exists() or not result_path.exists():
            self.skipTest("saved replay fixture is not available in output/")

        payload = json.loads(result_path.read_text())
        result, ranked_masks, _ = process_path_filter_image(
            image_path=image_path,
            paths=payload["paths"],
            path_thickness=int(payload.get("path_thickness", 12)),
            device="cpu",
        )

        self.assertGreaterEqual(result["summary"]["total_masks"], 1)
        self.assertGreaterEqual(len(ranked_masks), 1)
        assert_allclose(
            [mask["score"] for mask in result["masks"][:2]],
            [0.9985617995262146, 0.9984074234962463],
            rtol=1e-6,
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
