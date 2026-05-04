import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from app.color_filter import (
    ColorFilterSettings,
    build_palette_lab,
    classify_mask_color,
    normalize_palette_entries,
    resolve_selected_color,
    rgb_uint8_to_lab,
)
from app.main import flask_app


def build_test_image_bytes(color: tuple[int, int, int] = (255, 0, 0)) -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", (8, 8), color)
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class ColorFilterHelpersTests(unittest.TestCase):
    def test_normalize_palette_rejects_duplicate_names(self):
        with self.assertRaisesRegex(ValueError, "duplicates color 'red'"):
            normalize_palette_entries(
                [
                    {"name": "red", "rgb": [192, 29, 29]},
                    {"name": "Red", "rgb": [180, 30, 30]},
                ]
            )

    def test_resolve_selected_color_is_case_insensitive(self):
        palette = normalize_palette_entries(
            [
                {"name": "red", "rgb": [192, 29, 29]},
                {"name": "blue", "rgb": [46, 92, 196]},
            ]
        )

        self.assertEqual(resolve_selected_color("Red", palette), "red")

    def test_classify_mask_color_prefers_matching_palette_entry(self):
        palette = normalize_palette_entries(
            [
                {"name": "red", "rgb": [192, 29, 29]},
                {"name": "blue", "rgb": [46, 92, 196]},
            ]
        )
        palette_lab = build_palette_lab(palette)

        image_rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        image_rgb[:, :] = [200, 30, 30]
        image_lab = rgb_uint8_to_lab(image_rgb)
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        mask = np.ones((8, 8), dtype=bool)

        result = classify_mask_color(
            image_rgb=image_rgb,
            image_lab=image_lab,
            image_hsv=image_hsv,
            mask=mask,
            palette=palette,
            palette_lab=palette_lab,
            settings=ColorFilterSettings(mask_erode_px=0, min_valid_pixels=1),
        )

        self.assertEqual(result["predicted_color"], "red")
        self.assertGreater(
            result["color_probabilities"]["red"],
            result["color_probabilities"]["blue"],
        )


class ColorFilterEndpointTests(unittest.TestCase):
    def test_segment_route_supports_color_filter_mode(self):
        stub_result = {
            "selected_color": "red",
            "palette": [{"name": "red", "rgb": [192, 29, 29]}],
            "masks": [
                {
                    "score": 0.98,
                    "area": 42,
                    "bbox": {
                        "x1": 1.0,
                        "y1": 2.0,
                        "x2": 5.0,
                        "y2": 6.0,
                        "width": 4.0,
                        "height": 4.0,
                        "center_x": 3.0,
                        "center_y": 4.0,
                    },
                    "polygon": [[1.0, 2.0], [5.0, 2.0], [5.0, 6.0], [1.0, 6.0]],
                    "image_dimensions": {"width": 8, "height": 8},
                    "predicted_color": "red",
                    "predicted_color_confidence": 0.91,
                }
            ],
            "summary": {
                "total_masks": 1,
                "total_matching_masks": 1,
                "total_detected_instances": 3,
                "best_score": 0.98,
            },
            "performance": {"device": "cpu", "timings_ms": {}},
            "color_filter_settings": {},
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            with flask_app.test_client() as client, patch(
                "app.main.create_output_dir",
                return_value=("20260408_151614_000", output_dir),
            ), patch(
                "app.main.process_color_filter_image",
                return_value=(
                    stub_result,
                    [],
                    np.zeros((8, 8, 3), dtype=np.uint8),
                ),
            ) as mock_process:
                response = client.post(
                    "/api/segment",
                    data={
                        "mode": "color_filter",
                        "color": "red",
                        "palette": json.dumps(
                            [{"name": "red", "rgb": [192, 29, 29]}]
                        ),
                        "visualize": "false",
                        "image": (
                            io.BytesIO(build_test_image_bytes()),
                            "holds.png",
                        ),
                    },
                    content_type="multipart/form-data",
                )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["metadata"]["mode"], "color_filter")
        self.assertEqual(payload["selected_color"], "red")
        self.assertEqual(payload["summary"]["total_matching_masks"], 1)

        args, kwargs = mock_process.call_args
        self.assertEqual(args[1], "red")
        self.assertEqual(args[2], [{"name": "red", "rgb": [192, 29, 29]}])
        self.assertIsNone(kwargs["device"])


if __name__ == "__main__":
    unittest.main()
