#!/usr/bin/env python3
"""
Flask REST API for SAM2 Image Segmentation

Provides a REST API endpoint for segmenting objects in images using SAM2
or Detectron2-based path and color filtering.
Designed for iOS client integration using multipart/form-data.

Endpoint: POST /api/segment
- Accepts: multipart/form-data with 'image' field
- Query params / form fields depend on the selected mode
- Returns: JSON with segmentation masks and polygon data

@todo: Add authentication/API keys
@todo: Add rate limiting
@todo: Add support for multiple points
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from werkzeug.utils import secure_filename
import signal
from time import perf_counter

from asgiref.wsgi import WsgiToAsgi
from flask import Flask, request, jsonify
import torch
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from app.color_filter import (
    DEFAULT_COLOR_FILTER_SETTINGS,
    ColorFilterSettings,
    classify_detectron_masks,
    default_palette_payload,
    normalize_palette_entries,
    preprocess_color_image,
    resolve_selected_color,
    validate_color_filter_settings,
)


app = Flask(__name__)

# Configuration
REPO_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = REPO_ROOT / "output"
ALLOWED_EXTENSIONS = {
    "png",
    "jpg",
    "jpeg",
    "heic",
    "heif",
    "webp",
    "gif",
    "tiff",
    "avif",
}
CHECKPOINT = (REPO_ROOT / "sam" / "checkpoints" / "sam2.1_hiera_small.pt").resolve()
MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
PATH_FILTER_CHECKPOINT = (REPO_ROOT / "models" / "baseline_20260407.pth").resolve()
PATH_FILTER_ANNOTATIONS = (REPO_ROOT / "models" / "instances_train.json").resolve()
PATH_FILTER_MODEL_CONFIG = (
    REPO_ROOT
    / "detectron2"
    / "configs"
    / "COCO-InstanceSegmentation"
    / "mask_rcnn_R_50_FPN_3x.yaml"
).resolve()
COLOR_FILTER_CHECKPOINT_CANDIDATES = (
    (REPO_ROOT / "models" / "baseline_20260407_v2.pth").resolve(),
    PATH_FILTER_CHECKPOINT,
)
COLOR_FILTER_ANNOTATIONS = PATH_FILTER_ANNOTATIONS
COLOR_FILTER_MODEL_CONFIG = PATH_FILTER_MODEL_CONFIG
DEFAULT_PATH_THICKNESS = 12
REQUEST_TIMEOUT = 60  # 1 minute in seconds
MAX_DEBUG_VISUALIZATIONS = 3

# Global predictors (initialized on first request to save startup time)
predictor = None
path_filter_predictor = None
color_filter_predictor = None
path_filter_categories = None


def get_inference_device(device=None):
    """Resolve the device used for inference."""
    if device is not None:
        return device

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def get_path_filter_inference_device(device=None):
    """Resolve the device used for Detectron2-backed modes."""
    if device is None or str(device).lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    normalized = str(device).lower()
    if normalized == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available on this machine.")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError(
            "Detectron-based modes support only 'cpu', 'cuda', or 'auto' devices."
        )
    return normalized


def timeout_handler(signum, frame):
    """Handle request timeout."""
    raise TimeoutError("Request exceeded maximum processing time")


def allowed_file(filename):
    """Check if file extension is allowed."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_request_value(name, default=None):
    """Read a request parameter from query args first, then multipart form fields."""
    if name in request.args:
        return request.args.get(name)
    if name in request.form:
        return request.form.get(name)
    return default


def parse_bool_param(value, default=False):
    """Parse boolean-like request parameters."""
    if value is None:
        return default
    return str(value).strip().lower() in {"true", "1", "yes"}


def parse_segment_mode():
    """Parse the requested segmentation mode."""
    mode = str(get_request_value("mode", "point")).strip().lower()
    if mode not in {"point", "path_filter", "color_filter"}:
        raise ValueError(
            "Unsupported mode. Expected 'point', 'path_filter', or 'color_filter'."
        )
    return mode


def create_output_dir():
    """Create a per-request output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    output_dir = UPLOAD_FOLDER / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    return timestamp, output_dir


def parse_point_prompt():
    """Parse a single point prompt from the request."""
    x = get_request_value("x")
    y = get_request_value("y")
    if x is None or y is None:
        raise ValueError("Both 'x' and 'y' coordinates are required")

    try:
        return float(x), float(y)
    except ValueError as exc:
        raise ValueError("Coordinates must be valid numbers") from exc


def parse_paths_prompt():
    """Parse a list of polyline prompts from the request."""
    raw_paths = get_request_value("paths")
    if not raw_paths:
        raise ValueError(
            "'paths' is required when mode=path_filter (JSON array of paths)"
        )

    try:
        parsed_paths = json.loads(raw_paths)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid 'paths' JSON: {exc.msg}") from exc

    if not isinstance(parsed_paths, list) or len(parsed_paths) == 0:
        raise ValueError("'paths' must be a non-empty JSON array")

    normalized_paths = []
    for path_index, path in enumerate(parsed_paths):
        if not isinstance(path, list):
            raise ValueError(f"Path {path_index} must be an array of [x, y] points")
        if len(path) < 2:
            raise ValueError(f"Path {path_index} must contain at least 2 points")

        normalized_path = []
        for point_index, point in enumerate(path):
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(
                    f"Path {path_index} point {point_index} must be a [x, y] pair"
                )

            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Path {path_index} point {point_index} must contain numeric values"
                ) from exc

            normalized_path.append([x, y])

        normalized_paths.append(normalized_path)

    return normalized_paths


def parse_path_thickness():
    """Parse the optional path thickness used for rasterized path matching."""
    raw_value = get_request_value("path_thickness", str(DEFAULT_PATH_THICKNESS))
    try:
        thickness = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("'path_thickness' must be an integer") from exc

    if thickness < 1:
        raise ValueError("'path_thickness' must be at least 1")

    return thickness


def parse_color_filter_color():
    """Parse the requested target color for color-filter mode."""
    return str(get_request_value("color", "")).strip()


def parse_color_filter_palette():
    """Parse an optional custom palette for color-filter mode."""
    raw_palette = get_request_value("palette")
    if raw_palette is None or str(raw_palette).strip() == "":
        return default_palette_payload()

    try:
        parsed_palette = json.loads(raw_palette)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid 'palette' JSON: {exc.msg}") from exc

    return normalize_palette_entries(parsed_palette)


def load_path_filter_categories():
    """Load COCO categories for the fine-tuned Detectron2 path-filter model."""
    global path_filter_categories

    if path_filter_categories is None:
        if not PATH_FILTER_ANNOTATIONS.exists():
            raise FileNotFoundError(
                f"Detectron2 annotations not found: {PATH_FILTER_ANNOTATIONS}"
            )

        data = json.loads(PATH_FILTER_ANNOTATIONS.read_text())
        categories = data.get("categories", [])
        if not categories:
            raise RuntimeError(
                f"No categories found in Detectron2 annotations: {PATH_FILTER_ANNOTATIONS}"
            )

        path_filter_categories = sorted(
            categories, key=lambda category: int(category["id"])
        )

    return path_filter_categories


def default_color_filter_checkpoint_path():
    """Resolve the default checkpoint path for color-filter mode."""
    for candidate in COLOR_FILTER_CHECKPOINT_CANDIDATES:
        if candidate.exists():
            return candidate
    return COLOR_FILTER_CHECKPOINT_CANDIDATES[0]


def init_predictor(device=None):
    """
    Initialize the SAM2 predictor (lazy loading).

    Args:
        device: Device to run inference on. If None, auto-selects the best available.

    Returns:
        SAM2ImagePredictor: Initialized predictor
    """
    global predictor

    if predictor is None:
        # Auto-select device if not specified
        device = get_inference_device(device)
        print(f"[Init] Loading SAM2 model on device: {device}")

        torch_device = torch.device(device)

        # Build SAM2 model
        sam2_model = build_sam2(MODEL_CONFIG, CHECKPOINT, device=torch_device)
        predictor = SAM2ImagePredictor(sam2_model)

    return predictor


def init_path_filter_predictor(device=None):
    """
    Initialize the Detectron2 baseline predictor used for path filtering.

    Args:
        device: Device to run inference on. If None, auto-selects cpu/cuda.

    Returns:
        DefaultPredictor: Initialized Detectron2 predictor
    """
    global path_filter_predictor

    if path_filter_predictor is None:
        if not PATH_FILTER_CHECKPOINT.exists():
            raise FileNotFoundError(
                f"Detectron2 checkpoint not found: {PATH_FILTER_CHECKPOINT}"
            )
        categories = load_path_filter_categories()
        if not PATH_FILTER_MODEL_CONFIG.exists():
            raise FileNotFoundError(
                f"Detectron2 config not found: {PATH_FILTER_MODEL_CONFIG}"
            )

        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
        except ImportError as exc:
            raise RuntimeError(
                "Detectron2 import failed while initializing mode=path_filter. "
                f"python={sys.executable}; import_error={exc.__class__.__name__}: {exc}"
            ) from exc

        device = get_path_filter_inference_device(device)
        print(f"[Init] Loading Detectron2 path-filter model on device: {device}")

        cfg = get_cfg()
        cfg.merge_from_file(str(PATH_FILTER_MODEL_CONFIG))
        cfg.MODEL.WEIGHTS = str(PATH_FILTER_CHECKPOINT)
        cfg.MODEL.DEVICE = device
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(categories)
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        cfg.TEST.DETECTIONS_PER_IMAGE = 300
        cfg.INPUT.MIN_SIZE_TEST = 640
        cfg.INPUT.MAX_SIZE_TEST = 1024
        path_filter_predictor = DefaultPredictor(cfg)

    return path_filter_predictor


def init_color_filter_predictor(device=None):
    """
    Initialize the Detectron2 baseline predictor used for color filtering.

    Args:
        device: Device to run inference on. If None, auto-selects cpu/cuda.

    Returns:
        DefaultPredictor: Initialized Detectron2 predictor
    """
    global color_filter_predictor

    if color_filter_predictor is None:
        checkpoint_path = default_color_filter_checkpoint_path()
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Detectron2 checkpoint not found: {checkpoint_path}"
            )

        categories = load_path_filter_categories()
        if not COLOR_FILTER_MODEL_CONFIG.exists():
            raise FileNotFoundError(
                f"Detectron2 config not found: {COLOR_FILTER_MODEL_CONFIG}"
            )

        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
        except ImportError as exc:
            raise RuntimeError(
                "Detectron2 import failed while initializing mode=color_filter. "
                f"python={sys.executable}; import_error={exc.__class__.__name__}: {exc}"
            ) from exc

        device = get_path_filter_inference_device(device)
        print(f"[Init] Loading Detectron2 color-filter model on device: {device}")

        cfg = get_cfg()
        cfg.merge_from_file(str(COLOR_FILTER_MODEL_CONFIG))
        cfg.MODEL.WEIGHTS = str(checkpoint_path)
        cfg.MODEL.DEVICE = device
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(categories)
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = DEFAULT_COLOR_FILTER_SETTINGS.score_thresh
        cfg.TEST.DETECTIONS_PER_IMAGE = (
            DEFAULT_COLOR_FILTER_SETTINGS.detections_per_image
        )
        cfg.INPUT.MIN_SIZE_TEST = DEFAULT_COLOR_FILTER_SETTINGS.min_size_test
        cfg.INPUT.MAX_SIZE_TEST = DEFAULT_COLOR_FILTER_SETTINGS.max_size_test
        color_filter_predictor = DefaultPredictor(cfg)

    return color_filter_predictor


def load_image_for_segmentation(image_path):
    """Load an image with orientation normalization for model inference."""
    with Image.open(str(image_path)) as image_file:
        normalized_image = ImageOps.exif_transpose(image_file)

        if normalized_image.mode != "RGB":
            normalized_image = normalized_image.convert("RGB")

        return np.array(normalized_image)


def extract_polygon_from_mask(mask):
    """
    Extract polygon coordinates from a binary mask.

    Args:
        mask: Binary mask (2D numpy array)

    Returns:
        List of [x, y] coordinates forming the polygon
    """
    # Ensure mask is uint8
    mask_uint8 = mask.astype(np.uint8)

    # Find contours
    contours, _ = cv2.findContours(
        mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return []

    # Get the largest contour (main shape)
    largest_contour = max(contours, key=cv2.contourArea)

    # Simplify polygon to reduce number of points
    epsilon = 0.005 * cv2.arcLength(largest_contour, True)
    approx_polygon = cv2.approxPolyDP(largest_contour, epsilon, True)

    # Convert to list of [x, y] coordinates
    polygon = approx_polygon.reshape(-1, 2).tolist()

    return [[float(x), float(y)] for x, y in polygon]


def extract_mask_data(mask, score, image_shape):
    """
    Extract detailed information from a segmentation mask.

    Args:
        mask: Binary mask (2D numpy array)
        score: Confidence score for the mask
        image_shape: Original image shape (height, width)

    Returns:
        Dictionary containing mask information
    """
    # Calculate bounding box
    y_indices, x_indices = np.where(mask)

    if len(x_indices) == 0 or len(y_indices) == 0:
        return None

    x1, x2 = float(x_indices.min()), float(x_indices.max())
    y1, y2 = float(y_indices.min()), float(y_indices.max())

    # Extract polygon
    polygon = extract_polygon_from_mask(mask)

    mask_data = {
        "score": float(score),
        "area": int(np.sum(mask)),
        "bbox": {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "width": x2 - x1,
            "height": y2 - y1,
            "center_x": (x1 + x2) / 2,
            "center_y": (y1 + y2) / 2,
        },
        "polygon": polygon,
        "image_dimensions": {
            "width": image_shape[1],
            "height": image_shape[0],
        },
    }

    return mask_data


def create_visualization(image, mask, output_path):
    """
    Create and save visualization image with segmentation mask overlay.

    Args:
        image: Original image (numpy array)
        mask: Binary mask (2D numpy array)
        output_path: Path to save the visualization

    Returns:
        Path: Path to the saved visualization image
    """
    # Create a copy of the image
    vis_img = image.copy()

    # Ensure mask is boolean type for indexing
    mask_bool = mask.astype(bool)

    # Create colored overlay for mask
    overlay = np.zeros_like(image)
    overlay[mask_bool] = [0, 255, 0]  # Green color for mask

    # Blend with original image
    vis_img = cv2.addWeighted(vis_img, 0.7, overlay, 0.3, 0)

    # Draw contour
    mask_uint8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(vis_img, contours, -1, (0, 255, 0), 2)

    # Save the visualization
    cv2.imwrite(str(output_path), cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))

    return output_path


def create_polygon_debug_image(
    image,
    mask_data_list,
    point_coords,
    output_path,
    paths=None,
    path_thickness=DEFAULT_PATH_THICKNESS,
):
    """
    Create a debug visualization showing polygon contours for detected segments.

    Args:
        image: Original image (numpy array)
        mask_data_list: List of mask data dictionaries
        point_coords: Original point coordinates [x, y]
        output_path: Path to save the debug image
        paths: Optional list of polyline prompts
        path_thickness: Polyline thickness in image pixels

    Returns:
        Path: Path to the saved debug image
    """
    # Create a copy for drawing (convert RGB to BGR for OpenCV)
    debug_img = cv2.cvtColor(image.copy(), cv2.COLOR_RGB2BGR)

    for idx, mask_data in enumerate(mask_data_list):
        if "polygon" not in mask_data or not mask_data["polygon"]:
            continue

        # Get polygon points
        polygon = mask_data["polygon"]
        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))

        # Color based on score (higher score = more green)
        score = mask_data["score"]
        color = (0, int(255 * score), int(255 * (1 - score)))

        # Draw filled polygon with transparency
        overlay = debug_img.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.3, debug_img, 0.7, 0, debug_img)

        # Draw polygon outline
        cv2.polylines(debug_img, [pts], True, color, 2)

        # Draw polygon vertices
        for point in polygon:
            cv2.circle(debug_img, (int(point[0]), int(point[1])), 3, (0, 0, 255), -1)

        # Add label with mask number and score
        center_x = int(mask_data["bbox"]["center_x"])
        center_y = int(mask_data["bbox"]["center_y"])
        label = f"Mask {idx + 1} (score: {score:.3f})"

        # Add text background
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            debug_img,
            (center_x - 5, center_y - text_height - 5),
            (center_x + text_width + 5, center_y + 5),
            (0, 0, 0),
            -1,
        )

        # Add text
        cv2.putText(
            debug_img,
            label,
            (center_x, center_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Draw the input point
    if point_coords is not None:
        cv2.circle(
            debug_img,
            (int(point_coords[0]), int(point_coords[1])),
            8,
            (255, 0, 0),
            -1,
        )
        cv2.circle(
            debug_img,
            (int(point_coords[0]), int(point_coords[1])),
            10,
            (255, 255, 255),
            2,
        )

    if paths:
        draw_thickness = max(1, int(round(path_thickness / 3)))
        for path in paths:
            path_points = np.array(
                [[int(round(x)), int(round(y))] for x, y in path], dtype=np.int32
            )
            cv2.polylines(
                debug_img,
                [path_points],
                False,
                (0, 255, 255),
                draw_thickness,
            )

    # Save the debug image
    cv2.imwrite(str(output_path), debug_img)

    return output_path


def build_mask_response(prompt_payload, image_shape, masks, scores, device, timings):
    """Serialize a list of masks into the API response schema."""
    masks_data = []
    ranked_masks = []

    for mask, score in zip(masks, scores):
        mask_data = extract_mask_data(mask, score, image_shape)
        if mask_data:
            masks_data.append(mask_data)
            ranked_masks.append(mask)

    result = {
        **prompt_payload,
        "masks": masks_data,
        "summary": {
            "total_masks": len(masks_data),
            "best_score": float(masks_data[0]["score"]) if masks_data else 0.0,
        },
        "performance": {
            "device": device,
            "timings_ms": timings,
        },
    }

    return result, ranked_masks


def filter_masks_by_paths(pred_masks, pred_scores, paths, image_shape, path_thickness):
    """Return masks whose pixels intersect one or more rasterized client paths."""
    path_mask = np.zeros(image_shape, dtype=np.uint8)
    for path in paths:
        rasterized_path = np.array(
            [[int(round(x)), int(round(y))] for x, y in path], dtype=np.int32
        )
        cv2.polylines(
            path_mask,
            [rasterized_path],
            False,
            1,
            thickness=path_thickness,
        )

    path_mask_bool = path_mask.astype(bool)
    overlap_mask = np.any(pred_masks & path_mask_bool[None, :, :], axis=(1, 2))
    matched_indices = np.flatnonzero(overlap_mask)

    if matched_indices.size == 0:
        return [], np.array([], dtype=np.float32)

    matched_scores_array = pred_scores[matched_indices].astype(np.float32, copy=False)
    sorted_indices = np.argsort(matched_scores_array)[::-1]
    sorted_masks = [pred_masks[matched_indices[index]] for index in sorted_indices]
    sorted_scores = matched_scores_array[sorted_indices]
    return sorted_masks, sorted_scores


def process_image(image_path, x, y, device=None):
    """
    Process an image and segment the object at the given point.

    Args:
        image_path: Path to the image file
        x: X-coordinate of the point
        y: Y-coordinate of the point
        device: Device to run inference on (None for auto-detection)

    Returns:
        tuple: (result dict, ranked_masks, image) - Segmentation results, valid masks
        sorted by score, and original image
    """
    timings = {}

    total_start = perf_counter()

    load_start = perf_counter()
    image = load_image_for_segmentation(image_path)
    timings["image_load_ms"] = round((perf_counter() - load_start) * 1000, 2)

    # Validate coordinates
    height, width = image.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(
            f"Coordinates ({x}, {y}) are out of bounds for image size ({width}, {height})"
        )

    device = get_inference_device(device)
    print(f"[Request] Inference device: {device}")

    # Initialize predictor
    predictor_init_start = perf_counter()
    pred = init_predictor(device)
    timings["predictor_init_ms"] = round(
        (perf_counter() - predictor_init_start) * 1000, 2
    )

    # Run inference
    inference_start = perf_counter()
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        set_image_start = perf_counter()
        pred.set_image(image)
        timings["set_image_ms"] = round((perf_counter() - set_image_start) * 1000, 2)

        predict_start = perf_counter()
        masks, scores, logits = pred.predict(
            point_coords=np.array([[x, y]]),
            point_labels=np.array([1]),  # 1 = foreground point
            multimask_output=True,
        )
        timings["predict_ms"] = round((perf_counter() - predict_start) * 1000, 2)
    timings["inference_total_ms"] = round((perf_counter() - inference_start) * 1000, 2)

    # Sort masks by score in descending order
    sorted_indices = np.argsort(scores)[::-1]
    masks = masks[sorted_indices]
    scores = scores[sorted_indices]

    # Extract data for all masks
    mask_extract_start = perf_counter()
    result, ranked_masks = build_mask_response(
        prompt_payload={"point": {"x": float(x), "y": float(y)}},
        image_shape=image.shape[:2],
        masks=masks,
        scores=scores,
        device=device,
        timings={},
    )
    timings["mask_extract_ms"] = round((perf_counter() - mask_extract_start) * 1000, 2)
    timings["total_process_ms"] = round((perf_counter() - total_start) * 1000, 2)
    result["performance"]["timings_ms"] = timings

    return result, ranked_masks, image


def process_path_filter_image(image_path, paths, path_thickness, device=None):
    """
    Process an image with the Detectron2 baseline, returning only masks that
    intersect one or more client-provided paths.

    Args:
        image_path: Path to the image file
        paths: List of polyline prompts in image coordinates
        path_thickness: Path thickness in image pixels
        device: Device to run inference on (None for auto-detection)

    Returns:
        tuple: (result dict, ranked_masks, image) - Filtered segmentation results,
        filtered masks sorted by score, and original image in RGB
    """
    timings = {}
    total_start = perf_counter()

    load_start = perf_counter()
    image = load_image_for_segmentation(image_path)
    timings["image_load_ms"] = round((perf_counter() - load_start) * 1000, 2)

    height, width = image.shape[:2]
    for path_index, path in enumerate(paths):
        for point_index, (x, y) in enumerate(path):
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(
                    f"Path {path_index} point {point_index} ({x}, {y}) is out of bounds "
                    f"for image size ({width}, {height})"
                )

    device = get_path_filter_inference_device(device)
    print(f"[Path Filter Request] Inference device: {device}")

    predictor_init_start = perf_counter()
    pred = init_path_filter_predictor(device)
    timings["predictor_init_ms"] = round(
        (perf_counter() - predictor_init_start) * 1000, 2
    )

    predict_start = perf_counter()
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    outputs = pred(image_bgr)
    timings["predict_ms"] = round((perf_counter() - predict_start) * 1000, 2)

    instances = outputs["instances"].to("cpu")

    filter_start = perf_counter()
    matched_masks = []
    if instances.has("pred_masks"):
        pred_masks = instances.pred_masks.numpy()
        pred_scores = (
            instances.scores.numpy()
            if instances.has("scores")
            else np.ones(len(pred_masks), dtype=np.float32)
        )
        path_mask_start = perf_counter()
        matched_masks, matched_scores_array = filter_masks_by_paths(
            pred_masks=pred_masks,
            pred_scores=pred_scores,
            paths=paths,
            image_shape=(height, width),
            path_thickness=path_thickness,
        )
        timings["path_mask_ms"] = round((perf_counter() - path_mask_start) * 1000, 2)
    else:
        matched_scores_array = np.array([], dtype=np.float32)
        timings["path_mask_ms"] = 0.0
    timings["filter_ms"] = round((perf_counter() - filter_start) * 1000, 2)
    mask_extract_start = perf_counter()
    result, ranked_masks = build_mask_response(
        prompt_payload={
            "paths": paths,
            "path_thickness": int(path_thickness),
        },
        image_shape=image.shape[:2],
        masks=matched_masks,
        scores=matched_scores_array,
        device=device,
        timings={},
    )
    timings["mask_extract_ms"] = round((perf_counter() - mask_extract_start) * 1000, 2)
    timings["total_process_ms"] = round((perf_counter() - total_start) * 1000, 2)
    result["performance"]["timings_ms"] = timings

    return result, ranked_masks, image


def process_color_filter_image(
    image_path,
    selected_color,
    palette,
    device=None,
    settings: ColorFilterSettings = DEFAULT_COLOR_FILTER_SETTINGS,
):
    """
    Process an image with the Detectron2 baseline and keep only masks whose
    classified route color matches the requested target color.

    Args:
        image_path: Path to the image file
        selected_color: Requested color name
        palette: Route-color palette to classify against
        device: Device to run inference on (None for auto-detection)
        settings: Color preprocessing and classification settings

    Returns:
        tuple: (result dict, ranked_masks, image) - Filtered segmentation results,
        matching masks sorted by segmentation score, and original image in RGB
    """
    validate_color_filter_settings(settings)
    normalized_palette = normalize_palette_entries(palette)
    normalized_color = resolve_selected_color(selected_color, normalized_palette)

    timings = {}
    total_start = perf_counter()

    load_start = perf_counter()
    image = load_image_for_segmentation(image_path)
    timings["image_load_ms"] = round((perf_counter() - load_start) * 1000, 2)

    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    preprocess_start = perf_counter()
    preprocessed_color_bgr = preprocess_color_image(image_bgr, settings)
    timings["color_preprocess_ms"] = round(
        (perf_counter() - preprocess_start) * 1000, 2
    )

    device = get_path_filter_inference_device(device)
    print(f"[Color Filter Request] Inference device: {device}")

    predictor_init_start = perf_counter()
    pred = init_color_filter_predictor(device)
    timings["predictor_init_ms"] = round(
        (perf_counter() - predictor_init_start) * 1000, 2
    )

    predict_start = perf_counter()
    outputs = pred(image_bgr)
    timings["predict_ms"] = round((perf_counter() - predict_start) * 1000, 2)

    instances = outputs["instances"].to("cpu")
    total_detected_instances = 0
    matching_detections = []

    classify_start = perf_counter()
    if instances.has("pred_masks"):
        pred_masks = instances.pred_masks.numpy()
        total_detected_instances = int(len(pred_masks))
        pred_scores = (
            instances.scores.numpy()
            if instances.has("scores")
            else np.ones(total_detected_instances, dtype=np.float32)
        )
        pred_classes = (
            instances.pred_classes.numpy()
            if instances.has("pred_classes")
            else np.zeros(total_detected_instances, dtype=np.int64)
        )
        pred_boxes = instances.pred_boxes.tensor.numpy()
        class_names = load_path_filter_categories()
        detections = classify_detectron_masks(
            image_bgr=image_bgr,
            color_image_bgr=preprocessed_color_bgr,
            pred_masks=pred_masks,
            pred_boxes=pred_boxes,
            pred_scores=pred_scores,
            pred_classes=pred_classes,
            class_names=[category["name"] for category in class_names],
            palette=normalized_palette,
            settings=settings,
        )
        matching_detections = [
            detection
            for detection in detections
            if detection.predicted_color == normalized_color
        ]
        matching_detections.sort(
            key=lambda detection: detection.segmentation_score, reverse=True
        )
    timings["color_classify_ms"] = round(
        (perf_counter() - classify_start) * 1000, 2
    )

    mask_extract_start = perf_counter()
    masks_data = []
    ranked_masks = []
    for detection in matching_detections:
        mask_data = extract_mask_data(
            detection.full_mask,
            detection.segmentation_score,
            image.shape[:2],
        )
        if not mask_data:
            continue

        mask_data.update(
            {
                "segmentation_label": detection.segmentation_label,
                "predicted_color": detection.predicted_color,
                "predicted_color_rgb": [
                    int(value) for value in detection.predicted_color_rgb
                ],
                "predicted_color_confidence": float(
                    detection.predicted_color_confidence
                ),
                "representative_rgb": detection.representative_rgb,
                "representative_lab": detection.representative_lab,
                "color_probabilities": detection.color_probabilities,
                "delta_e": detection.delta_e,
                "top_color_candidates": detection.top_color_candidates,
                "sampled_pixels": int(detection.sampled_pixels),
                "valid_pixels": int(detection.valid_pixels),
            }
        )
        masks_data.append(mask_data)
        ranked_masks.append(detection.full_mask)

    timings["mask_extract_ms"] = round((perf_counter() - mask_extract_start) * 1000, 2)
    timings["total_process_ms"] = round((perf_counter() - total_start) * 1000, 2)

    result = {
        "selected_color": normalized_color,
        "palette": normalized_palette,
        "masks": masks_data,
        "summary": {
            "total_masks": len(masks_data),
            "total_matching_masks": len(masks_data),
            "total_detected_instances": total_detected_instances,
            "best_score": float(masks_data[0]["score"]) if masks_data else 0.0,
        },
        "performance": {
            "device": device,
            "timings_ms": timings,
        },
        "color_filter_settings": settings.to_dict(),
    }

    return result, ranked_masks, image


@app.route("/api/segment", methods=["POST"])
def segment_object():
    """
    Main endpoint for object segmentation.

    Accepts multipart/form-data with an image file.
    Request parameters:
        - mode: "point" (default), "path_filter", or "color_filter"
        - point mode: x, y
        - path_filter mode: paths (JSON array), optional path_thickness
        - color_filter mode: color, optional palette
        - visualize: bool (default true) - whether to create visualization images

    Returns:
        JSON response with segmentation data including polygon coordinates
    """
    try:
        # Validate request
        if "image" not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({"error": "No image file selected"}), 400

        if not allowed_file(file.filename):
            return (
                jsonify(
                    {
                        "error": f"Invalid file type. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
                    }
                ),
                400,
            )

        # Set timeout alarm for Unix systems (Linux, macOS)
        try:
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(REQUEST_TIMEOUT)
        except (AttributeError, ValueError):
            # Windows doesn't support signal.SIGALRM, skip timeout
            pass

        mode = parse_segment_mode()
        visualize = parse_bool_param(get_request_value("visualize"), default=True)
        requested_device = get_request_value("device")
        if requested_device is not None and str(requested_device).lower() == "auto":
            requested_device = None

        # Create output directory with datetime
        timestamp, output_dir = create_output_dir()

        # Save uploaded file
        filename = secure_filename(file.filename)
        image_path = output_dir / filename
        file.save(str(image_path))

        # Process image
        point_coords = None
        paths = None
        path_thickness = None
        if mode == "point":
            x, y = parse_point_prompt()
            point_coords = [x, y]
            result, ranked_masks, image = process_image(
                image_path, x, y, device=requested_device
            )
        elif mode == "path_filter":
            paths = parse_paths_prompt()
            path_thickness = parse_path_thickness()
            result, ranked_masks, image = process_path_filter_image(
                image_path,
                paths,
                path_thickness,
                device=requested_device,
            )
        else:
            selected_color = parse_color_filter_color()
            palette = parse_color_filter_palette()
            result, ranked_masks, image = process_color_filter_image(
                image_path,
                selected_color,
                palette,
                device=requested_device,
            )

        # Create visualizations (if requested)
        vis_filename = None
        top_vis_filenames = []
        debug_filename = None
        visualization_start = perf_counter()

        if visualize and ranked_masks:
            # Create visualizations for the top-ranked masks for debugging.
            for idx, mask in enumerate(ranked_masks[:MAX_DEBUG_VISUALIZATIONS], start=1):
                current_vis_filename = (
                    f"{Path(filename).stem}_segmented.jpg"
                    if idx == 1
                    else f"{Path(filename).stem}_segmented_top_{idx}.jpg"
                )
                current_vis_path = output_dir / current_vis_filename
                create_visualization(image, mask, current_vis_path)
                top_vis_filenames.append(current_vis_filename)
                result["masks"][idx - 1]["visualization_filename"] = current_vis_filename

            vis_filename = top_vis_filenames[0]

            # Create polygon debug visualization
            debug_filename = f"{Path(filename).stem}_debug_polygons.jpg"
            debug_path = output_dir / debug_filename
            create_polygon_debug_image(
                image,
                result["masks"],
                point_coords,
                debug_path,
                paths=paths,
                path_thickness=(
                    path_thickness if path_thickness is not None else DEFAULT_PATH_THICKNESS
                ),
            )

        result["performance"]["timings_ms"]["visualization_ms"] = round(
            (perf_counter() - visualization_start) * 1000, 2
        )

        # Add metadata to response
        result["metadata"] = {
            "timestamp": timestamp,
            "original_filename": filename,
            "saved_to": str(output_dir),
            "mode": mode,
        }

        # Add visualization filenames if created
        if vis_filename:
            result["metadata"]["visualization_filename"] = vis_filename
            result["metadata"]["top_visualization_filenames"] = top_vis_filenames
        if debug_filename:
            result["metadata"]["debug_polygon_filename"] = debug_filename

        # Save JSON result
        json_path = output_dir / "segmentation_result.json"
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)

        return jsonify(result), 200

    except TimeoutError as e:
        return jsonify({"error": str(e)}), 408
    except UnidentifiedImageError:
        return jsonify({"error": "Unsupported or unreadable image file"}), 400
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500
    except FileNotFoundError as e:
        return (
            jsonify(
                {
                    "error": "Model checkpoint not found.",
                    "details": str(e),
                }
            ),
            500,
        )
    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500
    finally:
        # Disable timeout alarm
        try:
            signal.alarm(0)
        except (AttributeError, ValueError):
            pass


@app.route("/api/segment/batch", methods=["POST"])
def segment_batch():
    """
    Batch segmentation endpoint. Encodes the image once, then runs predict()
    for each supplied point independently — one mask per point.

    Accepts multipart/form-data with an 'image' field.
    Query parameter:
        - points: JSON array of [x, y] pairs, e.g. [[100,200],[300,400]]

    Returns:
        JSON: { "results": [ { "point": {"x": …, "y": …}, "masks": […] }, … ] }
        Each entry with out-of-bounds coordinates gets an empty masks array and
        an "error" key explaining why.
    """
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({"error": "No image file selected"}), 400

        if not allowed_file(file.filename):
            return (
                jsonify(
                    {
                        "error": f"Invalid file type. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
                    }
                ),
                400,
            )

        points_param = request.args.get("points")
        if not points_param:
            return (
                jsonify(
                    {
                        "error": "'points' query param is required (JSON array of [x, y] pairs)"
                    }
                ),
                400,
            )

        try:
            raw_points = json.loads(points_param)
            if not isinstance(raw_points, list) or len(raw_points) == 0:
                raise ValueError("Points must be a non-empty array")
            points = [[float(p[0]), float(p[1])] for p in raw_points]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            return jsonify({"error": f"Invalid 'points' format: {exc}"}), 400

        # Save uploaded file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        output_dir = UPLOAD_FOLDER / timestamp
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = secure_filename(file.filename)
        image_path = output_dir / filename
        file.save(str(image_path))

        # Load image once
        image = load_image_for_segmentation(image_path)
        height, width = image.shape[:2]

        device = get_inference_device()
        print(f"[Batch Request] Inference device: {device}")
        pred = init_predictor(device)

        results = []
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            # Encode the image a single time — this is the expensive step
            pred.set_image(image)

            for x, y in points:
                if not (0 <= x < width and 0 <= y < height):
                    results.append(
                        {
                            "point": {"x": float(x), "y": float(y)},
                            "masks": [],
                            "error": (
                                f"Coordinates ({x}, {y}) are out of bounds "
                                f"for image size ({width}, {height})"
                            ),
                        }
                    )
                    continue

                masks, scores, _ = pred.predict(
                    point_coords=np.array([[x, y]]),
                    point_labels=np.array([1]),  # 1 = foreground point
                    multimask_output=True,
                )

                sorted_indices = np.argsort(scores)[::-1]
                masks = masks[sorted_indices]
                scores = scores[sorted_indices]

                masks_data = []
                for mask, score in zip(masks, scores):
                    mask_data = extract_mask_data(mask, score, image.shape[:2])
                    if mask_data:
                        masks_data.append(mask_data)

                results.append(
                    {
                        "point": {"x": float(x), "y": float(y)},
                        "masks": masks_data,
                    }
                )

        return jsonify({"results": results}), 200

    except UnidentifiedImageError:
        return jsonify({"error": "Unsupported or unreadable image file"}), 400
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    path_filter_num_classes = None
    if PATH_FILTER_ANNOTATIONS.exists():
        try:
            path_filter_num_classes = len(load_path_filter_categories())
        except (RuntimeError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            path_filter_num_classes = None

    return (
        jsonify(
            {
                "status": "healthy",
                "model_loaded": predictor is not None,
                "path_filter_model_loaded": path_filter_predictor is not None,
                "color_filter_model_loaded": color_filter_predictor is not None,
                "timestamp": datetime.now().isoformat(),
                "model": "SAM2 (Segment Anything Model 2)",
                "checkpoint": CHECKPOINT,
                "device": get_inference_device(),
                "path_filter_checkpoint": str(PATH_FILTER_CHECKPOINT),
                "path_filter_annotations": str(PATH_FILTER_ANNOTATIONS),
                "path_filter_num_classes": path_filter_num_classes,
                "path_filter_device": get_path_filter_inference_device(),
                "color_filter_checkpoint": str(default_color_filter_checkpoint_path()),
                "color_filter_annotations": str(COLOR_FILTER_ANNOTATIONS),
                "color_filter_device": get_path_filter_inference_device(),
            }
        ),
        200,
    )


@app.route("/", methods=["GET"])
def index():
    """Root endpoint with API documentation."""
    return (
        jsonify(
            {
                "name": "SAM2 Image Segmentation API",
                "version": "1.0.0",
                "model": "SAM2 (Segment Anything Model 2)",
                "endpoints": {
                    "POST /api/segment": {
                        "description": "Segment by point prompt, filter baseline masks by client paths, or filter baseline masks by hold color",
                        "accepts": "multipart/form-data with 'image' field",
                        "params": {
                            "mode": "optional string: 'point' (default), 'path_filter', or 'color_filter'",
                            "x": "float (required when mode=point) - X coordinate of the point",
                            "y": "float (required when mode=point) - Y coordinate of the point",
                            "paths": "JSON array of polyline paths (required when mode=path_filter)",
                            "path_thickness": f"optional integer when mode=path_filter (default {DEFAULT_PATH_THICKNESS})",
                            "color": "string (required when mode=color_filter) - requested hold color",
                            "palette": "optional JSON array of {name, rgb} entries when mode=color_filter",
                            "visualize": "bool (true/false, default true) - create visualization images",
                            "device": "optional inference device override",
                        },
                        "returns": "JSON with segmentation masks and polygon data",
                    },
                    "GET /api/health": {
                        "description": "Health check endpoint",
                        "returns": "Service status",
                    },
                },
                "allowed_image_types": list(ALLOWED_EXTENSIONS),
            }
        ),
        200,
    )


flask_app = app
app = WsgiToAsgi(flask_app)


def main():
    # Ensure output directory exists
    UPLOAD_FOLDER.mkdir(exist_ok=True)

    print(f"Model config path: {MODEL_CONFIG}")
    print(f"Inference device: {get_inference_device()}")
    print(f"Path-filter checkpoint: {PATH_FILTER_CHECKPOINT}")
    print(f"Path-filter annotations: {PATH_FILTER_ANNOTATIONS}")
    print(f"Path-filter device: {get_path_filter_inference_device()}")
    print(f"Color-filter checkpoint: {default_color_filter_checkpoint_path()}")
    print(f"Color-filter annotations: {COLOR_FILTER_ANNOTATIONS}")
    print(f"Color-filter device: {get_path_filter_inference_device()}")

    # Check if model checkpoint exists
    if not Path(CHECKPOINT).exists():
        print("WARNING: Model checkpoint not found!")
        print(f"Please ensure this file exists: {CHECKPOINT}")
        print("\nDownload SAM2 checkpoints using:")
        print("  cd repo/checkpoints && ./download_ckpts.sh")

    if not Path(MODEL_CONFIG).exists():
        print("WARNING: Model config not found!")

    if not PATH_FILTER_CHECKPOINT.exists():
        print("WARNING: Path-filter checkpoint not found!")
        print(f"Please ensure this file exists: {PATH_FILTER_CHECKPOINT}")
    if not PATH_FILTER_ANNOTATIONS.exists():
        print("WARNING: Path-filter annotations not found!")
        print(f"Please ensure this file exists: {PATH_FILTER_ANNOTATIONS}")

    # Run Flask app
    print("\nStarting SAM2 Image Segmentation API...")
    print("Model: SAM2 (Segment Anything Model 2)")
    print("Ready to accept requests from iOS clients\n")
    flask_app.run(host="0.0.0.0", port=5005, debug=True)


if __name__ == "__main__":
    main()
