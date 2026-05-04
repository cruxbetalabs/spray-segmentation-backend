from dataclasses import dataclass

import cv2
import numpy as np


DEFAULT_COLOR_PALETTE = (
    {"name": "pink", "rgb": (231, 111, 171)},
    {"name": "white", "rgb": (245, 245, 240)},
    {"name": "red", "rgb": (192, 29, 29)},
    {"name": "cyan", "rgb": (58, 193, 214)},
    {"name": "blue", "rgb": (46, 92, 196)},
    {"name": "green", "rgb": (63, 109, 71)},
    {"name": "black", "rgb": (42, 42, 46)},
    {"name": "yellow", "rgb": (226, 191, 59)},
    {"name": "purple", "rgb": (136, 77, 182)},
)


@dataclass(frozen=True)
class ColorFilterSettings:
    brightness_scale: float = 1.15
    saturation_scale: float = 1.10
    shadow_normalization_strength: float = 0.35
    shadow_normalization_sigma: float = 45.0
    shadow_trim_percentile: float = 20.0
    clahe_clip_limit: float = 0.5
    mask_erode_px: int = 4
    min_valid_pixels: int = 64
    temperature: float = 12.0
    score_thresh: float = 0.5
    detections_per_image: int = 300
    min_size_test: int = 640
    max_size_test: int = 1024

    def to_dict(self) -> dict[str, float | int]:
        return {
            "brightness_scale": float(self.brightness_scale),
            "saturation_scale": float(self.saturation_scale),
            "shadow_normalization_strength": float(
                self.shadow_normalization_strength
            ),
            "shadow_normalization_sigma": float(self.shadow_normalization_sigma),
            "shadow_trim_percentile": float(self.shadow_trim_percentile),
            "clahe_clip_limit": float(self.clahe_clip_limit),
            "mask_erode_px": int(self.mask_erode_px),
            "min_valid_pixels": int(self.min_valid_pixels),
            "temperature": float(self.temperature),
            "score_thresh": float(self.score_thresh),
            "detections_per_image": int(self.detections_per_image),
            "min_size_test": int(self.min_size_test),
            "max_size_test": int(self.max_size_test),
        }


DEFAULT_COLOR_FILTER_SETTINGS = ColorFilterSettings()


@dataclass
class ColorDetectedMask:
    instance_index: int
    segmentation_label: str
    segmentation_score: float
    full_mask: np.ndarray
    bbox_xyxy: tuple[int, int, int, int]
    representative_rgb: list[float]
    representative_lab: list[float]
    predicted_color: str
    predicted_color_rgb: tuple[int, int, int]
    predicted_color_confidence: float
    color_probabilities: dict[str, float]
    delta_e: dict[str, float]
    top_color_candidates: list[dict[str, float | str]]
    sampled_pixels: int
    valid_pixels: int


def default_palette_payload() -> list[dict[str, object]]:
    return normalize_palette_entries(DEFAULT_COLOR_PALETTE)


def normalize_palette_entries(palette: list[dict[str, object]] | tuple[dict[str, object], ...]) -> list[dict[str, object]]:
    normalized_palette = []
    seen_names = set()

    if not isinstance(palette, (list, tuple)) or len(palette) == 0:
        raise ValueError("'palette' must be a non-empty JSON array")

    for index, entry in enumerate(palette):
        if not isinstance(entry, dict):
            raise ValueError(f"Palette entry {index} must be an object")

        raw_name = entry.get("name")
        if raw_name is None:
            raise ValueError(f"Palette entry {index} is missing 'name'")

        name = str(raw_name).strip().lower()
        if not name:
            raise ValueError(f"Palette entry {index} has an empty 'name'")
        if name in seen_names:
            raise ValueError(f"Palette entry {index} duplicates color '{name}'")

        rgb = entry.get("rgb")
        if not isinstance(rgb, (list, tuple)) or len(rgb) != 3:
            raise ValueError(
                f"Palette entry {index} must include 'rgb' as [r, g, b]"
            )

        normalized_rgb = []
        for channel_index, channel in enumerate(rgb):
            if not isinstance(channel, (int, float)):
                raise ValueError(
                    f"Palette entry {index} rgb[{channel_index}] must be numeric"
                )
            channel_value = int(channel)
            if channel_value != channel or not 0 <= channel_value <= 255:
                raise ValueError(
                    f"Palette entry {index} rgb[{channel_index}] must be an integer between 0 and 255"
                )
            normalized_rgb.append(channel_value)

        seen_names.add(name)
        normalized_palette.append({"name": name, "rgb": normalized_rgb})

    return normalized_palette


def resolve_selected_color(
    selected_color: str,
    palette: list[dict[str, object]],
) -> str:
    normalized_color = str(selected_color).strip().lower()
    if not normalized_color:
        raise ValueError("'color' is required when mode=color_filter")

    palette_names = {str(entry["name"]) for entry in palette}
    if normalized_color not in palette_names:
        raise ValueError(
            f"Unsupported color '{normalized_color}'. Expected one of: {', '.join(sorted(palette_names))}"
        )

    return normalized_color


def validate_color_filter_settings(settings: ColorFilterSettings) -> None:
    if settings.brightness_scale <= 0:
        raise ValueError("brightness_scale must be greater than 0")
    if settings.saturation_scale <= 0:
        raise ValueError("saturation_scale must be greater than 0")
    if not 0.0 <= settings.shadow_normalization_strength <= 1.0:
        raise ValueError("shadow_normalization_strength must be between 0.0 and 1.0")
    if settings.shadow_normalization_sigma <= 0:
        raise ValueError("shadow_normalization_sigma must be greater than 0")
    if not 0.0 <= settings.shadow_trim_percentile < 100.0:
        raise ValueError("shadow_trim_percentile must be between 0.0 and 100.0")
    if settings.mask_erode_px < 0:
        raise ValueError("mask_erode_px must be at least 0")
    if settings.min_valid_pixels < 1:
        raise ValueError("min_valid_pixels must be at least 1")
    if settings.temperature <= 0:
        raise ValueError("temperature must be greater than 0")
    if settings.score_thresh < 0:
        raise ValueError("score_thresh must be at least 0")
    if settings.detections_per_image < 1:
        raise ValueError("detections_per_image must be at least 1")
    if settings.min_size_test < 1 or settings.max_size_test < settings.min_size_test:
        raise ValueError(
            "min_size_test and max_size_test must define a valid positive range"
        )
    if settings.clahe_clip_limit <= 0:
        raise ValueError("clahe_clip_limit must be greater than 0")


def rgb_uint8_to_lab(rgb_image: np.ndarray) -> np.ndarray:
    rgb_float = rgb_image.astype(np.float32) / 255.0
    return cv2.cvtColor(rgb_float, cv2.COLOR_RGB2LAB)


def build_palette_lab(palette: list[dict[str, object]]) -> np.ndarray:
    palette_rgb = np.array([entry["rgb"] for entry in palette], dtype=np.uint8).reshape(
        -1, 1, 3
    )
    return rgb_uint8_to_lab(palette_rgb).reshape(-1, 3)


def apply_global_brightness_bgr(
    image_bgr: np.ndarray,
    brightness_scale: float,
) -> np.ndarray:
    if np.isclose(brightness_scale, 1.0):
        return image_bgr

    hsv_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_image[:, :, 2] = np.clip(hsv_image[:, :, 2] * brightness_scale, 0, 255)
    return cv2.cvtColor(hsv_image.astype(np.uint8), cv2.COLOR_HSV2BGR)


def apply_gray_world_bgr(image_bgr: np.ndarray) -> np.ndarray:
    image_float = image_bgr.astype(np.float32)
    channel_means = image_float.reshape(-1, 3).mean(axis=0)
    mean_of_means = float(np.mean(channel_means))
    safe_means = np.maximum(channel_means, 1e-6)
    scales = mean_of_means / safe_means
    balanced = image_float * scales.reshape(1, 1, 3)
    return np.clip(balanced, 0, 255).astype(np.uint8)


def apply_shadow_normalization_bgr(
    image_bgr: np.ndarray,
    strength: float,
    blur_sigma: float,
) -> np.ndarray:
    if np.isclose(strength, 0.0):
        return image_bgr

    lab_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_channel = lab_image[:, :, 0]
    illumination = cv2.GaussianBlur(
        l_channel, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma
    )
    illumination = np.maximum(illumination, 1.0)
    corrected_l = np.clip(
        l_channel / illumination * float(np.mean(illumination)), 0, 255
    )
    lab_image[:, :, 0] = np.clip(
        (1.0 - strength) * l_channel + strength * corrected_l, 0, 255
    )
    return cv2.cvtColor(lab_image.astype(np.uint8), cv2.COLOR_LAB2BGR)


def apply_clahe_to_l_channel(
    image_bgr: np.ndarray,
    clip_limit: float,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    lab_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_channel = clahe.apply(l_channel)
    merged_lab = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def apply_global_saturation_bgr(
    image_bgr: np.ndarray,
    saturation_scale: float,
) -> np.ndarray:
    if np.isclose(saturation_scale, 1.0):
        return image_bgr

    hsv_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv_image[:, :, 1] = np.clip(hsv_image[:, :, 1] * saturation_scale, 0, 255)
    return cv2.cvtColor(hsv_image.astype(np.uint8), cv2.COLOR_HSV2BGR)


def preprocess_color_image(
    image_bgr: np.ndarray,
    settings: ColorFilterSettings,
) -> np.ndarray:
    brightness_bgr = apply_global_brightness_bgr(
        image_bgr,
        brightness_scale=settings.brightness_scale,
    )
    gray_world_bgr = apply_gray_world_bgr(brightness_bgr)
    shadow_bgr = apply_shadow_normalization_bgr(
        gray_world_bgr,
        strength=settings.shadow_normalization_strength,
        blur_sigma=settings.shadow_normalization_sigma,
    )
    saturation_bgr = apply_global_saturation_bgr(
        shadow_bgr,
        saturation_scale=settings.saturation_scale,
    )
    return apply_clahe_to_l_channel(
        saturation_bgr,
        clip_limit=settings.clahe_clip_limit,
    )


def clip_box_to_image(
    box_xyxy: np.ndarray,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box_xyxy.tolist()
    clipped_x1 = max(0, min(image_width - 1, int(np.floor(x1))))
    clipped_y1 = max(0, min(image_height - 1, int(np.floor(y1))))
    clipped_x2 = max(clipped_x1 + 1, min(image_width, int(np.ceil(x2))))
    clipped_y2 = max(clipped_y1 + 1, min(image_height, int(np.ceil(y2))))
    return clipped_x1, clipped_y1, clipped_x2, clipped_y2


def contract_mask(mask: np.ndarray, erode_px: int) -> np.ndarray:
    if erode_px <= 0:
        return mask.astype(bool)

    kernel_size = erode_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    if np.any(eroded):
        return eroded
    return mask.astype(bool)


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values)


def delta_e_ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)

    l1 = lab1[..., 0]
    a1 = lab1[..., 1]
    b1 = lab1[..., 2]
    l2 = lab2[..., 0]
    a2 = lab2[..., 1]
    b2 = lab2[..., 2]

    c1 = np.sqrt(a1**2 + b1**2)
    c2 = np.sqrt(a2**2 + b2**2)
    c_bar = (c1 + c2) / 2.0
    c_bar_pow7 = c_bar**7
    g = 0.5 * (1.0 - np.sqrt(c_bar_pow7 / (c_bar_pow7 + 25.0**7)))

    a1_prime = (1.0 + g) * a1
    a2_prime = (1.0 + g) * a2
    c1_prime = np.sqrt(a1_prime**2 + b1**2)
    c2_prime = np.sqrt(a2_prime**2 + b2**2)

    h1_prime = np.degrees(np.arctan2(b1, a1_prime)) % 360.0
    h2_prime = np.degrees(np.arctan2(b2, a2_prime)) % 360.0

    delta_l_prime = l2 - l1
    delta_c_prime = c2_prime - c1_prime

    h_diff = h2_prime - h1_prime
    zero_chroma = (c1_prime * c2_prime) == 0
    h_diff = np.where(h_diff > 180.0, h_diff - 360.0, h_diff)
    h_diff = np.where(h_diff < -180.0, h_diff + 360.0, h_diff)
    h_diff = np.where(zero_chroma, 0.0, h_diff)

    delta_h_prime = (
        2.0 * np.sqrt(c1_prime * c2_prime) * np.sin(np.radians(h_diff / 2.0))
    )

    l_bar_prime = (l1 + l2) / 2.0
    c_bar_prime = (c1_prime + c2_prime) / 2.0

    h_sum = h1_prime + h2_prime
    abs_h_diff = np.abs(h1_prime - h2_prime)
    h_bar_prime = np.where(
        zero_chroma,
        h_sum,
        np.where(
            abs_h_diff > 180.0,
            np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0),
            h_sum / 2.0,
        ),
    )

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_prime - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_prime))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_prime + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_prime - 63.0))
    )

    delta_theta = 30.0 * np.exp(-(((h_bar_prime - 275.0) / 25.0) ** 2))
    c_bar_prime_pow7 = c_bar_prime**7
    r_c = 2.0 * np.sqrt(c_bar_prime_pow7 / (c_bar_prime_pow7 + 25.0**7))
    s_l = 1.0 + (0.015 * ((l_bar_prime - 50.0) ** 2)) / np.sqrt(
        20.0 + ((l_bar_prime - 50.0) ** 2)
    )
    s_c = 1.0 + 0.045 * c_bar_prime
    s_h = 1.0 + 0.015 * c_bar_prime * t
    r_t = -r_c * np.sin(np.radians(2.0 * delta_theta))

    return np.sqrt(
        (delta_l_prime / s_l) ** 2
        + (delta_c_prime / s_c) ** 2
        + (delta_h_prime / s_h) ** 2
        + r_t * (delta_c_prime / s_c) * (delta_h_prime / s_h)
    )


def classify_mask_color(
    image_rgb: np.ndarray,
    image_lab: np.ndarray,
    image_hsv: np.ndarray,
    mask: np.ndarray,
    palette: list[dict[str, object]],
    palette_lab: np.ndarray,
    settings: ColorFilterSettings,
) -> dict[str, object]:
    sample_mask = contract_mask(mask, settings.mask_erode_px)
    rgb_pixels = image_rgb[sample_mask]
    lab_pixels = image_lab[sample_mask]
    hsv_pixels = image_hsv[sample_mask]

    if rgb_pixels.size == 0:
        sample_mask = mask.astype(bool)
        rgb_pixels = image_rgb[sample_mask]
        lab_pixels = image_lab[sample_mask]
        hsv_pixels = image_hsv[sample_mask]

    max_channel = np.max(rgb_pixels, axis=1)
    valid_pixels = np.ones(rgb_pixels.shape[0], dtype=bool)
    valid_pixels &= hsv_pixels[:, 2] >= 20
    valid_pixels &= ~((hsv_pixels[:, 2] >= 245) & (hsv_pixels[:, 1] <= 45))
    valid_pixels &= max_channel < 250

    if settings.shadow_trim_percentile > 0:
        candidate_count = int(np.count_nonzero(valid_pixels))
        if candidate_count >= settings.min_valid_pixels:
            luminance_threshold = float(
                np.percentile(
                    lab_pixels[valid_pixels, 0], settings.shadow_trim_percentile
                )
            )
            trimmed_valid_pixels = valid_pixels & (
                lab_pixels[:, 0] >= luminance_threshold
            )
            if np.count_nonzero(trimmed_valid_pixels) >= settings.min_valid_pixels:
                valid_pixels = trimmed_valid_pixels

    if np.count_nonzero(valid_pixels) < settings.min_valid_pixels:
        valid_pixels = hsv_pixels[:, 2] >= 10
    if np.count_nonzero(valid_pixels) < settings.min_valid_pixels:
        valid_pixels = np.ones(rgb_pixels.shape[0], dtype=bool)

    representative_rgb = np.median(rgb_pixels[valid_pixels], axis=0)
    representative_lab = np.median(lab_pixels[valid_pixels], axis=0)
    delta_e = delta_e_ciede2000(representative_lab, palette_lab)
    probabilities = softmax(-delta_e / settings.temperature)
    best_index = int(np.argmax(probabilities))
    probability_map = {
        str(entry["name"]): float(probabilities[index])
        for index, entry in enumerate(palette)
    }
    delta_map = {
        str(entry["name"]): float(delta_e[index])
        for index, entry in enumerate(palette)
    }
    sorted_indices = np.argsort(probabilities)[::-1]
    top_color_candidates = [
        {
            "name": str(palette[int(index)]["name"]),
            "confidence": float(probabilities[int(index)]),
            "delta_e": float(delta_e[int(index)]),
        }
        for index in sorted_indices[:2]
    ]

    return {
        "representative_rgb": [float(value) for value in representative_rgb],
        "representative_lab": [float(value) for value in representative_lab],
        "predicted_color": str(palette[best_index]["name"]),
        "predicted_color_rgb": list(palette[best_index]["rgb"]),
        "predicted_color_confidence": float(probabilities[best_index]),
        "color_probabilities": probability_map,
        "delta_e": delta_map,
        "top_color_candidates": top_color_candidates,
        "sampled_pixels": int(rgb_pixels.shape[0]),
        "valid_pixels": int(np.count_nonzero(valid_pixels)),
    }


def classify_detectron_masks(
    image_bgr: np.ndarray,
    color_image_bgr: np.ndarray,
    pred_masks: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    class_names: list[str],
    palette: list[dict[str, object]],
    settings: ColorFilterSettings,
) -> list[ColorDetectedMask]:
    image_rgb = cv2.cvtColor(color_image_bgr, cv2.COLOR_BGR2RGB)
    image_lab = rgb_uint8_to_lab(image_rgb)
    image_hsv = cv2.cvtColor(color_image_bgr, cv2.COLOR_BGR2HSV)
    palette_lab = build_palette_lab(palette)

    detections = []
    image_height, image_width = image_bgr.shape[:2]
    for index, full_mask in enumerate(pred_masks):
        x1, y1, x2, y2 = clip_box_to_image(pred_boxes[index], image_width, image_height)
        mask_crop = full_mask[y1:y2, x1:x2]
        if not np.any(mask_crop):
            mask_y, mask_x = np.nonzero(full_mask)
            if mask_x.size == 0 or mask_y.size == 0:
                continue
            x1 = int(mask_x.min())
            y1 = int(mask_y.min())
            x2 = int(mask_x.max()) + 1
            y2 = int(mask_y.max()) + 1
            mask_crop = full_mask[y1:y2, x1:x2]

        color_info = classify_mask_color(
            image_rgb=image_rgb[y1:y2, x1:x2],
            image_lab=image_lab[y1:y2, x1:x2],
            image_hsv=image_hsv[y1:y2, x1:x2],
            mask=mask_crop,
            palette=palette,
            palette_lab=palette_lab,
            settings=settings,
        )

        detections.append(
            ColorDetectedMask(
                instance_index=index,
                segmentation_label=class_names[int(pred_classes[index])],
                segmentation_score=float(pred_scores[index]),
                full_mask=full_mask,
                bbox_xyxy=(x1, y1, x2, y2),
                representative_rgb=list(color_info["representative_rgb"]),
                representative_lab=list(color_info["representative_lab"]),
                predicted_color=str(color_info["predicted_color"]),
                predicted_color_rgb=tuple(color_info["predicted_color_rgb"]),
                predicted_color_confidence=float(
                    color_info["predicted_color_confidence"]
                ),
                color_probabilities=dict(color_info["color_probabilities"]),
                delta_e=dict(color_info["delta_e"]),
                top_color_candidates=list(color_info["top_color_candidates"]),
                sampled_pixels=int(color_info["sampled_pixels"]),
                valid_pixels=int(color_info["valid_pixels"]),
            )
        )

    return detections
