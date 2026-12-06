"""Optional photo adjustments for a separate display rendition.

These conservative Pillow operations are disabled by default. They are not
part of the classifier's training or inference transform and are not clinically
validated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict

from PIL import Image, ImageEnhance, ImageFilter, ImageStat

from fastapi import HTTPException


@dataclass(frozen=True)
class EnhancementOptions:
    noise_reduction: float = 0.0
    contrast: float = 0.0
    color_normalization: float = 0.0
    sharpening: float = 0.0

    def validate(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")


def parse_processing_options(serialized: str | None) -> dict:
    try:
        options = json.loads(serialized or "{}")
    except (TypeError, json.JSONDecodeError):
        raise HTTPException(status_code=422, detail="Processing options must be valid JSON.") from None
    if not isinstance(options, dict):
        raise HTTPException(status_code=422, detail="Processing options must be a JSON object.")
    return options


def apply_optional_enhancements(
    image: Image.Image,
    options: EnhancementOptions | dict | None = None,
) -> tuple[Image.Image, dict]:
    """Return an RGB copy after explicitly enabled, bounded operations."""
    if options is None:
        cfg = EnhancementOptions()
    elif isinstance(options, dict):
        allowed = set(EnhancementOptions.__dataclass_fields__)
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"Unknown image processing option(s): {', '.join(sorted(unknown))}")
        cfg = EnhancementOptions(**options)
    elif isinstance(options, EnhancementOptions):
        cfg = options
    else:
        raise ValueError("Processing options must be an object")
    cfg.validate()

    result = image.convert("RGB").copy()
    applied: list[str] = []

    if cfg.noise_reduction > 0:
        # A 3x3 median suppresses isolated pixel noise; blending limits loss
        # of fine texture. Strength is user-controlled and defaults to off.
        denoised = result.filter(ImageFilter.MedianFilter(size=3))
        result = Image.blend(result, denoised, cfg.noise_reduction * 0.35)
        applied.append("3x3_median_blend_max_0.35")

    if cfg.color_normalization > 0:
        # Bounded gray-world white balance. Gains are capped at +/-5% to avoid
        # strong shifts in skin/lesion hues; this is experimental.
        stats = ImageStat.Stat(result)
        means = [max(value, 1.0) for value in stats.mean[:3]]
        target = sum(means) / 3.0
        channels = result.split()
        normalized = []
        for channel, mean in zip(channels, means):
            gain = min(1.05, max(0.95, target / mean))
            corrected = ImageEnhance.Brightness(channel).enhance(gain)
            normalized.append(Image.blend(channel, corrected, cfg.color_normalization))
        result = Image.merge("RGB", tuple(normalized))
        applied.append("bounded_gray_world_gain_0.95_to_1.05")

    if cfg.contrast > 0:
        # Monotone per-channel S-curve increases midtone separation while
        # preserving exact endpoints; its derivative remains positive at the
        # maximum amount, so it does not clip highlights/shadows by design.
        amount = 0.20 * cfg.contrast
        lut = []
        for value in range(256):
            normalized = value / 255.0
            curved = normalized + amount * normalized * (1 - normalized) * (2 * normalized - 1)
            lut.append(round(curved * 255))
        result = result.point(lut * 3)
        applied.append("monotone_per_channel_s_curve_max_amount_0.20")

    if cfg.sharpening > 0:
        sharpened = result.filter(
            ImageFilter.UnsharpMask(radius=1, percent=60, threshold=4)
        )
        result = Image.blend(result, sharpened, cfg.sharpening)
        applied.append("unsharp_mask_radius_1_percent_60_threshold_4")

    metadata = {
        "enabled": bool(applied),
        "options": asdict(cfg),
        "methods": applied,
        "status": "experimental_not_clinically_validated" if applied else "standard_pipeline_only",
        "warning": (
            "Optional adjustments can change image appearance. An unenhanced decoded copy of the "
            "Workbench-edited upload is retained; the originally selected source file is not "
            "retained byte-for-byte. "
            "adjustments are not used for model inference and are not clinically validated."
            if applied
            else None
        ),
    }
    return result, metadata
