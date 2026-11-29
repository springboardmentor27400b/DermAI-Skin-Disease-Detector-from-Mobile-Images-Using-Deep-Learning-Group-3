"""
DermAI Skin Image Preprocessing Engine (Module 4)
=================================================
Provides a unified, standardized preprocessing engine for mobile dermatology images.

Features:
- Robust input handling (PIL Image, file path, bytes, BytesIO, NumPy array)
- EXIF orientation normalization (ImageOps.exif_transpose)
- Color space standardization to 3-channel RGB
- Aspect-ratio preserving letterbox resizing with neutral padding
- Legacy direct-resizing mode for backwards compatibility with trained models
- Morphological hair & artifact reduction (DullRazor-style bottom-hat + Telea inpainting)
- Localized CLAHE contrast enhancement on CIELAB L* luminance channel
- Color constancy & lighting normalization:
    * Gray World (p=1 Minkowski norm)
    * Shades of Gray (configurable p-norm, default p=6)
    * Max-RGB (White Patch / L_infinity norm)
    * Luminance gamma & percentile lighting normalization
- PyTorch tensor conversion and ImageNet normalization:
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

Medical Safety Disclaimer:
    This preprocessing engine standardizes photographic geometry and pixel statistics
    for machine learning feature extraction. Optical filtering operations (such as hair
    removal, contrast enhancement, color constancy, and lighting normalization) are
    experimental image-processing heuristics and do not constitute clinical diagnostic
    procedures or histological tissue evaluation.
"""

from pathlib import Path
import io
from typing import Any, Dict, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import torch
    import torchvision.transforms.functional as TF
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


# Canonical ImageNet normalization constants
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Target resolution for DermAI CNN models
DEFAULT_TARGET_SIZE: Tuple[int, int] = (224, 224)


class SkinImagePreprocessor:
    """
    Standardized Preprocessing Engine for DermAI skin lesion photographs.

    Parameters:
    -----------
    target_size: Tuple[int, int]
        Output dimensions (width, height), default (224, 224).
    mode: str
        Preprocessing mode:
          - "letterbox": Aspect-ratio preserving scaling with neutral padding (Default Module 4).
          - "direct_resize" (or "legacy"): Direct bilinear scaling without padding (matches training).
    pad_color: Tuple[int, int, int]
        RGB padding color for letterboxing (default: (0, 0, 0) neutral black).
    resample: Image.Resampling
        Interpolation algorithm for resizing (default: Image.Resampling.BILINEAR).
    enable_hair_removal: bool
        Whether to apply DullRazor-style morphological hair and artifact reduction (default: False).
    hair_kernel_size: int
        Structuring element length for directional bottom-hat filtering (default: 9).
    hair_threshold: int
        Intensity threshold for hair-mask binarization (default: 25).
    hair_min_area: int
        Minimum connected-component pixel area to qualify as hair streak (default: 10).
    hair_max_coverage: float
        Maximum fraction of total image area allowed for hair removal before aborting (default: 0.15).
    inpaint_radius: int
        Neighborhood radius in pixels for conservative Telea inpainting (default: 2).
    enable_clahe: bool
        Whether to apply CLAHE contrast enhancement on the CIELAB L* channel (default: False).
    clahe_clip_limit: float
        Contrast clipping limit for CLAHE (default: 2.0).
    clahe_tile_grid_size: Tuple[int, int]
        Grid dimensions for local histogram equalization (default: (8, 8)).
    enable_color_constancy: bool
        Whether to apply color constancy cast correction (default: False).
    color_constancy_method: str
        Algorithm for illuminant estimation: 'gray_world', 'shades_of_gray', 'max_rgb' (default: 'gray_world').
    color_constancy_power: float
        Minkowski p-norm power for Shades of Gray (default: 6.0).
    enable_lighting_normalization: bool
        Whether to apply CIELAB L* luminance lighting normalization (default: False).
    lighting_method: str
        Algorithm for lighting normalization: 'gamma' or 'percentile' (default: 'gamma').
    lighting_target_luminance: float
        Target mean luminance on scale [0, 255] for gamma normalization (default: 128.0).
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
        mode: str = "letterbox",
        pad_color: Tuple[int, int, int] = (0, 0, 0),
        resample: Image.Resampling = Image.Resampling.BILINEAR,
        # Phase 2 Optical Filtering
        enable_hair_removal: bool = False,
        hair_kernel_size: int = 9,
        hair_threshold: int = 25,
        hair_min_area: int = 10,
        hair_max_coverage: float = 0.15,
        inpaint_radius: int = 2,
        enable_clahe: bool = False,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        # Phase 3 Color Constancy & Lighting Normalization
        enable_color_constancy: bool = False,
        color_constancy_method: str = "gray_world",
        color_constancy_power: float = 6.0,
        enable_lighting_normalization: bool = False,
        lighting_method: str = "gamma",
        lighting_target_luminance: float = 128.0,
    ):
        if not (isinstance(target_size, tuple) and len(target_size) == 2):
            raise ValueError(f"target_size must be a tuple of 2 ints, got {target_size}")
        if target_size[0] <= 0 or target_size[1] <= 0:
            raise ValueError(f"target_size dimensions must be positive, got {target_size}")

        clean_mode = str(mode).strip().lower()
        if clean_mode in ("letterbox", "letterboxed", "pad"):
            self.mode = "letterbox"
        elif clean_mode in ("direct_resize", "direct", "legacy", "stretch"):
            self.mode = "direct_resize"
        else:
            raise ValueError(
                f"Unsupported preprocessing mode '{mode}'. "
                "Supported modes are: 'letterbox', 'direct_resize'."
            )

        self.target_size = target_size
        self.pad_color = pad_color
        self.resample = resample

        # Phase 2 Optical Filtering Configuration
        self.enable_hair_removal = bool(enable_hair_removal)
        self.hair_kernel_size = int(hair_kernel_size)
        self.hair_threshold = int(hair_threshold)
        self.hair_min_area = int(hair_min_area)
        self.hair_max_coverage = float(hair_max_coverage)
        self.inpaint_radius = int(inpaint_radius)

        self.enable_clahe = bool(enable_clahe)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid_size = clahe_tile_grid_size

        # Phase 3 Color Constancy & Lighting Configuration
        self.enable_color_constancy = bool(enable_color_constancy)
        clean_cc_method = str(color_constancy_method).strip().lower()
        if clean_cc_method not in ("gray_world", "grayworld", "gw", "shades_of_gray", "shadesofgray", "sog", "max_rgb", "maxrgb", "white_patch"):
            raise ValueError(
                f"Unsupported color constancy method '{color_constancy_method}'. "
                "Supported methods: 'gray_world', 'shades_of_gray', 'max_rgb'."
            )
        self.color_constancy_method = clean_cc_method
        if float(color_constancy_power) <= 0:
            raise ValueError(f"color_constancy_power must be positive, got {color_constancy_power}")
        self.color_constancy_power = float(color_constancy_power)

        self.enable_lighting_normalization = bool(enable_lighting_normalization)
        clean_light_method = str(lighting_method).strip().lower()
        if clean_light_method not in ("gamma", "percentile"):
            raise ValueError(
                f"Unsupported lighting method '{lighting_method}'. "
                "Supported methods: 'gamma', 'percentile'."
            )
        self.lighting_method = clean_light_method
        if not (0.0 < float(lighting_target_luminance) < 255.0):
            raise ValueError(
                f"lighting_target_luminance must be between 0 and 255, got {lighting_target_luminance}"
            )
        self.lighting_target_luminance = float(lighting_target_luminance)

    @classmethod
    def load_image(
        cls,
        image_input: Union[str, Path, bytes, bytearray, io.IOBase, Image.Image, np.ndarray],
    ) -> Image.Image:
        """
        Safely ingests and standardizes any supported image input into an RGB PIL Image
        with EXIF orientation corrected.
        """
        if image_input is None:
            raise ValueError("Image input cannot be None.")

        # 1. Path input
        if isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if not path.is_file():
                raise FileNotFoundError(f"Image file not found: {path}")
            try:
                with Image.open(path) as img:
                    img.load()
                    return cls._normalize_pil_image(img)
            except Exception as e:
                raise ValueError(f"Failed to read image file '{path}': {e}") from e

        # 2. PIL Image input
        if isinstance(image_input, Image.Image):
            return cls._normalize_pil_image(image_input)

        # 3. Raw bytes or bytearray input
        if isinstance(image_input, (bytes, bytearray)):
            if len(image_input) == 0:
                raise ValueError("Image byte stream is empty (0 bytes).")
            try:
                with Image.open(io.BytesIO(image_input)) as img:
                    img.load()
                    return cls._normalize_pil_image(img)
            except Exception as e:
                raise ValueError(f"Failed to decode image from byte buffer: {e}") from e

        # 4. File-like stream / BytesIO input
        if isinstance(image_input, io.IOBase):
            try:
                with Image.open(image_input) as img:
                    img.load()
                    return cls._normalize_pil_image(img)
            except Exception as e:
                raise ValueError(f"Failed to decode image from file-like stream: {e}") from e

        # 5. NumPy array input
        if isinstance(image_input, np.ndarray):
            if image_input.size == 0 or image_input.ndim not in (2, 3):
                raise ValueError(f"Invalid NumPy image array shape: {image_input.shape}")
            try:
                if image_input.ndim == 2:
                    # Grayscale array -> Convert to RGB
                    img = Image.fromarray(image_input.astype(np.uint8)).convert("RGB")
                elif image_input.shape[2] == 3:
                    # Standard 3-channel RGB array
                    img = Image.fromarray(image_input.astype(np.uint8)).convert("RGB")
                elif image_input.shape[2] == 4:
                    # RGBA array -> Convert to RGB
                    img = Image.fromarray(image_input.astype(np.uint8)).convert("RGB")
                else:
                    raise ValueError(f"Unsupported channel depth: {image_input.shape}")
                return cls._normalize_pil_image(img)
            except Exception as e:
                raise ValueError(f"Failed to convert NumPy array to image: {e}") from e

        raise TypeError(f"Unsupported image input type: {type(image_input).__name__}")

    @staticmethod
    def _normalize_pil_image(img: Image.Image) -> Image.Image:
        """
        Applies EXIF transposition and converts to 3-channel RGB.
        """
        transposed = ImageOps.exif_transpose(img)
        if transposed is not None:
            img = transposed

        if img.mode != "RGB":
            img = img.convert("RGB")

        if img.width <= 0 or img.height <= 0:
            raise ValueError(f"Invalid image dimensions: {img.width}x{img.height}")

        return img

    # -------------------------------------------------------------------------
    # Phase 2: Hair & Artifact Reduction (DullRazor-style)
    # -------------------------------------------------------------------------

    @classmethod
    def generate_hair_mask(
        cls,
        image_input: Union[Image.Image, np.ndarray],
        kernel_size: int = 9,
        threshold: int = 25,
        min_area: int = 10,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Detects thin dark hair-like streaks using multi-directional morphological bottom-hat
        filtering on the grayscale luminance channel.

        Returns:
            (binary_mask_uint8, metadata_dict)
        """
        if isinstance(image_input, Image.Image):
            rgb_arr = np.array(image_input.convert("RGB"), dtype=np.uint8)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim != 3 or image_input.shape[2] != 3:
                raise ValueError("Expected 3-channel RGB NumPy array.")
            rgb_arr = image_input.copy()
        else:
            raise TypeError(f"Unsupported input type for hair mask generation: {type(image_input)}")

        gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
        k_size = max(3, int(kernel_size) | 1)  # Ensure positive odd integer

        # Multi-directional linear structuring elements (0, 90, 45, 135 degrees)
        k0 = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, 1))
        k90 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_size))
        k45 = np.eye(k_size, dtype=np.uint8)
        k135 = np.fliplr(k45)

        blackhats = [
            cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
            for k in [k0, k90, k45, k135]
        ]
        max_blackhat = np.maximum.reduce(blackhats)

        # Threshold bottom-hat response
        _, raw_mask = cv2.threshold(max_blackhat, int(threshold), 255, cv2.THRESH_BINARY)

        # Filter out isolated single-pixel noise using connected components
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask)
        clean_mask = np.zeros_like(raw_mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_area:
                clean_mask[labels == i] = 255

        hair_pixels = int(np.count_nonzero(clean_mask))
        coverage = float(hair_pixels) / float(gray.size)

        meta = {
            "hair_detected": hair_pixels > 0,
            "hair_pixels": hair_pixels,
            "coverage": round(coverage, 5),
            "kernel_size": k_size,
            "threshold": threshold,
            "min_area": min_area,
        }
        return clean_mask, meta

    def remove_hair(
        self,
        image_input: Union[Image.Image, np.ndarray],
        kernel_size: Optional[int] = None,
        threshold: Optional[int] = None,
        min_area: Optional[int] = None,
        max_coverage: Optional[float] = None,
        inpaint_radius: Optional[int] = None,
    ) -> Tuple[Union[Image.Image, np.ndarray], Dict[str, Any]]:
        """
        Applies conservative DullRazor-style inpainting to hair structures.

        Safety:
        - If no hair is detected, returns an exact copy of the image without inpainting.
        - If detected hair coverage exceeds max_coverage (default 15%), aborts inpainting
          to avoid corrupting large dark lesions or skin folds.
        - Never modifies the input in-place.
        """
        k_size = kernel_size if kernel_size is not None else self.hair_kernel_size
        thresh = threshold if threshold is not None else self.hair_threshold
        m_area = min_area if min_area is not None else self.hair_min_area
        m_cov = max_coverage if max_coverage is not None else self.hair_max_coverage
        i_rad = inpaint_radius if inpaint_radius is not None else self.inpaint_radius

        is_pil = isinstance(image_input, Image.Image)
        if is_pil:
            rgb_arr = np.array(image_input.convert("RGB"), dtype=np.uint8)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim != 3 or image_input.shape[2] != 3:
                raise ValueError("Expected 3-channel RGB NumPy array.")
            rgb_arr = image_input.copy()
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        mask, mask_meta = self.generate_hair_mask(
            rgb_arr, kernel_size=k_size, threshold=thresh, min_area=m_area
        )

        hair_pixels = mask_meta["hair_pixels"]
        coverage = mask_meta["coverage"]

        # Case 1: No hair detected
        if hair_pixels == 0:
            meta = {
                "applied": False,
                "hair_detected": False,
                "coverage": 0.0,
                "hair_pixels": 0,
                "reason": "no_hair_detected",
            }
            return (Image.fromarray(rgb_arr) if is_pil else rgb_arr), meta

        # Case 2: Coverage exceeded safety threshold (unreliable detection)
        if coverage > m_cov:
            meta = {
                "applied": False,
                "hair_detected": True,
                "coverage": coverage,
                "hair_pixels": hair_pixels,
                "reason": "coverage_exceeded_safety_limit",
                "max_coverage_limit": m_cov,
            }
            return (Image.fromarray(rgb_arr) if is_pil else rgb_arr), meta

        # Case 3: Conservative inpainting
        # Dilate mask slightly to cover edge transition gradients
        dilated_mask = cv2.dilate(
            mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )

        inpainted = cv2.inpaint(
            rgb_arr,
            dilated_mask,
            inpaintRadius=max(1, int(i_rad)),
            flags=cv2.INPAINT_TELEA,
        )

        meta = {
            "applied": True,
            "hair_detected": True,
            "coverage": coverage,
            "hair_pixels": hair_pixels,
            "inpaint_radius": i_rad,
            "method": "DullRazor-style bottom-hat + Telea inpainting",
        }

        output = Image.fromarray(inpainted) if is_pil else inpainted
        return output, meta

    # -------------------------------------------------------------------------
    # Phase 2: CLAHE Contrast Enhancement
    # -------------------------------------------------------------------------

    def apply_clahe(
        self,
        image_input: Union[Image.Image, np.ndarray],
        clip_limit: Optional[float] = None,
        tile_grid_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Union[Image.Image, np.ndarray], Dict[str, Any]]:
        """
        Applies Contrast Limited Adaptive Histogram Equalization (CLAHE)
        strictly to the L* luminance channel in CIELAB color space.

        The a* and b* chrominance channels are strictly preserved to maintain
        genuine skin tone and pigment chromaticity without artificial hue shifts.

        Never modifies the input in-place.
        """
        c_limit = float(clip_limit if clip_limit is not None else self.clahe_clip_limit)
        grid_size = tile_grid_size or self.clahe_tile_grid_size

        if c_limit <= 0:
            raise ValueError(f"CLAHE clip_limit must be positive, got {c_limit}")
        if not (isinstance(grid_size, tuple) and len(grid_size) == 2 and grid_size[0] > 0 and grid_size[1] > 0):
            raise ValueError(f"CLAHE tile_grid_size must be a tuple of 2 positive ints, got {grid_size}")

        is_pil = isinstance(image_input, Image.Image)
        if is_pil:
            rgb_arr = np.array(image_input.convert("RGB"), dtype=np.uint8)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim != 3 or image_input.shape[2] != 3:
                raise ValueError("Expected 3-channel RGB NumPy array.")
            rgb_arr = image_input.copy()
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        # Convert to CIELAB
        lab = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        orig_l_std = float(np.std(l_channel))

        # Apply CLAHE exclusively to luminance
        clahe = cv2.createCLAHE(clipLimit=c_limit, tileGridSize=grid_size)
        enhanced_l = clahe.apply(l_channel)

        enhanced_l_std = float(np.std(enhanced_l))

        # Recombine with original untouched chrominance channels
        enhanced_lab = cv2.merge([enhanced_l, a_channel, b_channel])
        enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

        meta = {
            "applied": True,
            "clip_limit": c_limit,
            "tile_grid_size": list(grid_size),
            "original_luminance_std": round(orig_l_std, 3),
            "enhanced_luminance_std": round(enhanced_l_std, 3),
            "chrominance_preserved": True,
        }

        output = Image.fromarray(enhanced_rgb) if is_pil else enhanced_rgb
        return output, meta

    # -------------------------------------------------------------------------
    # Phase 3: Color Constancy & Lighting Normalization
    # -------------------------------------------------------------------------

    @classmethod
    def estimate_illuminant(
        cls,
        image_input: Union[Image.Image, np.ndarray],
        method: str = "gray_world",
        power: float = 6.0,
    ) -> Tuple[float, float, float]:
        """
        Estimates the scene illuminant vector (e_R, e_G, e_B) using:
        - "gray_world" (p=1 Minkowski norm / channel average)
        - "shades_of_gray" (p-norm Minkowski, default p=6)
        - "max_rgb" (L_infinity norm / maximum intensity)
        """
        if isinstance(image_input, Image.Image):
            rgb_arr = np.array(image_input.convert("RGB"), dtype=np.uint8)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim != 3 or image_input.shape[2] != 3:
                raise ValueError("Expected 3-channel RGB NumPy array.")
            rgb_arr = image_input
        else:
            raise TypeError(f"Unsupported input type for illuminant estimation: {type(image_input)}")

        m = str(method).strip().lower()
        if m in ("gray_world", "grayworld", "gw"):
            e_r = float(np.mean(rgb_arr[:, :, 0]))
            e_g = float(np.mean(rgb_arr[:, :, 1]))
            e_b = float(np.mean(rgb_arr[:, :, 2]))
        elif m in ("shades_of_gray", "shadesofgray", "sog"):
            p = float(power)
            if p <= 0:
                raise ValueError(f"Power parameter p must be positive, got {p}")
            f64 = rgb_arr.astype(np.float64)
            e_r = float(np.mean(f64[:, :, 0] ** p) ** (1.0 / p))
            e_g = float(np.mean(f64[:, :, 1] ** p) ** (1.0 / p))
            e_b = float(np.mean(f64[:, :, 2] ** p) ** (1.0 / p))
        elif m in ("max_rgb", "maxrgb", "white_patch"):
            e_r = float(np.max(rgb_arr[:, :, 0]))
            e_g = float(np.max(rgb_arr[:, :, 1]))
            e_b = float(np.max(rgb_arr[:, :, 2]))
        else:
            raise ValueError(f"Unsupported color constancy method '{method}'.")

        return (e_r, e_g, e_b)

    def apply_color_constancy(
        self,
        image_input: Union[Image.Image, np.ndarray],
        method: Optional[str] = None,
        power: Optional[float] = None,
    ) -> Tuple[Union[Image.Image, np.ndarray], Dict[str, Any]]:
        """
        Applies illuminant estimation and channel scaling to reduce color cast.
        Supports 'gray_world', 'shades_of_gray' (p-norm), and 'max_rgb'.

        Safety:
        - If any channel illuminant is < 1.0 (near-zero energy / degenerate),
          aborts scaling to prevent extreme noise amplification or division by zero.
        - Scaling factors are safely clamped to [0.1, 5.0].
        - Pixel values are clipped to [0, 255] and cast to uint8.
        - Never modifies input in-place.
        """
        m = (method or self.color_constancy_method).strip().lower()
        p = float(power if power is not None else self.color_constancy_power)
        if p <= 0:
            raise ValueError(f"Color constancy power must be positive, got {p}")

        is_pil = isinstance(image_input, Image.Image)
        if is_pil:
            rgb_arr = np.array(image_input.convert("RGB"), dtype=np.uint8)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim != 3 or image_input.shape[2] != 3:
                raise ValueError("Expected 3-channel RGB NumPy array.")
            rgb_arr = image_input.copy()
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        e_r, e_g, e_b = self.estimate_illuminant(rgb_arr, method=m, power=p)

        # Safeguard: check for degenerate / near-zero illuminant
        min_e = min(e_r, e_g, e_b)
        if min_e < 1.0:
            meta = {
                "applied": False,
                "method": m,
                "power": p if m in ("shades_of_gray", "shadesofgray", "sog") else None,
                "reason": "degenerate_channel_illuminant",
                "estimated_illuminant": [round(e_r, 3), round(e_g, 3), round(e_b, 3)],
            }
            return (Image.fromarray(rgb_arr) if is_pil else rgb_arr), meta

        target = (e_r + e_g + e_b) / 3.0
        # Compute scaling factors with safe clamping
        s_r = float(np.clip(target / e_r, 0.1, 5.0))
        s_g = float(np.clip(target / e_g, 0.1, 5.0))
        s_b = float(np.clip(target / e_b, 0.1, 5.0))

        # Apply channel scaling
        f32 = rgb_arr.astype(np.float32)
        f32[:, :, 0] *= s_r
        f32[:, :, 1] *= s_g
        f32[:, :, 2] *= s_b

        corrected = np.clip(np.round(f32), 0, 255).astype(np.uint8)

        meta = {
            "applied": True,
            "method": m,
            "power": p if m in ("shades_of_gray", "shadesofgray", "sog") else None,
            "estimated_illuminant": [round(e_r, 3), round(e_g, 3), round(e_b, 3)],
            "scaling_factors": [round(s_r, 3), round(s_g, 3), round(s_b, 3)],
            "finite_check": bool(np.all(np.isfinite(corrected))),
        }

        output = Image.fromarray(corrected) if is_pil else corrected
        return output, meta

    def normalize_lighting(
        self,
        image_input: Union[Image.Image, np.ndarray],
        method: Optional[str] = None,
        target_luminance: Optional[float] = None,
    ) -> Tuple[Union[Image.Image, np.ndarray], Dict[str, Any]]:
        """
        Normalizes scene illumination in CIELAB L* luminance space.
        Preserves a* and b* chrominance channels untouched.

        Supported methods:
        - 'gamma': Applies exponential luminance curve adjustment so mean L* matches target.
        - 'percentile': Stretches L* contrast between 2nd and 98th percentiles.

        Safety:
        - If image luminance standard deviation is near zero (< 1.0) or mean L* is extreme (< 5 or > 250),
          aborts adjustment with applied=False to prevent noise blowout.
        - Never modifies input in-place.
        """
        m = (method or self.lighting_method).strip().lower()
        target_l = float(target_luminance if target_luminance is not None else self.lighting_target_luminance)

        if m not in ("gamma", "percentile"):
            raise ValueError(f"Unsupported lighting normalization method '{method}'. Supported: 'gamma', 'percentile'.")
        if not (0.0 < target_l < 255.0):
            raise ValueError(f"target_luminance must be between 0 and 255, got {target_l}")

        is_pil = isinstance(image_input, Image.Image)
        if is_pil:
            rgb_arr = np.array(image_input.convert("RGB"), dtype=np.uint8)
        elif isinstance(image_input, np.ndarray):
            if image_input.ndim != 3 or image_input.shape[2] != 3:
                raise ValueError("Expected 3-channel RGB NumPy array.")
            rgb_arr = image_input.copy()
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        lab = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        l_mean = float(np.mean(l_channel))
        l_std = float(np.std(l_channel))

        # Check for degenerate mean luminance (near-pitch-black or near-pure-white)
        if l_mean < 5.0 or l_mean > 250.0:
            meta = {
                "applied": False,
                "method": m,
                "reason": "degenerate_luminance",
                "mean_luminance": round(l_mean, 3),
                "std_luminance": round(l_std, 3),
            }
            return (Image.fromarray(rgb_arr) if is_pil else rgb_arr), meta

        if m == "gamma":
            # Normalization curve: (L/255)^gamma = target/255
            # gamma = ln(target/255) / ln(mean/255)
            norm_target = target_l / 255.0
            norm_mean = l_mean / 255.0
            raw_gamma = np.log(norm_target) / np.log(norm_mean)
            # Clamp gamma between 0.5 and 2.0 to avoid extreme unnatural distortion
            gamma = float(np.clip(raw_gamma, 0.5, 2.0))

            l_f32 = l_channel.astype(np.float32) / 255.0
            adjusted_l = np.clip(np.power(l_f32, gamma) * 255.0, 0, 255).astype(np.uint8)
            norm_meta_details = {"gamma": round(gamma, 3), "target_luminance": target_l}
        else:  # "percentile"
            p2 = float(np.percentile(l_channel, 2))
            p98 = float(np.percentile(l_channel, 98))
            if p98 - p2 < 10.0 or l_std < 1.0:
                meta = {
                    "applied": False,
                    "method": m,
                    "reason": "contrast_span_too_narrow",
                    "p2": round(p2, 3),
                    "p98": round(p98, 3),
                    "std_luminance": round(l_std, 3),
                }
                return (Image.fromarray(rgb_arr) if is_pil else rgb_arr), meta
            l_f32 = (l_channel.astype(np.float32) - p2) / (p98 - p2) * 255.0
            adjusted_l = np.clip(np.round(l_f32), 0, 255).astype(np.uint8)
            norm_meta_details = {"p2": round(p2, 3), "p98": round(p98, 3)}

        new_mean = float(np.mean(adjusted_l))
        enhanced_lab = cv2.merge([adjusted_l, a_channel, b_channel])
        enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

        meta = {
            "applied": True,
            "method": m,
            "original_mean_luminance": round(l_mean, 3),
            "normalized_mean_luminance": round(new_mean, 3),
            "chrominance_preserved": True,
            "finite_check": bool(np.all(np.isfinite(enhanced_rgb))),
            **norm_meta_details,
        }

        output = Image.fromarray(enhanced_rgb) if is_pil else enhanced_rgb
        return output, meta

    # -------------------------------------------------------------------------
    # Core Resizing & Standardization
    # -------------------------------------------------------------------------

    def resize_letterbox(
        self,
        image: Image.Image,
        target_size: Optional[Tuple[int, int]] = None,
        pad_color: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Aspect-ratio preserving letterbox resizing.
        """
        target_w, target_h = target_size or self.target_size
        padding_color = pad_color or self.pad_color

        orig_w, orig_h = image.size
        scale = min(target_w / orig_w, target_h / orig_h)

        scaled_w = max(1, int(round(orig_w * scale)))
        scaled_h = max(1, int(round(orig_h * scale)))

        scaled_w = min(scaled_w, target_w)
        scaled_h = min(scaled_h, target_h)

        resized_content = image.resize((scaled_w, scaled_h), resample=self.resample)

        canvas = Image.new("RGB", (target_w, target_h), color=padding_color)

        pad_left = (target_w - scaled_w) // 2
        pad_top = (target_h - scaled_h) // 2
        pad_right = target_w - scaled_w - pad_left
        pad_bottom = target_h - scaled_h - pad_top

        canvas.paste(resized_content, (pad_left, pad_top))

        meta = {
            "mode": "letterbox",
            "original_dimensions": {"width": orig_w, "height": orig_h},
            "scaled_dimensions": {"width": scaled_w, "height": scaled_h},
            "processed_dimensions": {"width": target_w, "height": target_h},
            "scale_factor": scale,
            "padding": {
                "left": pad_left,
                "top": pad_top,
                "right": pad_right,
                "bottom": pad_bottom,
            },
            "pad_color": list(padding_color),
        }
        return canvas, meta

    def resize_direct(
        self,
        image: Image.Image,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Legacy direct resizing method without aspect ratio preservation.
        Matches ResNet-18 baseline training and inference preprocessing.
        """
        target_w, target_h = target_size or self.target_size
        orig_w, orig_h = image.size

        resized = image.resize((target_w, target_h), resample=self.resample)

        meta = {
            "mode": "direct_resize",
            "original_dimensions": {"width": orig_w, "height": orig_h},
            "scaled_dimensions": {"width": target_w, "height": target_h},
            "processed_dimensions": {"width": target_w, "height": target_h},
            "scale_factor": (target_w / orig_w, target_h / orig_h),
            "padding": {"left": 0, "top": 0, "right": 0, "bottom": 0},
            "pad_color": None,
        }
        return resized, meta

    def preprocess_image(
        self,
        image_input: Union[str, Path, bytes, bytearray, io.IOBase, Image.Image, np.ndarray],
        mode: Optional[str] = None,
        enable_hair_removal: Optional[bool] = None,
        enable_clahe: Optional[bool] = None,
        enable_color_constancy: Optional[bool] = None,
        color_constancy_method: Optional[str] = None,
        enable_lighting_normalization: Optional[bool] = None,
        lighting_method: Optional[str] = None,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Ingests image input, applies optional optical filters (hair removal, color constancy,
        lighting normalization, CLAHE), and standardizes dimensions to target size.

        Returns:
            (standardized_pil_image, metadata_dict)
        """
        pil_image = self.load_image(image_input)
        selected_mode = (mode or self.mode).strip().lower()

        combined_meta: Dict[str, Any] = {}

        # 1. Optional DullRazor hair reduction
        do_hair = self.enable_hair_removal if enable_hair_removal is None else bool(enable_hair_removal)
        if do_hair:
            pil_image, hair_meta = self.remove_hair(pil_image)
            combined_meta["hair_removal"] = hair_meta

        # 2. Optional Color Constancy (Illuminant Cast Correction)
        do_cc = self.enable_color_constancy if enable_color_constancy is None else bool(enable_color_constancy)
        if do_cc:
            pil_image, cc_meta = self.apply_color_constancy(
                pil_image, method=color_constancy_method
            )
            combined_meta["color_constancy"] = cc_meta

        # 3. Optional Lighting Normalization (CIELAB L* Luminance Curve)
        do_light = self.enable_lighting_normalization if enable_lighting_normalization is None else bool(enable_lighting_normalization)
        if do_light:
            pil_image, light_meta = self.normalize_lighting(
                pil_image, method=lighting_method
            )
            combined_meta["lighting_normalization"] = light_meta

        # 4. Optional CIELAB CLAHE contrast enhancement
        do_clahe = self.enable_clahe if enable_clahe is None else bool(enable_clahe)
        if do_clahe:
            pil_image, clahe_meta = self.apply_clahe(pil_image)
            combined_meta["clahe"] = clahe_meta

        # 5. Standardized Resizing
        if selected_mode in ("letterbox", "letterboxed", "pad"):
            canvas, resize_meta = self.resize_letterbox(pil_image)
        elif selected_mode in ("direct_resize", "direct", "legacy", "stretch"):
            canvas, resize_meta = self.resize_direct(pil_image)
        else:
            raise ValueError(f"Unknown preprocessing mode: '{selected_mode}'")

        combined_meta.update(resize_meta)
        return canvas, combined_meta

    def preprocess_array(
        self,
        image_input: Union[str, Path, bytes, bytearray, io.IOBase, Image.Image, np.ndarray],
        mode: Optional[str] = None,
        enable_hair_removal: Optional[bool] = None,
        enable_clahe: Optional[bool] = None,
        enable_color_constancy: Optional[bool] = None,
        color_constancy_method: Optional[str] = None,
        enable_lighting_normalization: Optional[bool] = None,
        lighting_method: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Returns standardized raw uint8 NumPy array of shape (H, W, 3).
        """
        pil_img, meta = self.preprocess_image(
            image_input,
            mode=mode,
            enable_hair_removal=enable_hair_removal,
            enable_clahe=enable_clahe,
            enable_color_constancy=enable_color_constancy,
            color_constancy_method=color_constancy_method,
            enable_lighting_normalization=enable_lighting_normalization,
            lighting_method=lighting_method,
        )
        arr = np.array(pil_img, dtype=np.uint8)
        meta["array_shape"] = list(arr.shape)
        meta["dtype"] = str(arr.dtype)
        return arr, meta

    def preprocess_tensor(
        self,
        image_input: Union[str, Path, bytes, bytearray, io.IOBase, Image.Image, np.ndarray],
        mode: Optional[str] = None,
        normalize: bool = True,
        add_batch_dim: bool = True,
        enable_hair_removal: Optional[bool] = None,
        enable_clahe: Optional[bool] = None,
        enable_color_constancy: Optional[bool] = None,
        color_constancy_method: Optional[str] = None,
        enable_lighting_normalization: Optional[bool] = None,
        lighting_method: Optional[str] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Returns standardized PyTorch tensor formatted for CNN model input.
        """
        if not HAS_TORCH:  # pragma: no cover
            raise RuntimeError("PyTorch is required for preprocess_tensor().")

        pil_img, meta = self.preprocess_image(
            image_input,
            mode=mode,
            enable_hair_removal=enable_hair_removal,
            enable_clahe=enable_clahe,
            enable_color_constancy=enable_color_constancy,
            color_constancy_method=color_constancy_method,
            enable_lighting_normalization=enable_lighting_normalization,
            lighting_method=lighting_method,
        )

        tensor = TF.to_tensor(pil_img)

        if normalize:
            tensor = TF.normalize(
                tensor,
                mean=list(IMAGENET_MEAN),
                std=list(IMAGENET_STD),
            )
            meta["normalized"] = True
            meta["normalization_stats"] = {
                "mean": list(IMAGENET_MEAN),
                "std": list(IMAGENET_STD),
            }
        else:
            meta["normalized"] = False

        if add_batch_dim:
            tensor = tensor.unsqueeze(0)

        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("Preprocessed tensor contains non-finite values (NaN or Inf).")

        meta["tensor_shape"] = list(tensor.shape)
        meta["tensor_dtype"] = str(tensor.dtype)
        return tensor, meta


# Alias for compatibility with project naming specifications
DermAIPreprocessingEngine = SkinImagePreprocessor


def get_default_preprocessor(
    mode: str = "letterbox",
    enable_hair_removal: bool = False,
    enable_clahe: bool = False,
    enable_color_constancy: bool = False,
    color_constancy_method: str = "gray_world",
    enable_lighting_normalization: bool = False,
    lighting_method: str = "gamma",
) -> SkinImagePreprocessor:
    """Factory helper returning a configured preprocessor instance."""
    return SkinImagePreprocessor(
        target_size=DEFAULT_TARGET_SIZE,
        mode=mode,
        enable_hair_removal=enable_hair_removal,
        enable_clahe=enable_clahe,
        enable_color_constancy=enable_color_constancy,
        color_constancy_method=color_constancy_method,
        enable_lighting_normalization=enable_lighting_normalization,
        lighting_method=lighting_method,
    )
