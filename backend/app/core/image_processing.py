"""
Deterministic image validation and preprocessing for DermAI.

`preprocess_upload` validates and decodes an upload, applies EXIF orientation,
converts to RGB, and assesses quality. The file called “original” is an
EXIF-corrected decoded RGB copy of the Workbench-edited upload; the originally
selected source file is not retained byte-for-byte. It creates an unenhanced
512×512 canonical PNG using LANCZOS aspect-fit and white letterboxing. Optional
Pillow adjustments create a separate display PNG and never alter the canonical
model image. Training and inference convert canonical uint8 RGB to a tensor and
apply ImageNet mean/std normalization once.

The experimental ROI focus crop is preview-only and is not applied to either
stored rendition.
"""

from io import BytesIO
from pathlib import Path
from uuid import uuid4
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageEnhance, ImageFile, ImageOps, UnidentifiedImageError

from app.core.image_enhancement import apply_optional_enhancements
from app.core.image_quality import assess_image_quality
from app.core.storage import ORIGINAL_DIR, PROCESSED_DIR

ImageFile.LOAD_TRUNCATED_IMAGES = False

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MIN_DECODED_SIDE_PX = 32
TARGET_SIZE = 512
MODEL_INPUT_SIZE = 224
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}
FORMAT_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}

PREDICTION_UNAVAILABLE = "Not performed - model not trained"

PREPROCESSING_STEPS = [
    "decode_and_validate",
    "exif_orientation_correction",
    "convert_rgb_8bit",
    "store_uint8_rgb_then_model_tensor_normalization",
    "quality_heuristics",
    "retain_original_rgb",
    "aspect_preserving_resize_max_512",
    "optional_bounded_enhancements_on_512px_fitted_content_for_display_only",
    "letterbox_to_512x512_rgb_png",
]


def preprocess_upload(
    file: UploadFile,
    contents: bytes,
    processing_options: dict | None = None,
    source_file_contents: bytes | None = None,
    source_filename: str | None = None,
    source_content_type: str | None = None,
) -> dict:
    """
    Validate and preprocess an uploaded skin image.

    Saves a decoded Workbench-upload copy, an optional byte-for-byte selected
    source copy, an unenhanced canonical 512×512 RGB PNG, and an optional
    separate enhanced display PNG. Does not write image bytes to the database
    or run a disease model.
    """
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided.",
        )

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Only JPEG, PNG and WebP images are supported.",
        )

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Image size must not exceed {MAX_FILE_SIZE_MB} MB.",
        )

    source_details = None
    if source_file_contents is not None:
        if not source_filename:
            raise HTTPException(status_code=400, detail="The original source filename is missing.")
        if source_content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail="The original source must be a JPEG, PNG or WebP image.")
        if not source_file_contents:
            raise HTTPException(status_code=400, detail="The original source file is empty.")
        if len(source_file_contents) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail=f"Original image size must not exceed {MAX_FILE_SIZE_MB} MB.")
        try:
            with Image.open(BytesIO(source_file_contents)) as source:
                source_format = source.format
                if source_format not in ALLOWED_FORMATS or source_format != {
                    "image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"
                }[source_content_type]:
                    raise HTTPException(status_code=415, detail="The original source format does not match its content type.")
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Original image dimensions are too large.")
                if min(source.size) < MIN_DECODED_SIDE_PX:
                    raise HTTPException(status_code=400, detail="Original image resolution is too low.")
                source.verify()
            with Image.open(BytesIO(source_file_contents)) as source:
                oriented_source = ImageOps.exif_transpose(source)
                source_dimensions = oriented_source.size if oriented_source is not None else source.size
            source_details = {
                "format": source_format,
                "dimensions": {"width": source_dimensions[0], "height": source_dimensions[1]},
            }
        except HTTPException:
            raise
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
            raise HTTPException(status_code=400, detail="Invalid or unreadable original source image.") from None

    stem = uuid4().hex
    try:
        with Image.open(BytesIO(contents)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported image format.",
                )
            source_format = image.format

            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions are too large.",
                )

            image.verify()

        with Image.open(BytesIO(contents)) as image:
            oriented = ImageOps.exif_transpose(image)
            if oriented is None:
                oriented = image
            rgb = oriented.convert("RGB")
            original_width, original_height = rgb.size

            if min(original_width, original_height) < MIN_DECODED_SIDE_PX:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Image resolution is too low. Each side must be "
                        f"at least {MIN_DECODED_SIDE_PX} pixels after decoding."
                    ),
                )

            quality_assessment = assess_image_quality(rgb)

            # Validate options before writing artifacts so invalid requests
            # cannot leave partially stored uploads behind.
            fitted = rgb.copy()
            fitted.thumbnail((TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS)
            try:
                enhanced, enhancement_metadata = apply_optional_enhancements(
                    fitted, processing_options
                )
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from None

            original_name = f"{stem}_original{FORMAT_EXTENSIONS[source_format]}"
            rgb.save(ORIGINAL_DIR / original_name, format=source_format)
            source_name = None
            if source_details is not None:
                source_name = f"{stem}_source{FORMAT_EXTENSIONS[source_details['format']]}"
                (ORIGINAL_DIR / source_name).write_bytes(source_file_contents)

            # The canonical model image is always built from the unenhanced upload.
            # Enhancement options produce a separate display rendition below.
            canonical = Image.new("RGB", (TARGET_SIZE, TARGET_SIZE), "white")
            x = (TARGET_SIZE - fitted.width) // 2
            y = (TARGET_SIZE - fitted.height) // 2
            canonical.paste(fitted, (x, y))

            output_name = f"{stem}.png"
            canonical.save(PROCESSED_DIR / output_name, format="PNG")

            enhanced_name = None
            if enhancement_metadata["enabled"]:
                display_image = Image.new("RGB", (TARGET_SIZE, TARGET_SIZE), "white")
                display_image.paste(enhanced, (x, y))
                enhanced_name = f"{stem}_enhanced.png"
                display_image.save(PROCESSED_DIR / enhanced_name, format="PNG")
    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid or unreadable image file.",
        ) from None

    return {
        "message": "Image uploaded and preprocessed successfully.",
        "original_filename": Path(source_filename or file.filename).name,
        "original_dimensions": {
            "width": (source_details["dimensions"]["width"] if source_details else original_width),
            "height": (source_details["dimensions"]["height"] if source_details else original_height),
        },
        "uploaded_dimensions": {"width": original_width, "height": original_height},
        "processed_dimensions": {
            "width": TARGET_SIZE,
            "height": TARGET_SIZE,
        },
        "processed_image_url": f"/processed-images/{output_name}",
        "canonical_processed_image_url": f"/processed-images/{output_name}",
        "processed_filename": output_name,
        "original_retained": True,
        "retention": {
            "workbench_upload_retained": True,
            "retained_workbench_filename": original_name,
            "selected_source_file_retained_byte_for_byte": source_name is not None,
            "retained_source_filename": source_name,
            "retained_copy_semantics": (
                "The selected source file is retained byte-for-byte; the workbench crop is stored separately."
                if source_name is not None else
                "Decoded EXIF-corrected RGB copy of the Workbench upload; the selected source file was not supplied separately."
            ),
        },
        "enhanced_image_url": f"/processed-images/{enhanced_name}" if enhanced_name else None,
        "display_image_url": (
            f"/processed-images/{enhanced_name}" if enhanced_name else f"/processed-images/{output_name}"
        ),
        "prediction_status": PREDICTION_UNAVAILABLE,
        "quality_assessment": quality_assessment,
        "preprocessing": {
            "steps": PREPROCESSING_STEPS,
            "color_space": "RGB",
            "channels": 3,
            "pixel_range": "uint8_0_255",
            "model_normalization": "in_ml_pipeline_tensor_conversion_and_imagenet_mean_std",
            "stored_image_size": [TARGET_SIZE, TARGET_SIZE],
            "model_input_size": [MODEL_INPUT_SIZE, MODEL_INPUT_SIZE],
            "aspect_ratio": "preserved_with_letterbox",
            "normalization_note": (
                "Stored pixels are 8-bit RGB. Training and inference convert "
                "to float tensors and apply the shared ImageNet mean/std transform. "
                "The canonical stored image is always unenhanced; optional adjustments are "
                "saved separately for display and are not used by classifier inference."
            ),
            "enhancements_apply_to": "separate_display_rendition_only",
            "enhancements_applied": enhancement_metadata["methods"],
            "image_processing": enhancement_metadata,
        },
    }
def create_contrast_enhancement(image_bytes: bytes, factor: float = 1.15) -> dict:
    """
    Create an optional experimental contrast-enhanced image.

    The source image is never modified. This is not a medical enhancement
    and must not be treated as a diagnostic result.
    """
    if not 0.5 <= factor <= 1.5:
        raise ValueError("Contrast factor must be between 0.5 and 1.5.")

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            source.load()
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise ValueError("Invalid or unreadable image.") from None

    enhanced = ImageEnhance.Contrast(image).enhance(factor)

    output = BytesIO()
    enhanced.save(output, format="PNG")

    return {
        "image_bytes": output.getvalue(),
        "dimensions": {
            "width": enhanced.width,
            "height": enhanced.height,
        },
        "method": "Pillow global contrast enhancement",
        "factor": factor,
        "status": "experimental_not_medically_validated",
        "warning": (
            "Contrast enhancement may alter the visual appearance of skin. "
            "This output is not a diagnosis or validated medical image."
        ),
    }
