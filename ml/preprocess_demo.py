"""Run API-equivalent image validation and classifier preprocessing on one image."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.services import preprocess, quality, segment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, default=Path("deliverables/preprocess_example"))
    ap.add_argument("--size", type=int, default=preprocess.SIZE)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        raw = a.image.read_bytes()
        im = quality.load_image(raw)
    except (OSError, quality.QualityError) as e:
        ap.error(str(e))
    q = quality.assess(im)
    roi = segment.segment(im)
    q = quality.add_lesion_check(q, roi["area"], roi["border"])
    resized, tensor = preprocess.preprocess(im, roi["bbox"], size=a.size)
    resized.save(a.out / "resized_rgb.png")
    np.save(a.out / "normalized_chw.npy", tensor)
    result = {"input": str(a.image), "format": "RGB after EXIF orientation", "input_dimensions": list(im.size),
              "model_dimensions": [a.size, a.size], "tensor_shape": list(tensor.shape),
              "tensor_dtype": str(tensor.dtype), "tensor_min": float(tensor.min()), "tensor_max": float(tensor.max()),
              "normalization": {"scale": "pixel / 255", "mean": [0.485, 0.456, 0.406],
                                "std": [0.229, 0.224, 0.225]},
              "quality": q, "roi_is_heuristic_visualization_only": True}
    (a.out / "preprocess_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
