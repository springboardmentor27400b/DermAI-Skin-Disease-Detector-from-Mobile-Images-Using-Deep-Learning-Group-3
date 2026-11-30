"""Strict single-image inference using a real trained checkpoint (never a demo fallback)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.ml.archs import ARCHS, build  # noqa: E402
from app.services import preprocess, quality  # noqa: E402
from app.services.inference import NAMES  # noqa: E402


def predict_one(image_path: Path, checkpoint_path: Path, device: str = "auto") -> dict:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    raw = image_path.read_bytes()
    image = quality.load_image(raw)  # rejects corrupt, unsupported and undersized input
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    arch = checkpoint.get("arch")
    classes = checkpoint.get("classes")
    if arch not in ARCHS or not isinstance(classes, list) or not classes:
        raise ValueError("Checkpoint must declare a supported architecture and its class vocabulary")
    size = int(checkpoint.get("input_size", checkpoint.get("size", 224)))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, _ = build(arch, len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    _, tensor = preprocess.preprocess(image, size=size)
    with torch.no_grad():
        logits = model(torch.from_numpy(tensor)[None].to(device)).float()
        if logits.ndim != 2 or logits.shape[1] != len(classes):
            raise ValueError("Loaded model output does not match the checkpoint class vocabulary")
        probabilities = torch.softmax(logits / float(checkpoint.get("temperature", 1.0)), dim=1)[0].cpu().numpy()
    if not np.isfinite(probabilities).all() or not np.isclose(float(probabilities.sum()), 1.0, atol=1e-5):
        raise RuntimeError("Model returned invalid probabilities")
    ranked = sorted(({"class": name, "name": NAMES.get(name, name), "probability": float(probabilities[i])}
                     for i, name in enumerate(classes)), key=lambda row: row["probability"], reverse=True)
    return {"image": str(image_path), "model_version": checkpoint.get("version", arch), "architecture": arch,
            "simulated": False, "predicted_class": ranked[0]["class"], "predicted_name": ranked[0]["name"],
            "confidence": ranked[0]["probability"], "probabilities": ranked}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = ap.parse_args()
    try:
        result = predict_one(args.image, args.checkpoint, args.device)
    except (OSError, ValueError, quality.QualityError, RuntimeError) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
