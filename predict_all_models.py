"""Predict an input skin image across all 5 trained models and display comparison results.

Usage:
  python predict_all_models.py path/to/skin_image.jpg
"""
import argparse
import sys
from pathlib import Path
import pandas as pd

# Path setup
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "dermai" / "ml"))
sys.path.insert(0, str(ROOT / "dermai" / "backend"))

from predict import predict_one

MODELS = [
    ("convnext_tiny", "deliverables/model_training/runs/convnext_tiny/convnext_tiny.pt"),
    ("densenet121", "deliverables/model_training/runs/densenet121/densenet121.pt"),
    ("efficientnet_b0", "deliverables/model_training/runs/efficientnet_b0/efficientnet_b0.pt"),
    ("resnet50", "deliverables/model_training/runs/resnet50/resnet50.pt"),
    ("mobilenet_v2", "deliverables/model_training/runs/mobilenet_v2/mobilenet_v2.pt"),
]

def main():
    parser = argparse.ArgumentParser(description="Predict skin lesion across all 5 models")
    parser.add_argument("image", nargs="?", help="Path to image file (JPG, PNG)")
    args = parser.parse_args()

    image_path = None
    if args.image:
        image_path = Path(args.image)
    else:
        # Look for a default sample image if none provided
        sample_candidates = list(Path("dermai/deliverables/preprocessing_validation/sources").glob("*.png"))
        if sample_candidates:
            image_path = sample_candidates[0]
            print(f"No image path specified. Using sample image: {image_path}\n")
        else:
            print("Please specify an image path: python predict_all_models.py <image_path>")
            sys.exit(1)

    if not image_path.exists():
        print(f"Error: Image '{image_path}' not found.")
        sys.exit(1)

    print(f"Analyzing image: {image_path}")
    print("=" * 80)

    results = []
    base_dir = ROOT / "dermai"

    for model_name, rel_ckpt_path in MODELS:
        ckpt_path = base_dir / rel_ckpt_path
        if not ckpt_path.exists():
            results.append({
                "Model": model_name,
                "Predicted Class": "N/A",
                "Disease / Condition": "Checkpoint not found",
                "Confidence": "0.0%",
                "Top 3 Predictions": "N/A"
            })
            continue

        try:
            res = predict_one(image_path, ckpt_path)
            top3 = ", ".join(f"{p['name']} ({p['probability']:.1%})" for p in res["probabilities"][:3])
            results.append({
                "Model": model_name,
                "Predicted Class": res["predicted_class"],
                "Disease / Condition": res["predicted_name"],
                "Confidence": f"{res['confidence']:.1%}",
                "Top 3 Predictions": top3
            })
        except Exception as e:
            results.append({
                "Model": model_name,
                "Predicted Class": "Error",
                "Disease / Condition": str(e),
                "Confidence": "0.0%",
                "Top 3 Predictions": "N/A"
            })

    df = pd.DataFrame(results)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(df.to_string(index=False))
    print("=" * 80)
    print("\n[Note: This is an experimental research model and not a medical diagnosis.]")

if __name__ == "__main__":
    main()
