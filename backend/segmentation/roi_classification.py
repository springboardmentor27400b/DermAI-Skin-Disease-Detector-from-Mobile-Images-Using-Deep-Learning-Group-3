
import json
from pathlib import Path

from ..prediction import predict_skin_lesion


# --------------------------------------------------
# ROI CLASSIFICATION
# --------------------------------------------------

def classify_saved_rois(
    roi_directory="segmentation_outputs/rois",
    output_file="segmentation_outputs/roi_predictions.json"
):

    roi_directory = Path(roi_directory)
    output_file = Path(output_file)

    if not roi_directory.exists():
        raise FileNotFoundError(
            f"ROI directory not found: {roi_directory}"
        )

    # Find all saved ROI images
    roi_files = sorted(
        list(roi_directory.glob("*.png")) +
        list(roi_directory.glob("*.jpg")) +
        list(roi_directory.glob("*.jpeg"))
    )

    if not roi_files:
        raise ValueError("No ROI images found.")

    results = []

    # Classify each ROI
    for roi_path in roi_files:

        print(f"\nClassifying: {roi_path.name}")

        image_bytes = roi_path.read_bytes()

        prediction = predict_skin_lesion(image_bytes)

        results.append({
            "roi_filename": roi_path.name,
            "prediction": prediction["prediction"],
            "confidence": prediction["confidence"],
            "probabilities": prediction["probabilities"],
            "top_predictions": prediction["top_predictions"]
        })

        print("Predicted class:", prediction["prediction"])
        print("Confidence:", prediction["confidence"], "%")

    # Save prediction results
    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nROI classification completed.")
    print("Total ROIs classified:", len(results))
    print("Results saved to:", output_file)

    return results
