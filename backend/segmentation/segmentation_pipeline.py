
import cv2
import os
import json

from .roi_extraction import extract_lesion_rois
from .skin_region import detect_skin_region
from .lesion_localization import localize_lesion
from .lesion_mask import generate_lesion_mask
from .lesion_boundary import detect_lesion_boundary
from .background_separation import separate_lesion_background


def run_segmentation(image_path, output_dir="segmentation_outputs"):

    # 1. Read input image
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Could not read the input image.")

    os.makedirs(output_dir, exist_ok=True)

    print("Input image loaded:", image.shape)

    # 2. Detect skin region
    skin_result = detect_skin_region(image)
    skin_mask = skin_result["skin_mask"]

    print("Skin region detection completed.")
    print(
        "Detected skin percentage:",
        skin_result["skin_percentage"],
        "%"
    )

    cv2.imwrite(
        os.path.join(output_dir, "skin_region_mask.png"),
        skin_mask
    )

    # 3. Resize image to match localization output
    resized_image = cv2.resize(image, (512, 512))

    # 4. Localize candidate lesion regions
    localization_result = localize_lesion(
        image,
        skin_mask=skin_mask
    )

    lesion_mask = localization_result["lesion_mask"]
    localized_image = localization_result["localized_image"]
    candidate_count = localization_result["lesion_count"]

    print("Lesion localization completed.")
    print("Candidate regions detected:", candidate_count)

    cv2.imwrite(
        os.path.join(output_dir, "localized_lesion.png"),
        localized_image
    )

    # 5. Generate clean lesion mask
    final_mask = generate_lesion_mask(lesion_mask)

    print("Lesion mask generation completed.")

    cv2.imwrite(
        os.path.join(output_dir, "final_lesion_mask.png"),
        final_mask
    )

    # 6. Extract individual candidate lesion ROIs
    roi_result = extract_lesion_rois(
        resized_image,
        localization_result["detected_lesions"],
        lesion_mask=final_mask,
        output_dir=os.path.join(output_dir, "rois")
    )

    print("ROI extraction completed.")
    print("Candidate ROIs extracted:", roi_result["roi_count"])

    # 7. Detect lesion boundaries
    boundary_result = detect_lesion_boundary(
        final_mask,
        resized_image
    )

    print("Lesion boundary detection completed.")
    print(
        "Detected boundaries:",
        boundary_result["boundary_count"]
    )

    cv2.imwrite(
        os.path.join(output_dir, "lesion_boundary.png"),
        boundary_result["boundary_image"]
    )

    # 8. Separate candidate regions from background
    separated_image = separate_lesion_background(
        resized_image,
        final_mask
    )

    print("Background separation completed.")

    cv2.imwrite(
        os.path.join(output_dir, "background_separated.png"),
        separated_image
    )

    # 9. Save candidate-region details
    with open(
        os.path.join(output_dir, "candidate_regions.json"),
        "w"
    ) as file:
        json.dump(
            localization_result["detected_lesions"],
            file,
            indent=4
        )

    # 10. Save ROI details
    with open(
        os.path.join(output_dir, "roi_details.json"),
        "w"
    ) as file:
        json.dump(
            roi_result["rois"],
            file,
            indent=4
        )

    print("\nAll segmentation stages completed!")

    return {
        "skin_percentage": skin_result["skin_percentage"],
        "candidate_count": candidate_count,
        "roi_count": roi_result["roi_count"],
        "boundary_count": boundary_result["boundary_count"],
        "output_directory": output_dir
    }


if __name__ == "__main__":

    image_path = r"C:\Users\Dell\Desktop\Derm  AI\dataset\images\imgs_part_1\PAT_100_393_595.png"

    result = run_segmentation(image_path)

    print("\nFinal Results:")
    print(result)
