import cv2
from lesion_localization import localize_lesion
from lesion_mask import generate_lesion_mask

# Load the dataset image.
image_path = r"C:\Users\Dell\Desktop\Derm  AI\dataset\images\imgs_part_1\PAT_100_393_595.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Could not find the dataset image.")

# Generate the initial lesion mask.
localization_result = localize_lesion(image)

# Clean and generate the final binary mask.
final_mask = generate_lesion_mask(
    localization_result["lesion_mask"]
)

# Save the generated mask.
cv2.imwrite("final_lesion_mask.png", final_mask)

print("Lesion mask generation completed!")
print("Final lesion mask saved as final_lesion_mask.png")