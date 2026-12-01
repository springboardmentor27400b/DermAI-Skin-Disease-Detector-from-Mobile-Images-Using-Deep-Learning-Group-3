import cv2
from lesion_localization import localize_lesion

# Load the dataset image.
image_path = r"C:\Users\Dell\Desktop\Derm  AI\dataset\images\imgs_part_1\PAT_100_393_595.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Could not find the dataset image.")

# Perform lesion localization.
result = localize_lesion(image)

# Save the lesion mask.
cv2.imwrite(
    "lesion_mask.png",
    result["lesion_mask"]
)

# Save the image with the detected bounding box.
cv2.imwrite(
    "localized_lesion.png",
    result["localized_image"]
)

print("Lesion localization completed!")
print("Lesion mask saved as lesion_mask.png")
print("Localized image saved as localized_lesion.png")