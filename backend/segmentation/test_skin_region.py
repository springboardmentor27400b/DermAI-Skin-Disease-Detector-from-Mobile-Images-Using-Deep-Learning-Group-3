
import cv2
from skin_region import detect_skin_region

# Enter the path of an existing dataset image.
image_path = r"C:\Users\Dell\Desktop\Derm  AI\dataset\images\imgs_part_1\PAT_100_393_595.png"

# Read the image.
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Could not find the dataset image.")

# Detect skin region.
result = detect_skin_region(image)

print("Skin region detection successful!")
print("Detected skin percentage:", result["skin_percentage"], "%")

# Save the generated mask.
cv2.imwrite(
    "skin_region_mask.png",
    result["skin_mask"]
)

print("Skin mask saved as skin_region_mask.png")
