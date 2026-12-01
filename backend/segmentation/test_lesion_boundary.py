import cv2
from lesion_localization import localize_lesion
from lesion_boundary import detect_lesion_boundary

# Load the dataset image.
image_path = r"C:\Users\Dell\Desktop\Derm  AI\dataset\images\imgs_part_1\PAT_100_393_595.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Could not find the dataset image.")

# Resize the image to match the localization mask.
image = cv2.resize(image, (512, 512))

# First, localize the possible lesion.
localization_result = localize_lesion(image)

# Detect the lesion boundary.
boundary_result = detect_lesion_boundary(
    localization_result["lesion_mask"],
    image
)

# Save the boundary image.
cv2.imwrite(
    "lesion_boundary.png",
    boundary_result["boundary_image"]
)

print("Lesion boundary detection completed!")
print("Detected boundaries:", boundary_result["boundary_count"])
print("Boundary image saved as lesion_boundary.png")