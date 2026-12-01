
import cv2

from lesion_localization import localize_lesion
from lesion_mask import generate_lesion_mask
from background_separation import separate_lesion_background

image_path = r"C:\Users\Dell\Desktop\Derm  AI\dataset\images\imgs_part_1\PAT_100_393_595.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(
        f"Could not find the dataset image: {image_path}"
    )

image = cv2.resize(image, (512, 512))

localization_result = localize_lesion(image)

final_mask = generate_lesion_mask(
    localization_result["lesion_mask"]
)

separated_image = separate_lesion_background(
    image,
    final_mask
)

cv2.imwrite("background_separation_mask.png", final_mask)
cv2.imwrite("separated_lesion.png", separated_image)

print("Background separation test completed!")
print("Mask saved as background_separation_mask.png")
print("Separated image saved as separated_lesion.png")
