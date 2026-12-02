
from pathlib import Path
import base64

from app.gradcam import generate_gradcam

image_path = Path("test_skin.jpg")

with open(image_path, "rb") as f:
    result = generate_gradcam(f.read())

print("Prediction:", result["predicted_class"])
print("Confidence:", result["confidence"])

with open("gradcam_output.png", "wb") as f:
    f.write(base64.b64decode(result["gradcam_image"]))

print("Grad-CAM image saved successfully!")