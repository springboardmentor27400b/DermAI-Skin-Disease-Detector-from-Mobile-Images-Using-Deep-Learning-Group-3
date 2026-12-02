
from pathlib import Path

import pandas as pd
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import torch.nn as nn

PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_DIR = Path(
    r"C:\Users\Mr.Arasu Kumar.S\OneDrive\Documents\Downloads"
    r"\PAD-UFES-20\images\extracted"
)
SPLIT_DIR = (
    Path.home()
    / "Downloads"
    / "DermAI_Milestone1"
    / "DermAI_Milestone1"
    / "outputs"
    / "splits"
)
OUTPUT_DIR = PROJECT_DIR / "training" / "outputs"
CHECKPOINT = OUTPUT_DIR / "efficientnet_b0_best.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load saved checkpoint
checkpoint = torch.load(
    CHECKPOINT, map_location=DEVICE, weights_only=True
)
classes = checkpoint["classes"]
class_to_idx = checkpoint["class_to_idx"]

# Load test split
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

# Build image lookup
image_map = {}
for path in IMAGE_DIR.rglob("*"):
    if path.is_file() and path.suffix.lower() in {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }:
        if path.name in image_map:
            raise ValueError(f"Duplicate filename: {path.name}")
        image_map[path.name] = path

missing = [
    name for name in test_df["img_id"].astype(str)
    if name not in image_map
]
if missing:
    raise FileNotFoundError(f"Missing test images: {missing[:5]}")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

class TestDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        with Image.open(image_map[str(row["img_id"])]) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            image = transform(img)

        label = class_to_idx[str(row["diagnostic"])]
        return image, label

loader = DataLoader(
    TestDataset(test_df),
    batch_size=16,
    shuffle=False,
    num_workers=0,
)

# Rebuild the same model architecture
model = models.efficientnet_b0(weights=None)
features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(features, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in loader:
        outputs = model(images.to(DEVICE))
        predictions = outputs.argmax(dim=1).cpu().tolist()
        y_pred.extend(predictions)
        y_true.extend(labels.tolist())

# Save individual predictions
predictions_df = test_df.reset_index(drop=True).copy()
predictions_df["actual"] = [
    classes[i] for i in y_true
]
predictions_df["predicted"] = [
    classes[i] for i in y_pred
]
predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv", index=False
)

# Generate real confusion matrix
cm = confusion_matrix(
    y_true, y_pred, labels=list(range(len(classes)))
)
display = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=classes
)
fig, ax = plt.subplots(figsize=(9, 7))
display.plot(ax=ax, cmap="Blues", values_format="d")
ax.set_title("DermAI EfficientNet-B0 - Test Confusion Matrix")
plt.tight_layout()
fig.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=200,
    bbox_inches="tight",
)
plt.close(fig)

print("Test predictions saved.")
print("Confusion matrix saved.")
print("Output folder:", OUTPUT_DIR)
