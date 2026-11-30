import torch
from torch.utils.data import DataLoader
from segmentation.architectures.mask_rcnn import build_mask_rcnn
from segmentation.data.mask_rcnn_dataset import ISICMaskRCNNDataset

device = torch.device("cpu")
path = "segmentation/training/checkpoints/mask_rcnn_speed_test.pth"

dataset = ISICMaskRCNNDataset(
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1-2_Validation_Input",
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1_Validation_GroundTruth", 256
)
loader = DataLoader(dataset, batch_size=1, shuffle=False,
                    num_workers=0, collate_fn=lambda b: tuple(zip(*b)))

model = build_mask_rcnn(num_classes=2, min_size=256, max_size=256)
saved = torch.load(path, map_location=device, weights_only=False)
model.load_state_dict(saved["model_state_dict"])
model.eval()

thresholds = [0.1, 0.2, 0.3, 0.5]
results = {t: [0.0, 0.0] for t in thresholds}

with torch.no_grad():
    for index, (images, targets) in enumerate(loader):
        if index >= 5:
            break

        prediction = model([images[0]])[0]
        true_mask = targets[0]["masks"].any(dim=0).bool()

        for t in thresholds:
            selected = (prediction["labels"] == 1) & (prediction["scores"] >= t)

            if selected.any():
                pred_mask = (prediction["masks"][selected, 0] >= 0.5).any(dim=0)
            else:
                pred_mask = torch.zeros_like(true_mask)

            intersection = (pred_mask & true_mask).sum().item()
            pred_area = pred_mask.sum().item()
            true_area = true_mask.sum().item()
            union = pred_area + true_area - intersection

            results[t][0] += (2 * intersection + 1e-6) / (pred_area + true_area + 1e-6)
            results[t][1] += (intersection + 1e-6) / (union + 1e-6)

for t, values in results.items():
    print(f"Threshold {t:.1f} | Dice {values[0]/5:.4f} | IoU {values[1]/5:.4f}")
