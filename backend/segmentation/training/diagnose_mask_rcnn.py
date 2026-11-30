import torch
from torch.utils.data import DataLoader
from segmentation.architectures.mask_rcnn import build_mask_rcnn
from segmentation.data.mask_rcnn_dataset import ISICMaskRCNNDataset

device = torch.device("cpu")
checkpoint = "segmentation/training/checkpoints/mask_rcnn_speed_test.pth"

dataset = ISICMaskRCNNDataset(
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1-2_Validation_Input",
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1_Validation_GroundTruth",
    256
)

loader = DataLoader(dataset, batch_size=1, shuffle=False,
                    num_workers=0, collate_fn=lambda batch: tuple(zip(*batch)))

model = build_mask_rcnn(num_classes=2, min_size=256, max_size=256)
saved = torch.load(checkpoint, map_location=device, weights_only=False)
model.load_state_dict(saved["model_state_dict"])
model.eval()

with torch.no_grad():
    for index, (images, targets) in enumerate(loader):
        if index >= 5:
            break

        prediction = model([images[0].to(device)])[0]
        scores = prediction["scores"]
        labels = prediction["labels"]

        print(f"\nImage {index + 1}")
        print("Predictions:", len(scores))
        print("Lesion predictions:", int((labels == 1).sum()))
        print("Top 5 confidence scores:", scores[:5].tolist())
        print("Ground-truth lesion pixels:",
              int(targets[0]["masks"].sum().item()))
