import torch
from segmentation.architectures.mask_rcnn import build_mask_rcnn
from segmentation.data.mask_rcnn_dataset import ISICMaskRCNNDataset

dataset = ISICMaskRCNNDataset(
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1-2_Validation_Input",
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1_Validation_GroundTruth", 256
)

model = build_mask_rcnn(num_classes=2, min_size=256, max_size=256)
checkpoint = torch.load(
    "segmentation/training/checkpoints/mask_rcnn_speed_test.pth",
    map_location="cpu", weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

with torch.no_grad():
    image, target = dataset[0]
    prediction = model([image])[0]
    true_mask = target["masks"][0].bool()

    print("Actual lesion pixels:", true_mask.sum().item())
    print("Total predictions:", len(prediction["scores"]))

    for i in range(len(prediction["scores"])):
        score = prediction["scores"][i].item()
        print(f"\nPrediction {i + 1} | Confidence: {score:.4f}")

        for threshold in [0.3, 0.5, 0.7]:
            pred_mask = prediction["masks"][i, 0] >= threshold
            intersection = (pred_mask & true_mask).sum().item()
            pred_area = pred_mask.sum().item()
            true_area = true_mask.sum().item()
            union = pred_area + true_area - intersection

            dice = (2 * intersection) / max(pred_area + true_area, 1)
            iou = intersection / max(union, 1)

            print(
                f"  Mask threshold {threshold}: "
                f"Pixels={pred_area}, "
                f"Intersection={intersection}, "
                f"Dice={dice:.4f}, IoU={iou:.4f}"
            )
