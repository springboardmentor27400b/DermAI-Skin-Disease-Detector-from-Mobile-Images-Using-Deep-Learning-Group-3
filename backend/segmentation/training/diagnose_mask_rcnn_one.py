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

model.roi_heads.detections_per_img = 20
model.rpn._pre_nms_top_n["testing"] = 100
model.rpn._post_nms_top_n["testing"] = 50
model.eval()

with torch.no_grad():
    prediction = model([dataset[0][0]])[0]

print("Total predictions:", len(prediction["scores"]))
print("Top 10 scores:", prediction["scores"][:10].tolist())
print("Lesion predictions:", int((prediction["labels"] == 1).sum()))
