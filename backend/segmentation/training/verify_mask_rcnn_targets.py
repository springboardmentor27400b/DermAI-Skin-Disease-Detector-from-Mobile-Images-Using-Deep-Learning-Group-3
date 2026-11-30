from segmentation.data.mask_rcnn_dataset import ISICMaskRCNNDataset

dataset = ISICMaskRCNNDataset(
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1-2_Training_Input",
    r"C:\DERMAI\ISIC2018\ISIC2018_Task1_Training_GroundTruth",
    256
)

for index in range(5):
    image, target = dataset[index]
    mask = target["masks"]

    print(f"\nImage {index + 1}")
    print("Image shape:", tuple(image.shape))
    print("Mask shape:", tuple(mask.shape))
    print("Bounding box:", target["boxes"].tolist())
    print("Mask pixel count:", int(mask.sum()))
    print("Labels:", target["labels"].tolist())

    if len(mask) > 0:
        ys, xs = (mask[0] > 0).nonzero(as_tuple=True)
        expected = [
            int(xs.min()), int(ys.min()),
            int(xs.max()) + 1, int(ys.max()) + 1
        ]
        print("Bounding box matches mask:", expected == target["boxes"][0].int().tolist())
