from torchvision.models import ResNet50_Weights
from torchvision.models.detection import maskrcnn_resnet50_fpn


def build_mask_rcnn(num_classes=2, min_size=256, max_size=512):
    """
    Build Mask R-CNN for skin lesion instance segmentation.

    Classes:
        0 = Background
        1 = Lesion
    """

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")

    if min_size < 1 or max_size < min_size:
        raise ValueError("Invalid image resizing dimensions.")

    model = maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=ResNet50_Weights.DEFAULT,
        num_classes=num_classes,
        min_size=min_size,
        max_size=max_size,
    )

    return model
