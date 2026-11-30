import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationTransformer(nn.Module):
    """
    Lightweight Transformer-based model for binary skin lesion segmentation.

    Returns raw segmentation logits.
    Apply sigmoid to obtain mask probabilities.
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        embed_dim=128,
        num_heads=4,
        depth=4,
        patch_size=16,
    ):
        super().__init__()

        if in_channels < 1 or out_channels < 1:
            raise ValueError("Channel counts must be positive.")

        if embed_dim < 1 or num_heads < 1:
            raise ValueError("Embedding dimension and attention heads must be positive.")

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")

        if depth < 1 or patch_size < 1:
            raise ValueError("depth and patch_size must be positive.")

        self.patch_size = patch_size

        self.patch_embedding = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, embed_dim, 16, 16)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth,
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 64, 2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, 16, 2, stride=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(16, 16, 2, stride=2),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, out_channels, kernel_size=1),
        )

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("Input must have shape (B, C, H, W).")

        if x.shape[-2] < self.patch_size or x.shape[-1] < self.patch_size:
            raise ValueError(
                f"Input height and width must be at least {self.patch_size}."
            )

        original_height, original_width = x.shape[-2:]

        pad_height = (
            self.patch_size - original_height % self.patch_size
        ) % self.patch_size

        pad_width = (
            self.patch_size - original_width % self.patch_size
        ) % self.patch_size

        x = F.pad(x, (0, pad_width, 0, pad_height))

        features = self.patch_embedding(x)

        position = F.interpolate(
            self.position_embedding,
            size=features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        features = features + position

        batch_size, channels, height, width = features.shape

        tokens = features.flatten(2).transpose(1, 2)
        tokens = self.transformer_encoder(tokens)

        features = tokens.transpose(1, 2).reshape(
            batch_size, channels, height, width
        )

        logits = self.decoder(features)

        return logits[:, :, :original_height, :original_width]
