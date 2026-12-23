"""Discriminator built on DINOv2 (baseline of the discriminator comparison)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2Discriminator(nn.Module):
    """A trainable pretrained DINOv2 ViT with a linear head on its CLS token.

    model_name: a DINOv2 model of torch.hub, e.g. dinov2_vitb14.
    Input: images (B, 3, H, W) in [-1, 1]. Output: one logit per image, (B, 1).
    """

    def __init__(self, model_name):
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', model_name)
        self.head = nn.Linear(self.backbone.embed_dim, 1)

        # ImageNet normalisation
        self.register_buffer(
            'mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'std',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        # NOTE we tried DINO disc with frozen and learnable backbone: Both were unstable and barely added gains to rFID.

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = (img + 1.0) / 2.0
        x = (x - self.mean) / self.std

        # resize to the nearest lower multiple of the patch size (14 for DINOv2)
        patch = self.backbone.patch_size
        H = (img.shape[2] // patch) * patch
        W = (img.shape[3] // patch) * patch
        if H != img.shape[2] or W != img.shape[3]:
            x = F.interpolate(x, size=(H, W), mode='bicubic', antialias=True)

        return self.head(self.backbone(x))
