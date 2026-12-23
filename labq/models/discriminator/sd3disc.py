"""Discriminator built on the SD3 VAE encoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL


class SD3Discriminator(nn.Module):
    """A trainable copy of a pretrained SD3 VAE encoder with a linear head on its pooled features.

    model_id: a Hugging Face repository, or a local copy of one, with the VAE in `vae/`.
    Input: images (B, 3, H, W) in [-1, 1]. Output: one logit per image, (B, 1).
    """

    def __init__(self, model_id):
        super().__init__()
        vae = AutoencoderKL.from_pretrained(model_id, subfolder='vae', torch_dtype=torch.float32)
        self.encoder = vae.encoder
        for p in self.encoder.parameters():
            p.requires_grad = True
        # the encoder ends in a conv to 2 * latent_channels (mean and log-variance)
        self.head = nn.Linear(2 * vae.config.latent_channels, 1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        features = self.encoder(img)
        return self.head(F.adaptive_avg_pool2d(features, 1).flatten(1))
