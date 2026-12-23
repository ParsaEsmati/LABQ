"""Tokenizer training loss: L1 + LPIPS reconstruction, the quantizer terms, latent alignment, and a hinge GAN."""
import lpips
import torch
import torch.nn as nn
import torch.nn.functional as F

from labq.models.discriminator.dino import DINOv2Discriminator
from labq.models.discriminator.patchgan import PatchGANDiscriminator, weights_init
from labq.models.discriminator.sd3disc import SD3Discriminator
from labq.models.tokenizers.bittokenizer import SD3_VAE


def hinge_d_loss(logits_real, logits_fake):
    loss_real = torch.mean(F.relu(1. - logits_real))
    loss_fake = torch.mean(F.relu(1. + logits_fake))
    return 0.5 * (loss_real + loss_fake)


def hinge_g_loss(logits_fake):
    return -torch.mean(logits_fake)


class VQLPIPSWithDiscriminator(nn.Module):
    """Loss of the tokenizer and its discriminator.

    Generator side: reconstruct_weight * L1 + perceptual_weight * LPIPS
        + commitment_weight * commitment + entropy_sample_weight * H(sample) - entropy_codebook_weight * H(codebook)
        + reg_loss_weight * latent alignment + disc_weight * GAN (from step `disc_start` on).
    `disc_type`: "sd3" (SD3 VAE encoder, the paper's), "patchgan" or "dino".
    `disc_backbone`: the pretrained network of the "sd3" or "dino" discriminator, an SD3 repository as for the
    tokenizer's `vae_model_id` (default: the SD3 VAE) or a DINOv2 model of torch.hub (default: dinov2_vitb14).
    `disc_start` may be a step count or a string such as "20ep" (resolved by the tokenizer).
    """

    def __init__(self, disc_start, disc_type="sd3", disc_weight=1.0,
                 reconstruct_weight=1.0, perceptual_weight=1.0,
                 commitment_weight=1.0, entropy_sample_weight=0.001, entropy_codebook_weight=0.5,
                 reg_loss_weight=1.0,
                 disc_num_layers=3, disc_in_channels=3, disc_ndf=64, disc_backbone=None):
        super().__init__()
        self.commitment_weight = commitment_weight
        self.entropy_sample_weight = entropy_sample_weight
        self.entropy_codebook_weight = entropy_codebook_weight
        self.perceptual_loss = lpips.LPIPS(net="vgg").eval()
        self.reconstruct_weight = reconstruct_weight
        self.perceptual_weight = perceptual_weight
        self.reg_loss_weight = reg_loss_weight

        disc_type = disc_type.lower()
        if disc_type == "patchgan":
            self.discriminator = PatchGANDiscriminator(
                input_nc=disc_in_channels, n_layers=disc_num_layers, ndf=disc_ndf).apply(weights_init)
        elif disc_type == "dino":
            self.discriminator = DINOv2Discriminator(disc_backbone or "dinov2_vitb14")
        elif disc_type == "sd3":
            self.discriminator = SD3Discriminator(disc_backbone or SD3_VAE)
        else:
            raise ValueError(f"Unsupported disc_type {disc_type!r}: use 'sd3', 'patchgan' or 'dino'")
        self.discriminator_iter_start = disc_start
        self.discriminator_weight = disc_weight

    def forward(self, commitment_loss, entropy_tuple, inputs, reconstructions, reg_loss, optimizer_idx,
                global_step, split="train"):
        """inputs and reconstructions in [-1, 1]. optimizer_idx 0: tokenizer loss; 1: discriminator loss."""
        rec_loss = torch.abs(inputs.contiguous() - reconstructions.contiguous())
        if self.perceptual_weight > 0:
            p_loss = self.perceptual_loss(inputs.contiguous(), reconstructions.contiguous())
        else:
            p_loss = torch.zeros_like(rec_loss)
        nll_loss = torch.mean(self.reconstruct_weight * rec_loss + self.perceptual_weight * p_loss)

        per_sample_entropy, codebook_entropy = entropy_tuple
        quant_loss = (self.commitment_weight * commitment_loss
                      + self.entropy_sample_weight * per_sample_entropy
                      - self.entropy_codebook_weight * codebook_entropy)

        gan_active = global_step >= self.discriminator_iter_start

        if optimizer_idx == 0:
            loss = nll_loss + quant_loss + self.reg_loss_weight * reg_loss
            log = {f"{split}/quant_loss": quant_loss.detach().mean(),
                   f"{split}/nll_loss": nll_loss.detach().mean(),
                   f"{split}/rec_loss": rec_loss.detach().mean(),
                   f"{split}/p_loss": p_loss.detach().mean()}
            if gan_active:
                g_loss = hinge_g_loss(self.discriminator(reconstructions.contiguous()))
                loss = (nll_loss + torch.tensor(self.discriminator_weight) * g_loss + quant_loss
                        + self.reg_loss_weight * reg_loss)
                log[f"{split}/g_loss"] = g_loss.detach().mean()
            log[f"{split}/total_loss"] = loss.clone().detach().mean()
            return loss, log

        if not gan_active:    # the discriminator does not train before its start step
            return torch.tensor(0.0, requires_grad=True, device=inputs.device), {
                f"{split}/disc_loss": torch.tensor(0.0),
                f"{split}/logits_real": torch.tensor(0.0),
                f"{split}/logits_fake": torch.tensor(0.0),
            }
        logits_real = self.discriminator(inputs.contiguous().detach())
        logits_fake = self.discriminator(reconstructions.contiguous().detach())
        d_loss = hinge_d_loss(logits_real, logits_fake)
        log = {f"{split}/disc_loss": d_loss.clone().detach().mean(),
               f"{split}/logits_real": logits_real.detach().mean(),
               f"{split}/logits_fake": logits_fake.detach().mean()}
        return d_loss, log
