"""Lookup-free (sign) quantizer with the entropy terms of LFQ (Yu et al., 2024, arXiv:2310.05737)."""
import einops
import torch
import torch.nn as nn
import torch.nn.functional as F


def entropy_loss(logits, eps=1e-5):
    """Per-sample entropy and entropy of the batch-averaged distribution of unnormalized logits (last dim = codes).

    The MAGVIT-v2 entropy objective, as implemented in FlowMo (github.com/kylesargent/FlowMo).
    """
    temperature = 0.1
    probs = F.softmax(logits / temperature, -1)
    log_probs = F.log_softmax(logits / temperature + eps, -1)

    avg_probs = einops.reduce(probs, "... D -> D", "mean")
    avg_entropy = -torch.sum(avg_probs * torch.log(avg_probs + eps))
    sample_entropy = torch.mean(-torch.sum(probs * log_probs, -1))
    return sample_entropy, avg_entropy


class ViTLookupFreeQuantizer(nn.Module):
    """Binarizes each of the `bottleneck_dim` token features to -1 / +1 with a straight-through gradient.

    The entropy terms are computed per group of `entropy_group_size` bits, so the implicit codebook they sum over
    has 2^entropy_group_size entries instead of 2^bottleneck_dim.
    """

    def __init__(self, bottleneck_dim, entropy_group_size):
        super().__init__()
        if bottleneck_dim > 63:
            raise ValueError(f"a {bottleneck_dim}-bit code does not fit one int64 token id (at most 63 bits)")
        if entropy_group_size >= bottleneck_dim or bottleneck_dim % entropy_group_size != 0:
            raise ValueError(f"entropy_group_size {entropy_group_size} must be smaller than, and divide, "
                             f"bottleneck_dim {bottleneck_dim}")
        self.bottleneck_dim = bottleneck_dim
        self.entropy_group_size = entropy_group_size

        self.register_buffer("powers", 2 ** torch.arange(bottleneck_dim, dtype=torch.long))
        powers_group = 2 ** torch.arange(entropy_group_size, dtype=torch.long)
        self.register_buffer("powers_group", powers_group)

        # every code of one group as a row of -1 / +1, for the entropy terms
        codes = torch.arange(2 ** entropy_group_size)
        bits = ((codes.unsqueeze(1) & powers_group) > 0).float()
        self.register_buffer("group_codebook", bits.mul(2).sub(1).float(), persistent=False)

    def features_to_indices(self, z_q):
        """Codes in {-1, +1} -> one int64 id per token (bit i has weight 2^i)."""
        binary = ((z_q + 1) / 2).to(torch.long)
        return torch.sum(binary * self.powers, dim=-1)

    def forward(self, inputs):
        """inputs: (B, tokens, bottleneck_dim).

        Returns (codes with straight-through gradient, commitment loss, (per-sample entropy, codebook entropy),
        metrics).
        """
        input_shape = inputs.shape
        flat_input = inputs.view(-1, self.bottleneck_dim)

        z_q = torch.sign(flat_input)
        z_q = torch.where(flat_input == 0, 1.0, z_q)
        quantized = (flat_input + (z_q - flat_input).detach()).view(input_shape)

        encoding_indices = self.features_to_indices(z_q)
        unique_tokens = torch.unique(encoding_indices.view(-1)).size(0)

        e_latent_loss = F.mse_loss(quantized.detach(), inputs)

        flat_input_groups = einops.rearrange(flat_input, "bt (g c) -> bt g c", c=self.entropy_group_size)
        logits = 2 * einops.einsum(flat_input_groups, self.group_codebook, "bt g d, v d -> bt g v")
        per_sample_entropy, codebook_entropy = entropy_loss(einops.rearrange(logits, "bt g v -> (bt g) v"))

        all_metrics = {
            "commitment_loss": e_latent_loss.detach(),
            "unique_tokens": unique_tokens,
            "unique_tokens_ratio": unique_tokens / 2 ** self.bottleneck_dim,
            "expected_entropy": per_sample_entropy.detach(),
            "code_entropy": codebook_entropy.detach(),
        }
        return quantized, e_latent_loss, (per_sample_entropy, codebook_entropy), all_metrics
