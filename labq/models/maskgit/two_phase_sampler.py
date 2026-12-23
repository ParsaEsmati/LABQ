"""Our two additions to the MaskGIT sampler, called by ImageBert.generate."""

import torch


def draw_first_tokens(model, groups, mask, labels, count, guidance, guidance_end=None):
    """Phase 1: fix `count` tokens one at a time, at random positions, each drawn given all the earlier ones.
    The guidance scale rises linearly from `guidance` to `guidance_end`."""
    guidance_end = guidance if guidance_end is None else guidance_end
    order = torch.rand(mask.shape).argsort(dim=-1).to(mask.device)
    for i in range(count):
        scale = guidance + (guidance_end - guidance) * i / max(count - 1, 1)
        groups, _ = model.draw_tokens(groups, mask, labels, scale, noise=1.0)
        mask = mask.scatter(1, order[:, i:i + 1], False)
    return groups, mask


def add_commit_noise(score, strength):
    """Phase 2: randomise which tokens are kept, score + strength * Gumbel."""
    return score + strength * gumbel_like(score)


def gumbel_like(x):
    u = torch.zeros_like(x).uniform_(0, 1).clamp(min=1e-20)
    return -torch.log((-torch.log(u)).clamp(min=1e-20))
