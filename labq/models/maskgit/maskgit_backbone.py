"""MaskGIT generator over the grouped binary tokens of the tokenizer.

Adapted from the MaskGIT implementation of TiTok (https://github.com/bytedance/1d-tokenizer).

Copyright (2024) Bytedance Ltd. and/or its affiliates

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Shapes: B images, L tokens, G groups per token, V values per group, H hidden size.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BertConfig, BertModel

from .two_phase_sampler import add_commit_noise, draw_first_tokens, gumbel_like


# ---------------------------------------------------------------------------
# Tokens and groups
# ---------------------------------------------------------------------------

def tokens_to_groups(tokens, num_groups, group_bits):
    """Token ids [B, L] -> group ids [B, L, G]. Group 0 holds the lowest bits."""
    shifts = group_bits * torch.arange(num_groups, device=tokens.device)
    return (tokens.unsqueeze(-1) >> shifts) & (2 ** group_bits - 1)


def groups_to_tokens(groups, group_bits):
    """Group ids [B, L, G] -> token ids [B, L]."""
    shifts = group_bits * torch.arange(groups.shape[-1], device=groups.device)
    return (groups << shifts).sum(dim=-1)


class GroupEmbedding(nn.Module):
    """One table per group; a token is the sum of its groups. A masked token takes the mask embedding in every group."""

    def __init__(self, num_groups, group_size, hidden_size):
        super().__init__()
        # "subvector" means group: existing checkpoints fix this name
        self.subvector_embeddings = nn.ModuleList(nn.Embedding(group_size, hidden_size) for _ in range(num_groups))

    def forward(self, groups, mask, mask_embed):
        embeds = torch.stack([table(groups[..., g]) for g, table in enumerate(self.subvector_embeddings)], dim=-1)
        return torch.where(mask[..., None, None], mask_embed[:, None], embeds).sum(dim=-1)


# ---------------------------------------------------------------------------
# Chained head
# ---------------------------------------------------------------------------

class ChainMLP(nn.Module):
    """Correction f_k(h, e_0, ..., e_{k-1}) of the hidden state, given the earlier groups of the same token."""

    def __init__(self, hidden_size, num_previous, mlp_size):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size * (num_previous + 1))
        self.fc1 = nn.Linear(hidden_size * (num_previous + 1), mlp_size)
        self.fc2 = nn.Linear(mlp_size, hidden_size)

    def forward(self, hidden, previous):
        x = torch.cat([hidden, *previous], dim=-1)
        return self.fc2(F.gelu(self.fc1(self.norm(x))))


class ChainBlock(nn.Module):
    """The same correction from one transformer block over [h, e_0, ..., e_{k-1}], read out at the position of h."""

    def __init__(self, hidden_size, num_previous, mlp_size, num_heads):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError(f"hidden_size {hidden_size} is not divisible by group_chain_heads {num_heads}")
        self.num_heads = num_heads
        self.slot = nn.Parameter(torch.randn(num_previous + 1, hidden_size) * 0.02)
        self.norm = nn.LayerNorm(hidden_size)
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.mlp_norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, mlp_size)
        self.fc_mid = nn.Linear(mlp_size, hidden_size)
        self.out_norm = nn.LayerNorm(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def _split_heads(self, x):
        return x.unflatten(-1, (self.num_heads, -1)).transpose(-2, -3)

    def forward(self, hidden, previous):
        x = torch.stack([hidden, *previous], dim=-2) + self.slot
        normed = self.norm(x)
        query = self._split_heads(self.query(normed[..., :1, :]))
        key = self._split_heads(self.key(normed))
        value = self._split_heads(self.value(normed))
        weights = (query @ key.transpose(-1, -2) / key.shape[-1] ** 0.5).softmax(dim=-1)
        attended = (weights @ value).flatten(-3)

        h = x[..., 0, :] + self.proj(attended)
        h = h + self.fc_mid(F.gelu(self.fc1(self.mlp_norm(h))))
        return self.fc2(self.out_norm(h))


class GroupHead(nn.Module):
    """One classifier per group. With a chain, group k is predicted from h + f_k(h, groups 0..k-1), so a token's
    groups follow p(g_0 | h) p(g_1 | h, g_0) p(g_2 | h, g_0, g_1) instead of being independent."""

    def __init__(self, num_groups, group_size, hidden_size, chain=None, chain_mlp_size=2048, chain_num_heads=12):
        super().__init__()
        self.subvector_heads = nn.ModuleList(
            nn.Linear(hidden_size, group_size, bias=False) for _ in range(num_groups))
        if chain is None:
            self.chain = None
        elif chain == "mlp":
            self.chain = nn.ModuleList(ChainMLP(hidden_size, k, chain_mlp_size) for k in range(1, num_groups))
        elif chain == "block":
            self.chain = nn.ModuleList(
                ChainBlock(hidden_size, k, chain_mlp_size, chain_num_heads) for k in range(1, num_groups))
        else:
            raise ValueError(f"group_chain must be None, 'mlp' or 'block', got {chain!r}")

    def tie_weights(self, embedding):
        for head, table in zip(self.subvector_heads, embedding.subvector_embeddings):
            head.weight = table.weight

    def reset_chain(self):
        """Zero output layers: a new chain starts as the model without one."""
        for correction in self.chain or []:
            nn.init.zeros_(correction.fc2.weight)
            nn.init.zeros_(correction.fc2.bias)

    def group_logits(self, hidden, g, groups):
        """Logits [B, L, V] of group g, given the earlier groups of the token in groups[..., :g].

        Computed in float32 with centred class embeddings. Centring changes no probability, and it removes a large
        offset shared by all classes that rounds away their differences under bf16."""
        with torch.autocast(hidden.device.type, enabled=False):
            hidden = hidden.to(torch.promote_types(hidden.dtype, torch.float32))
            if self.chain is not None and g > 0:
                previous = [F.embedding(groups[..., j], self._centred_classes(j, hidden.dtype)) for j in range(g)]
                hidden = hidden + self.chain[g - 1](hidden, previous)
            return F.linear(hidden, self._centred_classes(g, hidden.dtype))

    def _centred_classes(self, g, dtype):
        weight = self.subvector_heads[g].weight.to(dtype)
        return weight - weight.mean(dim=0, keepdim=True)

    def forward(self, hidden, groups):
        """Logits [B, L, G, V], each group given the true earlier ones."""
        return torch.stack([self.group_logits(hidden, g, groups) for g in range(len(self.subvector_heads))], dim=-2)


# ---------------------------------------------------------------------------
# REPA
# ---------------------------------------------------------------------------

def build_repa_mlp(hidden_size, projector_dim, target_dim):
    """The projector of the official REPA code, with its initialisation."""
    mlp = nn.Sequential(
        nn.Linear(hidden_size, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, projector_dim),
        nn.SiLU(),
        nn.Linear(projector_dim, target_dim),
    )
    for layer in mlp[::2]:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    return mlp


def repa_align_loss(pred, target):
    """Negative cosine similarity [B, L] between the projected hidden states and the teacher features [B, L, C]."""
    if pred.shape != target.shape:
        raise ValueError(f"REPA prediction {tuple(pred.shape)} and target {tuple(target.shape)} differ in shape")
    return -(F.normalize(pred.float(), dim=-1) * F.normalize(target.float(), dim=-1)).sum(dim=-1)


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def guidance_at(progress, scale, decay, power):
    """Guidance scale at `progress` in [0, 1): constant, linear (MUSE) or power-cosine (MDT)."""
    if decay == "constant":
        return scale
    if decay == "linear":
        return scale * progress
    if decay == "power-cosine":
        return 1 + (scale - 1) * (1 - math.cos(math.pi * progress ** power)) / 2
    raise ValueError(f"guidance_decay must be 'constant', 'linear' or 'power-cosine', got {decay!r}")


class ImageBert(nn.Module):
    """BERT encoder over [class, token 1, ..., token L] that predicts the groups of the masked tokens."""

    def __init__(self, num_classes, image_seq_len, bottleneck_dim, num_subvectors, hidden_size, num_hidden_layers,
                 num_attention_heads, intermediate_size, dropout=0.0, attn_drop=0.0,
                 group_chain=None, group_chain_hidden=2048, group_chain_heads=12, freeze_trunk=False,
                 repa_align_depth=0, repa_target_dim=0, repa_projector_dim=2048):
        super().__init__()
        if bottleneck_dim % num_subvectors:
            raise ValueError(f"bottleneck_dim {bottleneck_dim} is not divisible by num_subvectors {num_subvectors}")
        self.num_classes = num_classes
        self.image_seq_len = image_seq_len
        self.bottleneck_dim = bottleneck_dim
        self.num_groups = num_subvectors
        self.group_bits = bottleneck_dim // num_subvectors
        group_size = 2 ** self.group_bits

        config = BertConfig(
            vocab_size=3,  # unused: tokens and classes have their own embeddings
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=attn_drop,
            max_position_embeddings=image_seq_len + 1,
            pad_token_id=None,
            use_cache=False,
            tie_word_embeddings=False,
        )
        config._attn_implementation = "sdpa"

        self.mask_token_embed = nn.Parameter(torch.zeros(hidden_size))
        self.model = BertModel(config, add_pooling_layer=False)
        self.model.embeddings.word_embeddings = None
        self.image_embeddings = GroupEmbedding(self.num_groups, group_size, hidden_size)
        self.condition_embeddings = nn.Embedding(num_classes + 1, hidden_size)  # last row: no class
        self.model.lm_head = GroupHead(
            self.num_groups, group_size, hidden_size, group_chain, group_chain_hidden, group_chain_heads)
        self.model.lm_head.tie_weights(self.image_embeddings)
        self.model.post_init()
        self.model.lm_head.reset_chain()

        self.repa_align_depth = repa_align_depth
        self.repa_projector = None
        if repa_align_depth > 0:
            if repa_align_depth > num_hidden_layers:
                raise ValueError(f"repa_align_depth {repa_align_depth} exceeds num_hidden_layers {num_hidden_layers}")
            self.repa_projector = build_repa_mlp(hidden_size, repa_projector_dim, repa_target_dim)

        self.freeze_trunk = freeze_trunk
        if freeze_trunk:
            if group_chain is None or self.repa_projector is not None:
                raise ValueError("freeze_trunk trains the chain alone: it needs group_chain and no REPA")
            self.requires_grad_(False)
            self.model.lm_head.chain.requires_grad_(True)

    def forward(self, groups, mask, labels, cond_drop_prob=0.0, return_aligned=False):
        """Hidden states [B, L, H] of partly masked tokens. The class is dropped with probability cond_drop_prob.
        return_aligned: also those of the layer aligned by REPA."""
        dropped = torch.rand_like(labels, dtype=torch.float) < cond_drop_prob
        labels = labels.masked_fill(dropped, self.num_classes)
        class_embed = self.condition_embeddings(labels).unsqueeze(1)
        token_embeds = self.image_embeddings(groups, mask, self.mask_token_embed)

        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_trunk):
            output = self.model(inputs_embeds=torch.cat([class_embed, token_embeds], dim=1),
                                output_hidden_states=return_aligned)
        hidden = output.last_hidden_state[:, 1:]
        if not return_aligned:
            return hidden
        return hidden, output.hidden_states[self.repa_align_depth][:, 1:]

    # ---- training ----

    def sample_mask(self, tokens):
        """Mask a random share arccos(u) / (pi / 2), u uniform, of each image's tokens, and at least one."""
        batch, length = tokens.shape
        share = torch.acos(torch.rand(batch, device=tokens.device)) / (math.pi / 2)
        num_masked = (length * share).round().clamp(min=1)
        return torch.rand(batch, length, device=tokens.device).argsort(dim=-1) < num_masked.unsqueeze(-1)

    def training_forward(self, tokens, labels, cond_drop_prob=0.1, repa_target=None):
        """Mask the tokens [B, L] and predict them. Returns the cross-entropy and accuracy of every group [B, L, G],
        the mask [B, L], and the REPA loss [B, L] (None without a target)."""
        groups = tokens_to_groups(tokens, self.num_groups, self.group_bits)
        mask = self.sample_mask(tokens)
        if repa_target is None:
            hidden, repa_loss = self(groups, mask, labels, cond_drop_prob), None
        else:
            hidden, aligned = self(groups, mask, labels, cond_drop_prob, return_aligned=True)
            repa_loss = repa_align_loss(self.repa_projector(aligned), repa_target)

        logits = self.model.lm_head(hidden, groups)
        loss = F.cross_entropy(logits.flatten(0, 2), groups.flatten(), reduction="none").view_as(groups)
        accuracy = (logits.argmax(dim=-1) == groups).float()
        return loss, accuracy, mask, repa_loss

    # ---- sampling ----

    def draw_tokens(self, groups, mask, labels, guidance, noise):
        """Draw every masked token, group by group, from uncond + guidance * (cond - uncond). Noise 1 samples from
        the distribution, 0 takes its maximum. Returns the groups [B, L, G] and each draw's log-probability [B, L]."""
        head = self.model.lm_head
        guided = guidance not in (0, 1)
        hidden = self(groups, mask, labels, cond_drop_prob=0.0)
        hidden_uncond = self(groups, mask, labels, cond_drop_prob=1.0) if guided else None

        drawn, log_probs = groups[..., :0], []
        for g in range(self.num_groups):
            logits = head.group_logits(hidden, g, drawn)
            if guided:
                uncond = head.group_logits(hidden_uncond, g, drawn)
                logits = uncond + (logits - uncond) * guidance
            value = (logits + noise * gumbel_like(logits)).argmax(dim=-1, keepdim=True)
            drawn = torch.cat([drawn, value], dim=-1)
            log_probs.append(logits.log_softmax(dim=-1).gather(-1, value))
        return torch.where(mask.unsqueeze(-1), drawn, groups), torch.cat(log_probs, dim=-1).sum(dim=-1)

    @torch.no_grad()
    def generate(self, labels, num_sample_steps=8, guidance_scale=3.0, guidance_decay="constant",
                 guidance_scale_pow=3.0, randomize_temperature=1.5, temperature_decay="linear",
                 late_frac=None, late_temperature=None,
                 early_tokens=0, early_guidance=1.0, early_guidance_end=None, choice_temperature=0.0):
        """MaskGIT decoding of one image per label. Returns token ids [B, L].

        Every step draws all masked tokens and keeps the most likely ones, so that a share arccos(t) / (pi / 2) stays
        masked, with t = step / num_sample_steps.

        randomize_temperature: noise on the drawn values, falling linearly to 0 or "constant" (temperature_decay);
            late_temperature replaces it once a share late_frac of the tokens is fixed.
        early_tokens: number of first tokens drawn one at a time, with guidance rising from early_guidance to
            early_guidance_end.
        choice_temperature: noise on which tokens are kept, falling linearly to 0."""
        if temperature_decay not in ("linear", "constant"):
            raise ValueError(f"temperature_decay must be 'linear' or 'constant', got {temperature_decay!r}")
        if (late_frac is None) != (late_temperature is None):
            raise ValueError("late_frac and late_temperature must be given together")
        batch, length = labels.shape[0], self.image_seq_len
        groups = torch.zeros(batch, length, self.num_groups, dtype=torch.long, device=labels.device)
        mask = torch.ones(batch, length, dtype=torch.bool, device=labels.device)

        if early_tokens > 0:
            groups, mask = draw_first_tokens(
                self, groups, mask, labels, early_tokens, early_guidance, early_guidance_end)

        for step in range(num_sample_steps):
            t = (step + 1) / num_sample_steps
            num_masked = int(mask[0].sum())
            num_left = int(length * math.acos(t) / (math.pi / 2))
            if num_left >= num_masked:  # already covered by the first tokens
                continue

            guidance = guidance_at(step / num_sample_steps, guidance_scale, guidance_decay, guidance_scale_pow)
            noise = randomize_temperature * (1 - t) if temperature_decay == "linear" else randomize_temperature
            if late_frac is not None and 1 - num_masked / length >= late_frac:
                noise = late_temperature

            groups, score = self.draw_tokens(groups, mask, labels, guidance, noise)
            if choice_temperature > 0:
                score = add_commit_noise(score, choice_temperature * (1 - t))
            least_likely = score.masked_fill(~mask, float("inf")).topk(num_left, largest=False).indices
            mask = torch.zeros_like(mask).scatter(1, least_likely, True)

        return groups_to_tokens(groups, self.group_bits)
