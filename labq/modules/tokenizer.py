"""The small ViT used on both sides of the quantizer: pre-norm transformer blocks with rotary position embeddings."""
from dataclasses import dataclass
from typing import List

import torch
from einops import rearrange
from torch import Tensor, nn


def rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    """Rotation matrices of the rotary embedding for one position axis."""
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack(
        [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)],
        dim=-1,
    )
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor):
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


def attention(q: Tensor, k: Tensor, v: Tensor, pe: Tensor) -> Tensor:
    q, k = apply_rope(q, k, pe)
    x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return rearrange(x, "B H L D -> B L (H D)")


class EmbedND(nn.Module):
    """Rotary embedding of multi-axis position ids, one block of dimensions per axis."""

    def __init__(self, dim: int, theta: int, axes_dim):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: Tensor) -> Tensor:
        n_axes = ids.shape[-1]
        emb = torch.cat(
            [rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(n_axes)],
            dim=-3,
        )
        return emb.unsqueeze(1)


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor):
        x_dtype = x.dtype
        x = x.float()
        rrms = torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + 1e-6)
        return (x * rrms).to(dtype=x_dtype) * self.scale


class QKNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor):
        q = self.query_norm(q)
        k = self.key_norm(k)
        return q.to(v), k.to(v)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm = QKNorm(head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, pe: Tensor) -> Tensor:
        q, k, v = rearrange(self.qkv(x), "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)
        return self.proj(attention(q, k, v, pe=pe))


class SingleStreamBlock(nn.Module):
    """Pre-norm transformer block: self-attention with rotary positions, then an MLP."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float, qkv_bias: bool = False):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.img_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_attn = SelfAttention(dim=hidden_size, num_heads=num_heads, qkv_bias=qkv_bias)
        self.img_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.img_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=True),
        )

    def forward(self, img: Tensor, pe: Tensor):
        img = img + self.img_attn(self.img_norm1(img), pe)
        return img + self.img_mlp(self.img_norm2(img))


class LastLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(self.norm_final(x))


@dataclass
class FluxParams:
    in_channels: int
    out_channels: int
    patch_size: int
    hidden_size: int
    mlp_ratio: float
    num_heads: int
    depth: int
    axes_dim: List[int]
    theta: int
    qkv_bias: bool


DIT_ZOO = dict(
    dit_xl_4=dict(hidden_size=1152, mlp_ratio=4.0, num_heads=16, axes_dim=[8, 28, 28], theta=10_000, qkv_bias=True),
    dit_l_4=dict(hidden_size=1024, mlp_ratio=4.0, num_heads=16, axes_dim=[8, 28, 28], theta=10_000, qkv_bias=True),
    dit_b_4=dict(hidden_size=768, mlp_ratio=4.0, num_heads=12, axes_dim=[8, 28, 28], theta=10_000, qkv_bias=True),
    dit_s_4=dict(hidden_size=384, mlp_ratio=4.0, num_heads=6, axes_dim=[8, 28, 28], theta=10_000, qkv_bias=True),
)


class Flux(nn.Module):
    """ViT over the patches of a (B, C, H, W) feature map.

    `name="encoder"` returns the tokens (B, HW / p^2, out_channels); `name="decoder"` folds them back into a map
    (B, out_channels, H, W).
    """

    def __init__(self, params: FluxParams, name=""):
        super().__init__()
        self.name = name
        self.params = params
        self.in_channels = params.in_channels
        self.patch_size = params.patch_size
        self.out_channels = params.out_channels

        if params.hidden_size % params.num_heads != 0:
            raise ValueError(
                f"Hidden size {params.hidden_size} must be divisible by num_heads {params.num_heads}"
            )
        pe_dim = params.hidden_size // params.num_heads
        if sum(params.axes_dim) != pe_dim:
            raise ValueError(f"Got {params.axes_dim} but expected positional dim {pe_dim}")

        self.hidden_size = params.hidden_size
        self.num_heads = params.num_heads
        self.pe_embedder = EmbedND(dim=pe_dim, theta=params.theta, axes_dim=params.axes_dim)
        self.img_in = nn.Linear(self.in_channels * self.patch_size * self.patch_size, self.hidden_size, bias=True)
        self.blocks = nn.ModuleList([
            SingleStreamBlock(self.hidden_size, self.num_heads, mlp_ratio=params.mlp_ratio, qkv_bias=params.qkv_bias)
            for _ in range(params.depth)
        ])
        self.final_layer_img = LastLayer(self.hidden_size, self.out_channels)

    def forward(self, img: Tensor, img_ids: Tensor) -> Tensor:
        b, c, h, w = img.shape
        img = rearrange(img, "b c (gh ph) (gw pw) -> b (gh gw) (ph pw c)", ph=self.patch_size, pw=self.patch_size)
        img = self.img_in(img)

        pe = self.pe_embedder(img_ids)
        for block in self.blocks:
            img = block(img, pe)
        img = self.final_layer_img(img)

        if self.name == "decoder":
            img = rearrange(
                img,
                "b (gh gw) (ph pw c) -> b c (gh ph) (gw pw)",
                ph=self.patch_size,
                pw=self.patch_size,
                gh=h // self.patch_size,
                gw=w // self.patch_size,
            )
        return img
