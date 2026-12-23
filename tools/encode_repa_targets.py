"""
Precompute REPA alignment targets (per-image patch features) from a frozen teacher encoder, laid out like
the token cache so the generator's loader finds an image's target by the same relative path.

The teacher is official REPA's DINOv2 target (Yu et al. 2024, github.com/sihyun-yu/REPA): torch.hub DINOv2 without
its head, pos_embed resampled once to the patch grid with timm's resample_abs_pos_embed (utils.py load_encoders), input
x/255 -> ImageNet mean/std -> bicubic resize to --dino_image_size without antialiasing (train.py
preprocess_raw_image), forward_features()["x_norm_patchtokens"]. 224 px gives 16x16 patches, REPA's 256-px setting;
448 gives 32x32. The per-patch features (B, h, w, C) are resampled to the generator's token grid (`--grid`, default
16x16 = 256 tokens) and saved as (grid^2, C) fp16. Only the precision differs from REPA: true fp32 here (TF32 off),
fp16 autocast in REPA's train.py.

Layout: <output_dir>/<videoid>.pt for every row of the meta CSV, exactly the token cache's layout
(encode_imagenet.py; the loader joins <dir>/<videoid>.pt), with
    {"repa_feat": HalfTensor[grid^2, C], "grid": int, "dim": int, "target": str, "class_idx": int}
The images go through the same CsvImageDataset + collate_images pipeline (short-side resize + center crop,
no flip) as encode_imagenet.py, so a target and its tokens come from the same pixels; both token orders
are row-major over the same grid. <output_dir>/source.json records the teacher and preprocessing; a
resume with different settings, or into a directory of targets without source.json, is refused.

Resumable: existing .pt files are skipped.

Usage (256-px images, 256-token generator):
    python tools/encode_repa_targets.py --dino_model dinov2_vitb14 \\
        --data_dir /path/to/images \\
        --meta_path /path/to/images/imagenet_meta_class.csv \\
        --output_dir /path/to/repa_dinov2_vitb14_r256_g16
    (no --imagenet_root: target paths must equal the CSV videoid, as for the tokens; checked at start)
"""

import argparse
import json
import os
from functools import partial
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from labq.data_pipeline.images import CsvImageDataset, collate_images
from labq.utils.run_layout import provenance

# timm.data IMAGENET_DEFAULT_MEAN / IMAGENET_DEFAULT_STD, which official REPA normalises with.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

# Recorded in source.json; bump it whenever the teacher computation changes.
DINO_PREPROCESS = ("repa-official-v1: x/255 -> ImageNet mean/std -> bicubic (no antialias); DINOv2 pos_embed "
                   "resampled to the patch grid by timm resample_abs_pos_embed; fp32 (TF32 off)")


# ---------------------------------------------------------------------------
# Teacher encoder: clean image (B,3,H,W) float in [0,255] -> (B, h, w, C) features
# ---------------------------------------------------------------------------

def repa_dinov2_preprocess(x: torch.Tensor, image_size: int) -> torch.Tensor:
    """Official REPA preprocess_raw_image(x, 'dinov2-...') (train.py): x/255, normalise with the ImageNet
    mean/std, then bicubic resize to image_size (224 * (resolution // 256) there), no antialiasing.
    x: (B, 3, H, W) float in [0, 255]."""
    mean = torch.tensor(_IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    x = x / 255.
    x = (x - mean) / std
    return F.interpolate(x, image_size, mode="bicubic")


def resample_dinov2_pos_embed(pos_embed: torch.Tensor, grid: int) -> torch.Tensor:
    """Official REPA load_encoders: the DINOv2 pos_embed resampled once to a grid x grid patch grid
    (bicubic, antialiased, class token kept), so the model never interpolates it at run time."""
    import timm
    return timm.layers.pos_embed.resample_abs_pos_embed(pos_embed, [grid, grid])


class DinoTarget:
    name = "dino"

    def __init__(self, model_name: str, device: torch.device, image_size: int = 224):
        if image_size % 14:
            raise ValueError(f"--dino_image_size must be a multiple of the patch size 14 (got {image_size})")
        self.image_size = image_size
        self.grid = image_size // 14                      # 224 -> 16 = REPA's 16 * (256 // 256)
        model = torch.hub.load("facebookresearch/dinov2", model_name, trust_repo=True)
        del model.head
        model.pos_embed.data = resample_dinov2_pos_embed(model.pos_embed.data, self.grid)
        model.head = torch.nn.Identity()
        self.model = model.to(device).eval().requires_grad_(False)
        self.device = device
        self.out_dim = int(model.embed_dim)
        self.settings = {"teacher": f"dino:{model_name}", "preprocess": DINO_PREPROCESS,
                         "dino_image_size": image_size, "native_grid": self.grid}

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        x = repa_dinov2_preprocess(images.to(self.device).float(), self.image_size)
        feat = self.model.forward_features(x)["x_norm_patchtokens"]     # (B, N, C), row-major patches
        return feat.reshape(feat.shape[0], self.grid, self.grid, feat.shape[-1])


# ---------------------------------------------------------------------------
# Grid alignment, layout, provenance
# ---------------------------------------------------------------------------

def to_grid(feat_bhwc: torch.Tensor, grid: int) -> torch.Tensor:
    """Bilinearly resample a (B,h,w,C) feature map to (B,grid,grid,C) (pixel-centre aligned)."""
    B, h, w, C = feat_bhwc.shape
    if h == grid and w == grid:
        return feat_bhwc
    x = feat_bhwc.permute(0, 3, 1, 2)                                  # (B,C,h,w)
    x = F.interpolate(x, size=(grid, grid), mode="bilinear", align_corners=False)
    return x.permute(0, 2, 3, 1)


def target_path(output_dir: Path, rel_path: str) -> Path:
    return output_dir / (rel_path + ".pt")


def check_target_layout(data_dir, meta_path, rel_root) -> None:
    """The generator's loader reads <repa_dir>/<videoid>.pt (as it reads the tokens), so the path derived
    for a sample (relative to rel_root) must equal the meta CSV's videoid exactly (encode_imagenet.py
    applies the same rule to the tokens)."""
    vid0 = str(pd.read_csv(meta_path, nrows=1)["videoid"].iloc[0])
    derived = os.path.relpath(os.path.join(data_dir, vid0), rel_root)
    if derived != vid0:
        raise SystemExit(
            f"[repa] layout mismatch: meta videoid '{vid0}' would be saved as '{derived}.pt', but the loader "
            f"joins repa_dir/<videoid>.pt. Drop --imagenet_root (or set it to --data_dir).")


def check_source(output_dir: Path, settings: dict) -> None:
    """Refuse to resume into targets made with other settings, or of unknown origin."""
    src = output_dir / "source.json"
    if src.exists():
        rec = json.loads(src.read_text())
        diff = {k: (rec.get(k), v) for k, v in settings.items() if rec.get(k) != v}
        if diff:
            raise SystemExit(f"[repa] {output_dir} holds targets made with other settings {diff}; "
                             f"write to a new --output_dir.")
    elif output_dir.is_dir() and next(output_dir.rglob("*.pt"), None) is not None:
        raise SystemExit(f"[repa] {output_dir} already holds targets but no source.json (unknown teacher and "
                         f"preprocessing); write to a new --output_dir.")


def write_source(output_dir: Path, settings: dict, **extra) -> None:
    rec = {**settings, **provenance(**extra)}
    (output_dir / "source.json").write_text(json.dumps(rec, indent=2))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args):
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    # True fp32 teacher features (cuDNN would otherwise run DINOv2's patch-embedding conv in TF32).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output_dir = Path(args.output_dir)
    rel_root = Path(args.imagenet_root) if args.imagenet_root else Path(args.data_dir)
    check_target_layout(args.data_dir, args.meta_path, rel_root)

    target = DinoTarget(args.dino_model, device, image_size=args.dino_image_size)
    # What every target in one directory must share (checked on resume); which images and CSV this
    # encode covered is only recorded (a train and a val CSV may fill the same directory).
    settings = {**target.settings, "grid": args.grid, "resolution": args.resolution}
    check_source(output_dir, settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    info = {"data_dir": str(args.data_dir), "meta_path": str(args.meta_path), "rel_root": str(rel_root)}
    write_source(output_dir, settings, complete=False, **info)
    print(f"[repa] target={target.name}  out_dim={target.out_dim}  grid={args.grid}  -> {output_dir}")

    dataset = CsvImageDataset(args.data_dir, args.meta_path)
    collate = partial(collate_images, size=(args.resolution, args.resolution))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate,
                        pin_memory=True, drop_last=False,
                        persistent_workers=(args.num_workers > 0))

    total = 0
    for batch in tqdm(loader, desc=f"encode {target.name}"):
        images = batch["images"]                                       # (B, C, H, W) float [0, 255]
        rel_paths = [os.path.relpath(p, rel_root) for p in batch["paths"]]
        labels = batch["labels"]

        # Skip a batch only if every file already exists.
        out_paths = [target_path(output_dir, rp) for rp in rel_paths]
        if all(p.exists() for p in out_paths):
            continue

        feat = target(images)                                          # (B, h, w, C)
        feat = to_grid(feat, args.grid)                                # (B, grid, grid, C)
        feat = feat.reshape(feat.shape[0], args.grid * args.grid, feat.shape[-1])

        for i, out in enumerate(out_paths):
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            cls = int(labels[i].item()) if labels is not None else -1
            torch.save({
                "repa_feat": feat[i].to(torch.float16).cpu().clone(),  # (grid^2, C); clone: no batch storage
                "grid": args.grid, "dim": int(feat.shape[-1]),
                "target": target.name, "class_idx": cls,
            }, out)
            total += 1

    write_source(output_dir, settings, complete=True, n_written=total, n_dataset=len(dataset), **info)
    print(f"[repa] done. wrote {total} files to {output_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dino_model", default="dinov2_vitb14")
    p.add_argument("--dino_image_size", type=int, default=224,
                   help="multiple of 14; 224 -> 16x16 patches (REPA at 256 px), 448 -> 32x32 (REPA at 512 px)")
    p.add_argument("--grid", type=int, default=16, help="generator token grid side (16 -> 256 tokens)")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--meta_path", required=True)
    p.add_argument("--imagenet_root", default=None,
                   help="root for relative target paths; must leave them equal to the CSV videoid (checked)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
