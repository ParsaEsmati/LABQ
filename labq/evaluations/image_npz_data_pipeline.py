"""Reconstruct a folder of images with a tokenizer checkpoint and score the reconstructions.

Images are resized (short side) and center-cropped to the tokenizer's image size, reconstructed, and saved with their
originals as NPZ batches (float32 in [0, 1], [B, H, W, 3]); --evaluate then computes PSNR, SSIM, LPIPS and rFID on them.

    python -m labq.evaluations.image_npz_data_pipeline \
        --checkpoint <ROOT>/<RUN_ID>/tokenizer/models/last.ckpt \
        --data_root <folder of validation images> --evaluate --drop_npz
    -> <ROOT>/<RUN_ID>/results/rfid/tokenizer/<data>_r256_n<N>/last/{summary.txt, metrics.json, sanity_check.png}

A checkpoint outside the run layout needs an explicit --output_dir.
"""
import argparse
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from torchvision.utils import save_image
from tqdm import tqdm

from labq.evaluations.evaluate_metrics import compute_metrics, print_metrics, write_metrics
from labq.models.tokenizers.bittokenizer import load_tokenizer
from labq.utils.run_layout import eval_protocol, labq_root, results_dir, write_eval_record


class ImageDataset(Dataset):
    """Images of a directory tree in sorted order, resized and center-cropped: (float [C, H, W] in 0..255, path)."""

    EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')

    def __init__(self, data_root: str, resolution: Tuple[int, int], max_images: Optional[int] = None):
        self.resolution = resolution
        paths = []
        for ext in self.EXTENSIONS:
            paths += list(Path(data_root).rglob(f'*{ext}'))
            paths += list(Path(data_root).rglob(f'*{ext.upper()}'))
        paths = sorted(set(paths))
        if max_images is not None:
            paths = paths[:max_images]
        self.paths = [str(p) for p in paths]
        print(f"[ImageDataset] {len(self.paths)} images from {data_root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        try:
            img = Image.open(path).convert('RGB')
            t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float()
            H, W = self.resolution
            t = v2.Compose([v2.Resize(H, antialias=True), v2.CenterCrop((H, W))])(t)
            t = torch.clamp(t, 0, 255)
        except Exception as e:
            print(f"[ImageDataset] Error loading {path}: {e}")
            t = torch.zeros(3, *self.resolution)
        return t, path


@torch.no_grad()
def reconstruct(model, x: torch.Tensor) -> torch.Tensor:
    """Images [B, C, H, W] in 0..255 -> reconstructions in [0, 1]."""
    zq, _, _, _, _ = model.encode(model._transform_input(x))
    xhat, _ = model.decode_pointwise(zq)
    return (xhat.clamp(-1, 1) + 1) / 2


def save_batch(originals: torch.Tensor, reconstructions: torch.Tensor,
               paths: List[str], batch_idx: int, output_dir: Path) -> None:
    """Save one batch to original/ and reconstructed/, both as [B, H, W, 3] float32 in [0, 1]."""
    orig_np = (originals.cpu().float() / 255.0).permute(0, 2, 3, 1).numpy()
    rec_np = reconstructions.cpu().permute(0, 2, 3, 1).numpy()
    names = [Path(p).name for p in paths]
    fname = f"batch_{batch_idx:05d}.npz"

    for subdir, arr in (("original", orig_np), ("reconstructed", rec_np)):
        d = output_dir / subdir
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(d / fname), images=arr, paths=names)


@torch.no_grad()
def save_visual_comparison(model, dataloader: DataLoader, output_dir: Path, device: str, n_show: int = 8) -> None:
    """Save a grid of original / reconstruction pairs of the first images."""
    images, _ = next(iter(dataloader))
    images = images[:n_show].to(device)
    xhat = reconstruct(model, images)
    orig = images.float() / 255.0

    pairs = torch.stack([orig.cpu(), xhat.cpu()], dim=1).reshape(-1, *orig.shape[1:])
    output_dir.mkdir(parents=True, exist_ok=True)
    save_image(pairs, str(output_dir / "sanity_check.png"), nrow=2, padding=2)


def run_evaluation(model, dataloader: DataLoader, output_dir: Path, device: str) -> None:
    total = 0
    for batch_idx, (images, paths) in enumerate(tqdm(dataloader, desc="Reconstructing")):
        images = images.to(device)
        xhat = reconstruct(model, images)
        save_batch(images, xhat, list(paths), batch_idx, output_dir)
        total += images.shape[0]
    print(f"Reconstructed {total} images -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Reconstruct images with a tokenizer checkpoint and score them")
    parser.add_argument("--checkpoint",  required=True, help="Tokenizer .ckpt file")
    parser.add_argument("--data_root",   required=True, help="Directory of input images")
    parser.add_argument("--output_dir",  default=None,
                        help="Default: derived from --checkpoint as "
                             "<ROOT>/<RUN>/results/rfid/<stage>/<data>_r<res>_n<N>/<ckpt-stem>/")
    parser.add_argument("--root",        default=None,
                        help="Root of the run layout (default: $LABQ_ROOT)")
    parser.add_argument("--batch_size",  type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_images",  type=int, default=None)
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--evaluate",    action="store_true",
                        help="Compute PSNR / SSIM / LPIPS / rFID after saving the NPZ files")
    parser.add_argument("--skip_sanity", action="store_true",
                        help="Skip saving the visual comparison grid")
    parser.add_argument("--drop_npz",    action="store_true",
                        help="After --evaluate, delete the original/ and reconstructed/ NPZ dumps")
    args = parser.parse_args()

    model = load_tokenizer(args.checkpoint, args.device)
    resolution = model.image_size[0]

    dataset = ImageDataset(args.data_root, model.image_size, args.max_images)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, drop_last=False)

    # Scores are filed under the run that owns the checkpoint, with the protocol (data, resolution, number of
    # images) in the directory name.
    if args.output_dir is None:
        root = Path(args.root) if args.root else labq_root()
        derived = results_dir(root, args.checkpoint, "rfid",
                              eval_protocol(args.data_root, resolution, len(dataset)))
        if derived is None:
            parser.error(f"{args.checkpoint} is outside the run layout ({root}); pass --output_dir")
        args.output_dir = str(derived)
    print(f"Writing to {args.output_dir}")
    output_path = Path(args.output_dir)

    if not args.skip_sanity:
        save_visual_comparison(model, dataloader, output_path, args.device)

    run_evaluation(model, dataloader, output_path, args.device)

    if args.evaluate:
        metrics = compute_metrics(args.output_dir, device=args.device)
        print_metrics(metrics)
        write_metrics(metrics, args.output_dir)
        rec = write_eval_record(args.output_dir, metrics, checkpoint=args.checkpoint, data_root=args.data_root,
                                resolution=resolution, n_images=len(dataset))
        with open(Path(args.output_dir) / "summary.txt", "a") as f:
            f.write(f"checkpoint: {args.checkpoint}\n"
                    f"data: {args.data_root}  resolution: {resolution}  n_images: {len(dataset)}\n"
                    f"provenance: {rec}\n")
        if args.drop_npz:
            for sub in ("original", "reconstructed"):
                shutil.rmtree(Path(args.output_dir) / sub, ignore_errors=True)


if __name__ == "__main__":
    main()
