"""PSNR, SSIM, LPIPS (AlexNet) and FID between the original/ and reconstructed/ NPZ batches written by
image_npz_data_pipeline.py (each `batch_*.npz` holds `images`: [B, H, W, 3] float32 in [0, 1]).

    python -m labq.evaluations.evaluate_metrics --output_dir path/to/output
"""
import argparse
from pathlib import Path

import lpips
import numpy as np
import torch
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.fid import FrechetInceptionDistance
from tqdm import tqdm


def iter_npz_batches(directory: Path):
    """Yield [B, C, H, W] float32 tensors in [0, 1] from the sorted batch_*.npz files."""
    files = sorted(directory.glob("batch_*.npz"))
    if not files:
        raise FileNotFoundError(f"No batch_*.npz files in {directory}")
    for f in files:
        yield torch.from_numpy(np.load(f)['images']).permute(0, 3, 1, 2).float()


def compute_metrics(output_dir: str, lpips_batch_size: int = 32, device: str = "cuda") -> dict:
    """Returns {psnr (dB), ssim, lpips, fid} of reconstructed/ against original/ in `output_dir`."""
    orig_dir = Path(output_dir) / "original"
    recon_dir = Path(output_dir) / "reconstructed"

    # sync_on_compute=False: no cross-process gather, so this can run on one rank of a distributed job
    psnr_m = PeakSignalNoiseRatio(data_range=1.0, sync_on_compute=False).to(device)
    ssim_m = StructuralSimilarityIndexMeasure(data_range=1.0, sync_on_compute=False).to(device)
    fid_m = FrechetInceptionDistance(normalize=True, sync_on_compute=False).to(device)
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    lpips_acc = []

    orig_files = sorted(orig_dir.glob("batch_*.npz"))
    recon_files = sorted(recon_dir.glob("batch_*.npz"))
    if len(orig_files) != len(recon_files):
        raise ValueError(
            f"File count mismatch: {len(orig_files)} original vs {len(recon_files)} reconstructed"
        )

    with torch.no_grad():
        for orig_t, recon_t in tqdm(
            zip(iter_npz_batches(orig_dir), iter_npz_batches(recon_dir)),
            total=len(orig_files), desc="Computing metrics"
        ):
            orig = orig_t.clamp(0, 1).to(device)
            recon = recon_t.clamp(0, 1).to(device)

            psnr_m.update(recon, orig)
            ssim_m.update(recon, orig)
            fid_m.update(orig, real=True)
            fid_m.update(recon, real=False)

            # LPIPS expects [-1, 1]; in sub-batches to bound memory
            for i in range(0, orig.shape[0], lpips_batch_size):
                o = orig[i : i + lpips_batch_size] * 2 - 1
                r = recon[i : i + lpips_batch_size] * 2 - 1
                lpips_acc.append(lpips_fn(o, r).mean().item())

    return {
        "psnr": psnr_m.compute().item(),
        "ssim": ssim_m.compute().item(),
        "lpips": float(np.mean(lpips_acc)),
        "fid": fid_m.compute().item(),
    }


def format_metrics(metrics: dict) -> str:
    return "\n".join([
        "=" * 40,
        "RESULTS",
        "=" * 40,
        f"  PSNR  : {metrics['psnr']:.4f} dB",
        f"  SSIM  : {metrics['ssim']:.4f}",
        f"  LPIPS : {metrics['lpips']:.4f}",
        f"  FID   : {metrics['fid']:.4f}",
        "=" * 40,
    ])


def print_metrics(metrics: dict) -> None:
    print("\n" + format_metrics(metrics))


def write_metrics(metrics: dict, output_dir: str) -> None:
    (Path(output_dir) / "summary.txt").write_text(format_metrics(metrics) + "\n")


def main():
    parser = argparse.ArgumentParser(description="PSNR / SSIM / LPIPS / FID from NPZ reconstruction batches")
    parser.add_argument("--output_dir", required=True,
                        help="Directory with original/ and reconstructed/ subdirs")
    parser.add_argument("--lpips_batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    metrics = compute_metrics(args.output_dir, args.lpips_batch_size, args.device)
    print_metrics(metrics)
    write_metrics(metrics, args.output_dir)


if __name__ == "__main__":
    main()
