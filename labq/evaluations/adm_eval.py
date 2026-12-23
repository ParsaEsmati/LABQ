"""ADM evaluation of class-conditional ImageNet samples: FID, sFID, Inception Score, Precision and Recall, computed the way
openai/guided-diffusion's evaluations/evaluator.py computes them (the evaluator behind the published ImageNet gFIDs of
ADM, DiT, MaskGIT/TiTok, MaskBit, REPA, ...), in PyTorch.

Reference: ADM's reference batch for the resolution; for ImageNet 256 that is VIRTUAL_imagenet256_labeled.npz. It
stores the pool3 statistics of the whole training set (mu, sigma) and 10,000 training images (arr_0) for
Precision/Recall. Samples: every generated image (50 per class = 50,000 for FID-50K).

The port, piece by piece:
  Inception  torch-fidelity's 'inception-v3-compat': the TF Inception-v3 graph that ADM loads
             (classify_image_graph_def.pb, 2015-12-05), converted to PyTorch, with the graph's own input handling:
             uint8 RGB, TF1 bilinear resize to 299 x 299, then (x - 128) / 128. Feature '2048' = ADM's pool_3.
             'logits_unbiased' = pool3 @ W without the bias = the input of ADM's Inception Score softmax
             (softmax/logits/MatMul). TF32 is off while it runs.
  FID        Evaluator.read_statistics + FIDStatistics.frechet_distance. The reference side is the batch's STORED
             mu/sigma. They are never re-estimated from the 10k arr_0 images, which would add sampling noise to the
             FID. The sample side is the mean and covariance of the samples' pool3 features.
  IS         Evaluator.compute_inception_score: softmax over the 1008 unbiased logits, consecutive splits of 5000 in
             sample order (no shuffling), mean of exp(KL) over the splits.
  P / R      ManifoldEstimator (k = 3) + DistanceBlock. A point's radius is its squared distance to its 3rd nearest
             neighbour, within the reference's 10k arr_0 images or within the samples. Precision = share of samples
             inside the reference manifold; recall = share of reference images inside the sample manifold. Distances
             are float16, with DistanceBlock's float32 fallback.
  sFID       Evaluator.read_activations / _create_feature_graph: the graph's mixed_6/conv:0 tensor (the ReLU output of
             the 1x1 branch of block mixed_6, [N, 17, 17, 192]), first 7 channels, flattened in the graph's NHWC order
             to 2023 features; Frechet distance to the reference's STORED mu_s/sigma_s. In torch-fidelity's module
             names mixed_6 is Mixed_6d and that branch is Mixed_6d.branch1x1 (NCHW), read with a forward hook during
             the same pass that gives pool3. Skipped when the reference stores no mu_s/sigma_s.

Usage (the same two arguments as evaluator.py). SAMPLES is an ADM-style .npz (arr_0 = uint8 [N, H, W, 3]) or a
directory of images:
    python -m labq.evaluations.adm_eval VIRTUAL_imagenet256_labeled.npz SAMPLES
"""

import argparse
import contextlib
import json
import math
import os
import re
import warnings
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy import linalg

# Default reference batch of evaluate_generation.py: the path in the environment variable ADM_REFERENCE, if set.
ADM_REFERENCE = os.environ.get("ADM_REFERENCE")
IS_SPLIT_SIZE = 5000  # Evaluator.compute_inception_score(split_size=5000)
PR_K = 3  # ManifoldEstimator(nhood_sizes=(3,))
PR_BATCH = 10000  # ManifoldEstimator(row_batch_size=10000, col_batch_size=10000)
EVALUATOR = ("ADM evaluator.py (openai/guided-diffusion) ported to PyTorch, labq/evaluations/adm_eval.py: "
             "torch-fidelity inception-v3-compat with TF32 off; FID vs the reference's stored mu/sigma; IS over "
             "splits of 5000 in sample order; P/R k=3 vs the reference's arr_0 with fp16 distances; sFID from "
             "mixed_6/conv[..., :7] (Mixed_6d.branch1x1) vs the reference's stored mu_s/sigma_s")
SFID_CHANNELS = 7  # evaluator._create_feature_graph: spatial = spatial[..., :7]
_IMG_EXTS = {".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"}
# evaluate_generation.py's file names. They are scored sample-major (sample 0 of every class, then sample 1, ...),
# so each 5000-image IS split holds 5 images of every class. TiTok's ADM .npz has this order
# (classes = list(range(1000)) * 50); class-major order would put only 100 classes in a split and lower the IS.
_GEN_NAME = re.compile(r"class(\d+)_sample(\d+)\.png$")


# ---------------------------------------------------------------------------------------------------------------------
# ADM .npz files (evaluator.open_npz_array / StreamingNpzArrayReader / read_statistics)
# ---------------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def _npz_member(path, name):
    with open(path, "rb") as f, zipfile.ZipFile(f, "r") as zf:
        if f"{name}.npy" not in zf.namelist():
            raise ValueError(f"missing {name} in {path} (has {[n[:-4] for n in zf.namelist()]})")
        with zf.open(f"{name}.npy", "r") as arr_f:
            version = np.lib.format.read_magic(arr_f)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(arr_f)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(arr_f)
            else:
                raise ValueError(f"{path}: {name}.npy has unsupported format version {version}")
            if fortran or dtype.hasobject:
                raise ValueError(f"{path}: {name}.npy is Fortran-ordered or holds objects")
            yield arr_f, tuple(shape), dtype


def npz_shape(path, name="arr_0"):
    """(shape, dtype) of one array of an .npz, read from its header only."""
    with _npz_member(path, name) as (_, shape, dtype):
        return shape, dtype


def npz_batches(path, batch_size, name="arr_0"):
    """Consecutive batches of one array of an .npz, streamed (StreamingNpzArrayReader.read_batches)."""
    with _npz_member(path, name) as (arr_f, shape, dtype):
        item_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        for start in range(0, shape[0], batch_size):
            n = min(batch_size, shape[0] - start)
            data = bytearray()
            while len(data) < n * item_bytes:  # evaluator._read_bytes
                chunk = arr_f.read(n * item_bytes - len(data))
                if not chunk:
                    raise ValueError(f"{path}: {name}.npy ends inside item {start + len(data) // item_bytes}")
                data += chunk
            yield np.frombuffer(bytes(data), dtype=dtype).reshape(n, *shape[1:])


def reference_stats(path):
    """Evaluator.read_statistics on an ADM reference batch: its stored pool3 mu and sigma."""
    with np.load(path) as z:
        if "mu" not in z.files or "sigma" not in z.files:
            raise ValueError(f"{path} stores no mu/sigma, so it is not an ADM reference batch")
        return z["mu"], z["sigma"]


def reference_stats_spatial(path):
    """Evaluator.read_statistics, spatial half: the reference batch's stored statistics (mu_s, sigma_s) of the
    mixed_6/conv[..., :7] features, or None when the batch stores none (then no sFID)."""
    with np.load(path) as z:
        if "mu_s" not in z.files or "sigma_s" not in z.files:
            return None
        return z["mu_s"], z["sigma_s"]


# ---------------------------------------------------------------------------------------------------------------------
# Inception features
# ---------------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def exact_fp32():
    """Full fp32 matmuls and convolutions inside the block (no TF32, no reduced-precision fp16 reductions)."""
    mm = torch.backends.cuda.matmul
    saved = (mm.allow_tf32, torch.backends.cudnn.allow_tf32, mm.allow_fp16_reduced_precision_reduction)
    mm.allow_tf32, torch.backends.cudnn.allow_tf32, mm.allow_fp16_reduced_precision_reduction = False, False, False
    try:
        yield
    finally:
        mm.allow_tf32, torch.backends.cudnn.allow_tf32, mm.allow_fp16_reduced_precision_reduction = saved


def build_inception(device, weights_path=None):
    """torch-fidelity's ADM-compatible Inception-v3, returning (pool3 [N, 2048], unbiased logits [N, 1008])."""
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    fe = FeatureExtractorInceptionV3("inception-v3-compat", ["2048", "logits_unbiased"],
                                     feature_extractor_weights_path=weights_path)
    return fe.to(device).eval()


def spatial_module(fe):
    """The extractor module whose output is the TF graph's mixed_6/conv:0 (sFID features), or None if `fe` has none.
    The graph's blocks mixed, mixed_1, ..., mixed_10 are torch-fidelity's Mixed_5b, 5c, 5d, 6a, 6b, 6c, 6d, 6e, 7a,
    7b, 7c, so mixed_6 is Mixed_6d; its tower-less 'conv' is the 1x1 branch (conv + batch norm + ReLU, 192 maps)."""
    return getattr(getattr(fe, "Mixed_6d", None), "branch1x1", None)


@torch.no_grad()
def inception_features(fe, batches, device, nhwc, total=None, desc="inception", spatial=False):
    """uint8 RGB batches ([N, H, W, 3] if nhwc, else [N, 3, H, W]) -> (pool3, unbiased logits) as float32 arrays;
    with spatial=True also the sFID features [N, 17 * 17 * 7] (mixed_6/conv[..., :7] in the graph's NHWC order)."""
    from tqdm import tqdm

    pools, logits, spatials, handle = [], [], [], None
    if spatial:
        module = spatial_module(fe)
        if module is None:
            raise ValueError("this feature extractor has no Mixed_6d.branch1x1, so it gives no sFID features")

        def keep(_module, _inputs, out):  # NCHW [N, 192, 17, 17] -> NHWC [N, 17, 17, 7] -> [N, 2023]
            spatials.append(out[:, :SFID_CHANNELS].permute(0, 2, 3, 1).reshape(out.shape[0], -1).float().cpu())

        handle = module.register_forward_hook(keep)
    try:
        with exact_fp32():
            for batch in tqdm(batches, total=total, desc=desc, unit="batch"):
                x = torch.from_numpy(np.array(batch)) if isinstance(batch, np.ndarray) else batch
                if nhwc:
                    x = x.permute(0, 3, 1, 2)
                if x.dtype != torch.uint8 or x.dim() != 4 or x.shape[1] != 3:
                    raise ValueError(f"expected uint8 RGB images, got {tuple(x.shape)} {x.dtype}")
                pool, logit = fe(x.contiguous().to(device))
                pools.append(pool.float().cpu())
                logits.append(logit.float().cpu())
    finally:
        if handle is not None:
            handle.remove()
    out = (torch.cat(pools).numpy(), torch.cat(logits).numpy())
    return out + (torch.cat(spatials).numpy(),) if spatial else out


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------

def statistics(acts):
    """Evaluator.compute_statistics."""
    return np.mean(acts, axis=0), np.cov(acts, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """FIDStatistics.frechet_distance, line for line."""
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    assert mu1.shape == mu2.shape, f"mean vectors have different lengths: {mu1.shape}, {mu2.shape}"
    assert sigma1.shape == sigma2.shape, f"covariances have different dimensions: {sigma1.shape}, {sigma2.shape}"
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)  # product might be almost singular
    if not np.isfinite(covmean).all():
        warnings.warn(f"fid calculation produces singular product; adding {eps} to diagonal of cov estimates")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):  # numerical error might give a slight imaginary component
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"Imaginary component {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def inception_score(logits, split_size=IS_SPLIT_SIZE):
    """Evaluator.compute_inception_score, given the unbiased logits (ADM: softmax(pool3 @ W) in float32)."""
    preds = torch.softmax(torch.from_numpy(np.asarray(logits, dtype=np.float32)), dim=1).numpy()
    scores = []
    for i in range(0, len(preds), split_size):
        part = preds[i: i + split_size]
        kl = part * (np.log(part) - np.log(np.expand_dims(np.mean(part, 0), 0)))
        kl = np.mean(np.sum(kl, 1))
        scores.append(np.exp(kl))
    return float(np.mean(scores))


def _sq_dists(u, v):
    """evaluator._batch_pairwise_distances: max(|u|^2 - 2 u.v + |v|^2, 0)."""
    norm_u = torch.sum(torch.square(u), 1).reshape(-1, 1)
    norm_v = torch.sum(torch.square(v), 1).reshape(1, -1)
    return torch.clamp(norm_u - 2 * torch.matmul(u, v.T) + norm_v, min=0.0)


def pairwise_distances(u, v, half=True):
    """DistanceBlock.distance_block: squared distances in float16, recomputed in float32 if any is not finite."""
    if half:
        d = _sq_dists(u.half(), v.half())
        if torch.isfinite(d).all():
            return d.float()
    return _sq_dists(u.float(), v.float())


@torch.no_grad()
def manifold_radii(feats, k=PR_K, batch_size=PR_BATCH, half=True):
    """ManifoldEstimator.manifold_radii: each point's squared distance to its k-th nearest neighbour in the same set.
    The point itself is the 0th, so this is the (k+1)-th smallest distance (ADM: np.partition(seq 0..k)[:, k])."""
    n = feats.shape[0]
    radii = torch.empty(n, dtype=torch.float32, device=feats.device)
    for b1 in range(0, n, batch_size):
        rows = feats[b1: b1 + batch_size]
        d = torch.cat([pairwise_distances(rows, feats[b2: b2 + batch_size], half) for b2 in range(0, n, batch_size)],
                      dim=1)
        radii[b1: b1 + batch_size] = torch.kthvalue(d, k + 1, dim=1).values
    return radii


@torch.no_grad()
def precision_recall(ref, ref_radii, samples, sample_radii, batch_size=PR_BATCH, half=True):
    """ManifoldEstimator.evaluate_pr with DistanceBlock.less_thans -> (precision, recall)."""
    ref_in = torch.zeros(len(ref), dtype=torch.bool, device=ref.device)
    sample_in = torch.zeros(len(samples), dtype=torch.bool, device=ref.device)
    for b1 in range(0, len(ref), batch_size):
        r, r_radii = ref[b1: b1 + batch_size], ref_radii[b1: b1 + batch_size]
        for b2 in range(0, len(samples), batch_size):
            s, s_radii = samples[b2: b2 + batch_size], sample_radii[b2: b2 + batch_size]
            d = pairwise_distances(r, s, half)
            ref_in[b1: b1 + len(r)] |= (d <= s_radii[None, :]).any(dim=1)  # _batch_1_in: inside a sample's ball
            sample_in[b2: b2 + len(s)] |= (d <= r_radii[:, None]).any(dim=0)  # _batch_2_in: inside a reference ball
    return sample_in.double().mean().item(), ref_in.double().mean().item()


def adm_metrics(sample_pool, sample_logits, ref_path, ref_pool, device="cpu", half=True, pr_batch_size=PR_BATCH,
                split_size=IS_SPLIT_SIZE, sample_spatial=None):
    """FID, Inception Score, Precision and Recall from Inception outputs (evaluator.main's evaluations), and sFID
    when the samples' spatial features are given (sample_stats_spatial.frechet_distance(ref_stats_spatial))."""
    mu_r, sigma_r = reference_stats(ref_path)
    mu_s, sigma_s = statistics(sample_pool)
    with exact_fp32():
        ref = torch.from_numpy(np.asarray(ref_pool, dtype=np.float32)).to(device)
        smp = torch.from_numpy(np.asarray(sample_pool, dtype=np.float32)).to(device)
        precision, recall = precision_recall(ref, manifold_radii(ref, batch_size=pr_batch_size, half=half),
                                             smp, manifold_radii(smp, batch_size=pr_batch_size, half=half),
                                             batch_size=pr_batch_size, half=half)
    metrics = {
        "inception_score": inception_score(sample_logits, split_size),
        "fid": frechet_distance(mu_s, sigma_s, mu_r, sigma_r),
        "precision": precision,
        "recall": recall,
    }
    if sample_spatial is not None:
        ref_spatial = reference_stats_spatial(ref_path)
        if ref_spatial is None:
            raise ValueError(f"{ref_path} stores no mu_s/sigma_s, so there is no reference for sFID")
        mu_sp, sigma_sp = statistics(sample_spatial)
        if mu_sp.shape != ref_spatial[0].shape:
            raise ValueError(f"the samples' spatial features have {mu_sp.shape[0]} dimensions, the reference's "
                             f"{ref_spatial[0].shape[0]}")
        metrics["sfid"] = frechet_distance(mu_sp, sigma_sp, *ref_spatial)
    return metrics


# ---------------------------------------------------------------------------------------------------------------------
# Samples on disk
# ---------------------------------------------------------------------------------------------------------------------

def ordered_images(directory):
    """Image files under `directory`, sample-major if they carry evaluate_generation.py's names, else sorted by path."""
    paths = [p for p in Path(directory).rglob("*") if p.suffix in _IMG_EXTS]
    if not paths:
        raise FileNotFoundError(f"no images under {directory}")
    matches = [_GEN_NAME.search(p.name) for p in paths]
    if all(matches):
        keys = [(int(m.group(2)), int(m.group(1)), str(p)) for m, p in zip(matches, paths)]
        return [Path(k[2]) for k in sorted(keys)], "sample-major (class*_sample* names)"
    return sorted(paths), "sorted file paths"


class _ImageFiles(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.paths[i]) as im:
            return torch.from_numpy(np.array(im.convert("RGB"), dtype=np.uint8)).permute(2, 0, 1)


def evaluate(samples, ref_path, device="cuda:0", batch_size=250, num_workers=8, half=True, fe=None,
             split_size=IS_SPLIT_SIZE):
    """ADM metrics of `samples` (an .npz with arr_0, or a directory of images) against the reference batch."""
    device = torch.device(device)
    ref_shape, _ = npz_shape(ref_path)
    if str(samples).endswith(".npz"):
        shape, _ = npz_shape(samples)
        n, hw, order, nhwc = shape[0], tuple(shape[1:3]), "npz order", True
        batches = npz_batches(samples, batch_size)
    else:
        paths, order = ordered_images(samples)
        first = _ImageFiles(paths[:1])[0]
        n, hw, nhwc = len(paths), tuple(first.shape[1:]), False
        batches = torch.utils.data.DataLoader(_ImageFiles(paths), batch_size=batch_size, shuffle=False,
                                              num_workers=num_workers)
    if hw != tuple(ref_shape[1:3]):
        raise ValueError(f"the samples are {hw[0]} x {hw[1]} but {ref_path} holds {ref_shape[1]} x {ref_shape[2]} "
                         f"images: score against the ADM reference batch of the samples' resolution")
    fe = fe if fe is not None else build_inception(device)
    with np.load(ref_path) as z:
        want_spatial = "mu_s" in z.files and "sigma_s" in z.files and spatial_module(fe) is not None
    feats = inception_features(fe, batches, device, nhwc, math.ceil(n / batch_size), "samples", spatial=want_spatial)
    pool, logits, spatial = feats[0], feats[1], (feats[2] if want_spatial else None)
    ref_pool, _ = inception_features(fe, npz_batches(ref_path, batch_size), device, True,
                                     math.ceil(ref_shape[0] / batch_size), "reference arr_0")
    metrics = adm_metrics(pool, logits, ref_path, ref_pool, device, half=half, split_size=split_size,
                          sample_spatial=spatial)
    metrics.update(num_samples=int(n), num_reference_images=int(ref_shape[0]), image_size=int(hw[0]),
                   reference=str(ref_path), reference_stats="stored mu/sigma (ADM: whole training set)",
                   sample_order=order, evaluator=EVALUATOR)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="ADM FID / sFID / Inception Score / Precision / Recall (see module doc)")
    parser.add_argument("ref_batch", help="ADM reference batch .npz, e.g. VIRTUAL_imagenet256_labeled.npz")
    parser.add_argument("sample_batch", help="sample batch: .npz with arr_0 = uint8 [N, H, W, 3], or an image dir")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=250, help="Inception batch size (does not change results)")
    parser.add_argument("--num_workers", type=int, default=8, help="image-decoding workers for a directory")
    parser.add_argument("--out", default=None, help="also write the metrics to this JSON file")
    args = parser.parse_args()
    metrics = evaluate(args.sample_batch, args.ref_batch, args.device, args.batch_size, args.num_workers)
    print(f"Inception Score: {metrics['inception_score']}\nFID: {metrics['fid']}\n"
          f"sFID: {metrics.get('sfid', 'not computed (no mu_s/sigma_s in the reference)')}\n"
          f"Precision: {metrics['precision']}\nRecall: {metrics['recall']}")
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2))
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
