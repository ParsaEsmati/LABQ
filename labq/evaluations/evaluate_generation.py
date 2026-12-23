"""
Evaluate MaskGIT generation with the ADM evaluator: FID, sFID, Inception Score, Precision, Recall.

Generates `samples_per_class` images for each class of the generator (default: 50 x 1000 ImageNet classes = 50,000),
saves them as PNGs, then scores them as openai/guided-diffusion's evaluations/evaluator.py does
(labq/evaluations/adm_eval.py): FID and sFID against the stored training-set statistics of ADM's reference batch
(VIRTUAL_imagenet256_labeled.npz for 256 x 256), Inception Score, and Precision/Recall against the batch's 10k
reference images.

Usage:
    python -m labq.evaluations.evaluate_generation \\
        --maskgit_ckpt   /path/to/maskgit.ckpt \\
        --tokenizer_ckpt /path/to/tokenizer.ckpt \\
        --ref            /path/to/VIRTUAL_imagenet256_labeled.npz \\
        --output_dir     ./eval_output
    (--ref defaults to the environment variable ADM_REFERENCE)

Re-compute the metrics of images already on disk:
    python -m labq.evaluations.evaluate_generation --generated_dir <run_dir>/generated
"""

import argparse
import json
import math
import zlib
from pathlib import Path

import torch
import torchvision
from tqdm import tqdm

from labq.evaluations.adm_eval import ADM_REFERENCE, evaluate as adm_evaluate
from labq.utils.run_layout import ckpt_identity, labq_root, provenance, results_dir


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def check_state_dict_keys(model, state_dict, what):
    """load_state_dict(strict=False) skips missing weights silently, leaving them at their random init.
    Fail on any model weight the checkpoint does not have; report checkpoint weights the model does not use."""
    model_keys, ckpt_keys = set(model.state_dict()), set(state_dict)
    missing, unused = sorted(model_keys - ckpt_keys), sorted(ckpt_keys - model_keys)
    if missing:
        raise RuntimeError(f"{what}: {len(missing)} weights are not in the checkpoint (would stay random), "
                           f"e.g. {missing[:5]}")
    print(f"  {what}: all {len(model_keys)} weights loaded"
          + (f"; {len(unused)} checkpoint entries unused, e.g. {unused[:3]}" if unused else ""))


def load_maskgit(ckpt_path, device):
    from labq.models.maskgit.maskgit_model import MaskGITModel  # model code: not needed to score images

    print(f"Loading MaskGIT from {ckpt_path} ...")
    data = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    # A released file stores the architecture as `config`, a training checkpoint stores the config of its run.
    config = data["config"] if "config" in data else data["hyper_parameters"]["config"]
    if "maskgit" not in config:
        raise ValueError(f"{ckpt_path} is not a MaskGIT checkpoint")
    model = MaskGITModel(config)
    model.load_state_dict(data["state_dict"], strict=False)
    check_state_dict_keys(model, data["state_dict"], "MaskGIT")
    print("MaskGIT loaded.")
    return model.eval().to(device)


def load_tokenizer(ckpt_path, device):
    from labq.models.tokenizers.bittokenizer import load_tokenizer as load

    return load(ckpt_path, device)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def sampler_tag(args) -> str:
    """Suffix of the output directory for the sampler options that differ from their defaults."""
    tag = ""
    if args.guidance_decay != "constant":
        tag += f"_gd{args.guidance_decay}{args.guidance_scale_pow:g}"
    if args.temperature_decay != "linear":
        tag += f"_td{args.temperature_decay}"
    if args.early_tokens > 0:
        tag += f"_e{args.early_tokens}g{args.early_guidance:g}"
        if args.early_guidance_end is not None:
            tag += f"to{args.early_guidance_end:g}"
        tag += "t1"
    if args.late_frac is not None:
        tag += f"_l{args.late_frac:g}t{args.late_temperature:g}"
    if args.avg_ckpts:
        tag += f"_avg{len(args.avg_ckpts) + 1}x{zlib.crc32(' '.join(sorted(args.avg_ckpts)).encode()) % 100000:05d}"
    if args.use_ema:
        tag += "_ema"
    return tag


@torch.no_grad()
def average_into(model, ckpt_paths):
    """Replace the generator's floating-point weights by the uniform average of their current values and those in
    `ckpt_paths` (Lightning checkpoints of the same model). A weight missing from a checkpoint is an error."""
    own = model.state_dict()
    acc = {k: v.detach().double().clone() for k, v in own.items() if v.is_floating_point()}
    for path in ckpt_paths:
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        other = ck["state_dict"]
        for k in acc:
            if k not in other:
                raise KeyError(f"{path} has no weight {k}")
            acc[k] += other[k].to(device=acc[k].device, dtype=torch.float64)
        print(f"  averaged in {path} (epoch {ck.get('epoch')}, step {ck.get('global_step')})")
    n = len(ckpt_paths) + 1
    model.load_state_dict({k: (v / n).to(own[k].dtype) for k, v in acc.items()}, strict=False)
    print(f"  weights = average of {n} checkpoints")


@torch.no_grad()
def generate_all(model, args, device, gen_dir: Path):
    """Generate args.samples_per_class images for each class of the generator and save them as
    class<c>_sample<i>.png. A batch holds all samples of batch_size // samples_per_class classes (at least one)."""
    samples_per_class = args.samples_per_class
    batch_size = args.batch_size

    classes_per_chunk = max(1, batch_size // samples_per_class)
    num_classes = model.maskgit_model.num_classes
    saved = [0] * num_classes  # images saved so far, per class

    total = 0
    chunks = math.ceil(num_classes / classes_per_chunk)
    pbar = tqdm(total=num_classes * samples_per_class, desc="Generating", unit="img")

    for chunk_idx in range(chunks):
        class_start = chunk_idx * classes_per_chunk
        class_end   = min(class_start + classes_per_chunk, num_classes)
        condition = torch.repeat_interleave(
            torch.arange(class_start, class_end, device=device),
            samples_per_class,
        )  # [B]

        tokens = model.maskgit_model.generate(
            condition,
            num_sample_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            guidance_decay=args.guidance_decay,
            guidance_scale_pow=args.guidance_scale_pow,
            randomize_temperature=args.temperature,
            temperature_decay=args.temperature_decay,
            late_frac=args.late_frac,
            late_temperature=args.late_temperature,
            early_tokens=args.early_tokens,
            early_guidance=args.early_guidance,
            early_guidance_end=args.early_guidance_end,
            choice_temperature=args.choice_temperature,
        )
        images = model.decode_images(tokens).clamp(0, 1).cpu()  # [B, C, H, W]

        for i in range(len(condition)):
            cls = int(condition[i].item())
            sample_idx = saved[cls]
            fname = gen_dir / f"class{cls:04d}_sample{sample_idx:03d}.png"
            torchvision.utils.save_image(images[i], fname)
            saved[cls] += 1
            total += 1
            pbar.update(1)

    pbar.close()
    print(f"Generated {total} images → {gen_dir}")
    return total


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(gen_dir: Path, ref: str, device: torch.device, batch_size: int = 250,
                    num_workers: int = 8) -> dict:
    """ADM FID / sFID / Inception Score / Precision / Recall of the PNGs in gen_dir against the reference batch."""
    print(f"\nADM evaluation of {gen_dir} against {ref} …")
    return adm_evaluate(gen_dir, ref, device, batch_size=batch_size, num_workers=num_workers)


def reference_batch(args) -> str:
    """--ref, or the reference batch named by the environment variable ADM_REFERENCE."""
    ref = args.ref or ADM_REFERENCE
    if not ref:
        raise SystemExit("no ADM reference batch: pass --ref or set the environment variable ADM_REFERENCE")
    return ref


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate images and compute the ADM FID / sFID / IS / Precision / Recall"
    )
    parser.add_argument("--maskgit_ckpt",     default=None,  help="MaskGIT checkpoint (not needed with --generated_dir)")
    parser.add_argument("--tokenizer_ckpt",   default=None,
                        help="Tokenizer checkpoint. Default for a checkpoint inside the run layout: the one its "
                             "gen stage was bound to (tokenizer.ckpt_path in <stage>/config.yaml)")
    parser.add_argument("--root",             default=None,  help="Run-layout root (default: $LABQ_ROOT)")
    parser.add_argument("--ref",              default=None,
                        help="ADM reference batch .npz (stored mu/sigma + 10k images), e.g. "
                             "VIRTUAL_imagenet256_labeled.npz for 256 x 256. Default: $ADM_REFERENCE")
    parser.add_argument("--output_dir",       default=None,
                        help="Write to <output_dir>/<run name>. Default: derived from --maskgit_ckpt as "
                             "<ROOT>/<RUN>/results/gen/<stage>/<protocol>/<ckpt-stem>/ (needs a checkpoint inside "
                             "the run layout)")
    parser.add_argument("--samples_per_class",type=int, default=50,
                        help="Images to generate per class (50 x 1000 = 50K default)")
    parser.add_argument("--batch_size",       type=int, default=64,
                        help="Generation batch size: batch_size // samples_per_class classes per forward pass "
                             "(at least one)")
    parser.add_argument("--guidance_scale",          type=float, default=3.0)
    parser.add_argument("--num_steps",               type=int,   default=32)
    parser.add_argument("--temperature",             type=float, default=1.5,
                        help="noise on the drawn token values")
    parser.add_argument("--guidance_decay", choices=["constant", "linear", "power-cosine"], default="constant",
                        help="guidance schedule over the steps")
    parser.add_argument("--guidance_scale_pow", type=float, default=3.0, help="exponent of 'power-cosine'")
    parser.add_argument("--temperature_decay", choices=["linear", "constant"], default="linear",
                        help="--temperature falls linearly to 0 over the steps, or stays constant")
    parser.add_argument("--late_frac", type=float, default=None,
                        help="once this share of the tokens is fixed, --late_temperature replaces --temperature")
    parser.add_argument("--late_temperature", type=float, default=None)
    parser.add_argument("--use_ema", action="store_true",
                        help="sample from the checkpoint's moving average of the weights (training.ema_decay runs)")
    parser.add_argument("--avg_ckpts", nargs="*", default=[],
                        help="checkpoints whose weights are averaged (uniformly) with --maskgit_ckpt before sampling")
    parser.add_argument("--seed",             type=int, default=0,
                        help="Seed of the sampler's noise: the same seed and settings give the same images")
    parser.add_argument("--precision",        choices=["tf32", "fp32"], default="tf32",
                        help="Matmul precision while generating and decoding (tf32: as DiT's sampler, ~4x faster "
                             "than fp32). Scoring always runs in full fp32.")
    parser.add_argument("--inception_batch_size", type=int, default=250,
                        help="Inception batch size for scoring (does not change the results)")
    parser.add_argument("--num_workers",      type=int, default=8, help="PNG-decoding workers for scoring")
    parser.add_argument("--device",           default="cuda:0")
    parser.add_argument("--generated_dir",    default=None,
                        help="Path to an existing directory of generated images. "
                             "If set, skip generation and evaluate directly from this path; "
                             "results are written into this directory.")

    group = parser.add_argument_group("two-phase sampler", "labq/models/maskgit/two_phase_sampler.py")
    group.add_argument("--early_tokens", type=int, default=0, help="number of first tokens drawn one at a time")
    group.add_argument("--early_guidance", type=float, default=1.0, help="guidance scale of the first of them")
    group.add_argument("--early_guidance_end", type=float, default=None,
                       help="guidance scale of the last of them, reached linearly (default: constant)")
    group.add_argument("--choice_temperature", type=float, default=0.0,
                       help="noise on which tokens are kept, falling linearly to 0 (MaskGIT: 4.5, ours: 30)")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    ref = reference_batch(args)

    root = Path(args.root) if args.root else labq_root()
    if args.generated_dir is None and args.maskgit_ckpt is not None and args.tokenizer_ckpt is None:
        # The gen stage's resolved config records the tokenizer it was bound to.
        ident = ckpt_identity(args.maskgit_ckpt, root)
        if ident is not None:
            from omegaconf import OmegaConf
            stage_cfg = root / ident[0] / ident[1] / "config.yaml"
            if stage_cfg.exists():
                args.tokenizer_ckpt = OmegaConf.select(OmegaConf.load(stage_cfg), "tokenizer.ckpt_path")
                print(f"Tokenizer from {stage_cfg}: {args.tokenizer_ckpt}")
    if args.generated_dir is None and (args.maskgit_ckpt is None or args.tokenizer_ckpt is None):
        parser.error("--maskgit_ckpt and --tokenizer_ckpt are required unless --generated_dir is set")

    device = torch.device(args.device)

    # ---- Score images already on disk (--generated_dir) ----
    if args.generated_dir is not None:
        gen_dir = Path(args.generated_dir)
        if not gen_dir.exists():
            raise RuntimeError(f"--generated_dir {gen_dir} does not exist")
        total = len(list(gen_dir.glob("*.png")))
        print(f"Eval-only mode: {total} images in {gen_dir}")

        metrics = compute_metrics(gen_dir, ref, device, args.inception_batch_size, args.num_workers)

        print("\n" + "=" * 60)
        print(json.dumps(metrics, indent=2))
        print("=" * 60)

        out_path = gen_dir / "metrics.json"
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved → {out_path}")

        summary_path = gen_dir / "summary.txt"
        with open(summary_path, "w") as f:
            f.write("Metrics\n-------\n")
            for k, v in metrics.items():
                f.write(f"  {k}: {v}\n")
        print(f"Summary saved → {summary_path}")
        return

    # ---- Generate, then score ----
    if args.use_ema and args.avg_ckpts:
        parser.error("--use_ema and --avg_ckpts are two different weight averages: pick one")
    model = load_maskgit(args.maskgit_ckpt, device)
    if args.use_ema:
        print(f"  sampling from the EMA weights ({model.use_ema_weights()} updates, decay {model.ema_decay})")
    if args.avg_ckpts:
        average_into(model, args.avg_ckpts)
    tok   = load_tokenizer(args.tokenizer_ckpt, device)
    object.__setattr__(model, "tokenizer", tok)  # attached without registering it as a submodule

    # The sampler settings name the results directory: <output_dir>/<run name>, or the run layout's results folder.
    ckpt_path = Path(args.maskgit_ckpt)
    sampler = (f"_ct{args.choice_temperature}" if args.choice_temperature > 0 else "") + sampler_tag(args)
    settings = f"gs{args.guidance_scale}__steps{args.num_steps}__temp{args.temperature}{sampler}"
    protocol = (f"n{args.samples_per_class}_cfg{args.guidance_scale}_s{args.num_steps}_t{args.temperature}"
                f"_r{tok.image_size[0]}{sampler}")
    derived = results_dir(root, ckpt_path, "gen", protocol)
    if args.output_dir is not None:
        run_dir = Path(args.output_dir) / f"{ckpt_path.stem}__{settings}"
    elif derived is not None:
        run_dir = derived
    else:
        parser.error(f"{ckpt_path} is outside the run layout ({root}); pass --output_dir")
    gen_dir = run_dir / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_dir}")

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = args.precision == "tf32"
    torch.manual_seed(args.seed)
    total = generate_all(model, args, device, gen_dir)

    # Free GPU memory for the Inception network.
    del model, tok
    torch.cuda.empty_cache()

    metrics = compute_metrics(gen_dir, ref, device, args.inception_batch_size, args.num_workers)
    if metrics["num_samples"] != total:
        print(f"WARNING: scored {metrics['num_samples']} images but generated {total}: {gen_dir} holds images "
              f"from another run; treat these metrics as suspect")

    metrics["num_generated"] = total
    for name in ("maskgit_ckpt", "tokenizer_ckpt", "use_ema", "avg_ckpts", "samples_per_class", "batch_size", "seed",
                 "num_steps", "guidance_scale", "guidance_decay", "guidance_scale_pow", "temperature",
                 "temperature_decay", "late_frac", "late_temperature", "early_tokens", "early_guidance",
                 "early_guidance_end", "choice_temperature"):
        metrics[name] = getattr(args, name)
    metrics["generation_precision"] = args.precision
    metrics["provenance"]         = provenance()

    out_path = run_dir / "metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 60)
    print(json.dumps(metrics, indent=2))
    print("=" * 60)
    print(f"Metrics saved → {out_path}")

    summary_path = run_dir / "summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Run: {run_dir}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Reference (ADM): {ref}\n\n")
        f.write("Metrics\n-------\n")
        for k, v in metrics.items():
            f.write(f"  {k}: {v}\n")
    print(f"Summary saved → {summary_path}")


if __name__ == "__main__":
    main()
