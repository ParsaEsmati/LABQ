"""
Encode ImageNet into the discrete tokens of a trained tokenizer: the token cache the generator trains on.

Run layout (labq/utils/run_layout.py): tokens belong to the checkpoint that produced them,

    python tools/encode_imagenet.py --run_id <RUN_ID> [--epoch E] --data_dir ... --meta_path ...
      tokenizer  <ROOT>/<RUN_ID>/tokenizer/models/epoch=E-step=*.ckpt   (no --epoch: last.ckpt)
      tokens     <ROOT>/<RUN_ID>/tokens/<ckpt-stem>/  + source.json (which checkpoint, complete?)

and the generator stage derives the same token_dir. Explicit --tokenizer_ckpt / --output_dir win.

One .pt file per image, at the meta CSV's videoid (the generator's loader joins token_dir/<videoid>.pt):

    output_dir/imagenet/train/n01440764/n01440764_7267.JPEG.pt
    {
        "tokens":     LongTensor([seq_len]),        # int64 packed token IDs
        "z_features": HalfTensor([seq_len, D]),     # float16 features before quantization
        "class_idx":  int,                          # ImageNet class index (0-999)
    }

An interrupted encode can be restarted: existing .pt files are skipped.

    --test         encode the first --n images, decode them, save a comparison grid to
                   <ROOT>/<RUN_ID>/results/encode_test/<ckpt-stem>/ (never into the token dir) and stop
    --num_shards N --shard k
                   encode block k of N contiguous blocks of the CSV (N jobs writing the same token dir)
    --hflip        encode the horizontally mirrored images into a packed cache (one array per shard,
                   labq/data_pipeline/token_pack.py) for the generator's hflip_prob; needs its own --output_dir
"""

import argparse
import os
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from labq.models.tokenizers.bittokenizer import LABQ, load_tokenizer
from labq.data_pipeline.images import CsvImageDataset, collate_images
from labq.data_pipeline.token_pack import pack_paths, write_pack
from labq.utils.run_layout import (
    append_manifest,
    check_token_source,
    labq_root,
    provenance,
    read_token_source,
    record_shard_done,
    resolve_encode_paths,
    shard_range,
    write_token_source,
)


def resolve_run_paths(args) -> None:
    """--run_id/--epoch fill in the checkpoint and the token dir; explicit flags win
    (labq/utils/run_layout.py:resolve_encode_paths)."""
    root = Path(args.root) if args.root else labq_root()
    try:
        paths = resolve_encode_paths(root, args.run_id, args.epoch, args.tokenizer_ckpt,
                                     args.output_dir, args.test)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"[encode_imagenet] {e}")
    args.tokenizer_ckpt = paths["tokenizer_ckpt"]
    args.output_dir = paths["output_dir"]
    args.ckpt_run_id = paths["ckpt_run_id"]
    args.manifest_root = paths["manifest_root"]
    print(f"[encode_imagenet] run={args.ckpt_run_id or '<none>'}"
          f"{f' epoch={args.epoch}' if args.epoch is not None else ''}{' TEST' if args.test else ''}\n"
          f"  tokenizer {args.tokenizer_ckpt}\n"
          f"  tokens    {args.output_dir}")


def check_token_layout(data_dir, meta_path, rel_root) -> None:
    """The generator's loader reads token_dir/<videoid>.pt, so the path this script derives for a
    sample (relative to rel_root) must equal the meta CSV's videoid exactly."""
    vid0 = str(pd.read_csv(meta_path, nrows=1)["videoid"].iloc[0])
    derived = os.path.relpath(os.path.join(data_dir, vid0), rel_root)
    if derived != vid0:
        raise SystemExit(
            f"[encode_imagenet] token layout mismatch: meta videoid '{vid0}' would be saved as "
            f"'{derived}.pt', but the loader joins token_dir/<videoid>.pt. Drop --imagenet_root "
            f"(or set it to --data_dir) so token paths equal the CSV videoid.")


@torch.no_grad()
def encode_batch(tokenizer: LABQ, images: torch.Tensor, device: torch.device):
    """
    images: [B, C, H, W] float32 [0, 255]
    returns:
        tokens:     [B, L] int64  packed token IDs (bit i of a token = code dimension i)
        z_features: [B, L, D] float16  the ViT encoder's output before quantization
    """
    tok_dtype = next(tokenizer.parameters()).dtype
    zq, z_tokens = tokenizer._encode_eval_with_z(images.to(device=device, dtype=tok_dtype))
    bit_positions = torch.arange(zq.shape[-1], dtype=torch.long, device=device)
    tokens = ((zq > 0).long() << bit_positions).sum(dim=-1).cpu()   # [B, L]
    z_features = z_tokens.half().cpu()                                # [B, L, D]
    return tokens, z_features


@torch.no_grad()
def decode_tokens(tokenizer: LABQ, tokens: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    tokens: [B, L] int64
    returns: [B, C, H, W] float32 in [0, 1]
    """
    tok_dtype = next(tokenizer.parameters()).dtype
    bit_positions = torch.arange(tokenizer.qvae.bottleneck_dim, dtype=torch.long, device=device)
    zq = ((tokens.to(device).unsqueeze(-1) >> bit_positions) & 1).to(dtype=tok_dtype)
    zq = zq * 2.0 - 1.0
    return tokenizer._decode_eval(zq).float().clamp(0, 1).cpu()


def token_path(output_dir: Path, rel_path: str) -> Path:
    """output_dir/train/n01440764/img.JPEG  →  output_dir/train/n01440764/img.JPEG.pt"""
    return output_dir / (rel_path + ".pt")


def run_encode(tokenizer_ckpt, data_dir, meta_path, output_dir, batch_size, num_workers, device,
               imagenet_root=None, test=False, n_test=8, ckpt_run_id=None,
               shard=0, num_shards=1, hflip=False):

    dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {dev}")

    output_dir    = Path(output_dir)
    # imagenet_root is the root used to compute relative token paths; they must equal the meta
    # CSV videoid, because the generator's loader joins token_dir/<videoid>.pt.
    rel_root      = Path(imagenet_root) if imagenet_root else Path(data_dir)
    check_token_layout(data_dir, meta_path, rel_root)

    # --hflip: the tokens of the horizontally mirrored images, for the generator's flip augmentation. They go
    # into their own directory as one packed array per shard (labq/data_pipeline/token_pack.py), never
    # into a per-image cache, and a finished shard is not encoded again.
    if not test:
        existing = read_token_source(output_dir) or {}
        if existing and bool(existing.get("hflip")) != bool(hflip):
            raise SystemExit(f"[encode_imagenet] {output_dir} holds {'flipped' if existing.get('hflip') else 'unflipped'} "
                             f"tokens; {'--hflip needs its own' if hflip else 'an unflipped encode needs another'} "
                             f"--output_dir.")
        if hflip and pack_paths(output_dir, shard, num_shards)[0].exists():
            print(f"[encode_imagenet] shard {shard} of {num_shards} is already in {output_dir}; nothing to do.")
            return

    # Tokens belong to one checkpoint: refuse to resume an encode that another checkpoint started in this directory.
    if not test and (output_dir / "source.json").exists():
        check_token_source(output_dir, tokenizer_ckpt, ckpt_run_id or "unknown")

    # The images are encoded at the tokenizer's own size, into codes of its own width.
    tokenizer = load_tokenizer(tokenizer_ckpt, dev)
    image_size = tokenizer.image_size

    # source.json records which checkpoint wrote the tokens (complete=False until the end).
    if not test:
        source_extra = provenance(data_dir=str(data_dir), meta_path=str(meta_path),
                                  rel_root=str(rel_root), resolution=list(image_size),
                                  bottleneck_dim=tokenizer.qvae.bottleneck_dim, num_shards=num_shards,
                                  **({"hflip": True, "packed": True} if hflip else {}))
        if num_shards == 1 or not (output_dir / "source.json").exists():
            write_token_source(output_dir, tokenizer_ckpt, ckpt_run_id or "unknown",
                               extra={**source_extra, "complete": False})
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = CsvImageDataset(data_dir, meta_path)
    n_full = len(dataset)
    if test:
        dataset = Subset(dataset, list(range(min(n_test, len(dataset)))))
    elif num_shards > 1:
        # Shard k of N encodes one contiguous block of the CSV rows; all shards write the same token dir.
        start, stop = shard_range(n_full, shard, num_shards)
        dataset = Subset(dataset, range(start, stop))
        print(f"Shard {shard} of {num_shards}: CSV rows [{start}, {stop}) of {n_full}")
    print(f"Dataset size: {len(dataset)}")

    collate = partial(collate_images, size=image_size)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )

    total_saved = 0
    total_existing = 0
    packed_tokens, packed_ids = [], []
    pbar = tqdm(dataloader, desc="Encoding (flipped)" if hflip else "Encoding")

    for batch_idx, batch in enumerate(pbar):
        images     = batch["images"]              # [B, C, H, W] in [0, 255]
        rel_paths  = [os.path.relpath(p, rel_root) for p in batch["paths"]]
        class_idxs = batch["labels"]
        if hflip:
            images = images.flip(-1)              # mirror left-right (the width axis)

        tokens, z_features = encode_batch(tokenizer, images, dev)

        if hflip and not test:
            packed_tokens.append(tokens.clone())
            packed_ids.extend(rel_paths)
            pbar.set_postfix(rows=len(packed_ids))
            continue

        for i in range(len(rel_paths)):
            out = token_path(output_dir, rel_paths[i])
            if out.exists():
                total_existing += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            # .clone(): tokens[i] is a view of the batch, and torch.save stores a view's whole
            # underlying storage (the batch), not just this sample.
            torch.save({
                "tokens":     tokens[i].clone(),
                "z_features": z_features[i].clone(),
                "class_idx":  int(class_idxs[i].item()),
            }, out)
            total_saved += 1

        pbar.set_postfix(saved=total_saved)

        # Test mode: decode the first batch, save a comparison grid, stop.
        if test:
            decoded = decode_tokens(tokenizer, tokens, dev)
            orig_f  = images.float() / 255.0
            for i, abs_path in enumerate(batch["paths"]):
                print(f"  {Path(abs_path).name}  class={int(class_idxs[i])}"
                      f"  orig=[{orig_f[i].min():.3f},{orig_f[i].max():.3f}]"
                      f"  decoded=[{decoded[i].min():.3f},{decoded[i].max():.3f}]"
                      f"  mean={decoded[i].mean():.3f}")
            grid = torchvision.utils.make_grid(
                torch.cat([orig_f, decoded], dim=0), nrow=len(rel_paths), padding=2
            )
            grid_path = output_dir / "orig_top_decoded_bottom.png"
            torchvision.utils.save_image(grid, grid_path)
            print(f"Grid saved to {grid_path}")
            break

    if hflip and not test:
        total_saved = write_pack(output_dir, shard, num_shards,
                                 torch.cat(packed_tokens).numpy() if packed_tokens else np.zeros((0, 0), np.int64),
                                 packed_ids)
        print(f"Wrote {total_saved} flipped rows to {pack_paths(output_dir, shard, num_shards)[0]}")

    if not test:
        done = {"n_saved": total_saved, "n_existing": total_existing, "n_dataset": len(dataset)}
        if num_shards == 1:
            write_token_source(output_dir, tokenizer_ckpt, ckpt_run_id or "unknown",
                               extra={**source_extra, "complete": True, **done})
        else:
            # complete only once every shard has finished (the last one to finish writes it)
            totals = record_shard_done(output_dir, shard, num_shards, {**done, "start": start, "stop": stop})
            if totals is not None:
                write_token_source(output_dir, tokenizer_ckpt, ckpt_run_id or "unknown",
                                   extra={**source_extra, "complete": True, **totals, "n_dataset": n_full})
    print(f"Done. Saved {total_saved} files ({total_existing} already present) to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    # Run layout: --run_id X [--epoch E] -> <ROOT>/X/tokenizer/models/<ckpt> and <ROOT>/X/tokens/<stem>/
    parser.add_argument("--run_id",         default=None,
                        help="Run whose tokenizer to encode with (derives checkpoint + token dir).")
    parser.add_argument("--epoch",          type=int, default=None,
                        help="Pin epoch=<E> of that run's tokenizer (default: last.ckpt).")
    parser.add_argument("--root",           default=None,
                        help="Artifact root holding <run_id>/ (default: $LABQ_ROOT, else ./runs).")
    parser.add_argument("--tokenizer_ckpt", default=None,
                        help="Explicit checkpoint; overrides the --run_id derivation.")
    parser.add_argument("--data_dir",       required=True)
    parser.add_argument("--meta_path",      required=True)
    parser.add_argument("--output_dir",     default=None,
                        help="Explicit token dir; overrides the layout derivation.")
    parser.add_argument("--batch_size",     type=int,   default=256)
    parser.add_argument("--num_workers",    type=int,   default=16)
    parser.add_argument("--device",         default=None)
    parser.add_argument("--imagenet_root",  default=None,
                        help="Root used to compute relative token paths (default: --data_dir). "
                             "Token paths must equal the meta CSV videoid; checked at start.")
    parser.add_argument("--test",           action="store_true",
                        help="Encode the first --n images, save a comparison grid, then stop")
    parser.add_argument("--n",              type=int,   default=8)
    parser.add_argument("--shard",          type=int,   default=0,
                        help="Encode only block --shard of --num_shards contiguous blocks of the CSV "
                             "(run the N shards as N jobs into the same token dir).")
    parser.add_argument("--num_shards",     type=int,   default=1)
    parser.add_argument("--hflip",          action="store_true",
                        help="Encode the horizontally mirrored images into a packed cache (one array per shard) "
                             "for the generator's hflip_prob. Needs its own explicit --output_dir.")
    args = parser.parse_args()
    if args.hflip and not args.test and not args.output_dir:
        parser.error("--hflip needs an explicit --output_dir of its own (e.g. <tokens dir>-hflip)")
    resolve_run_paths(args)

    # An encode into the layout is a launch into that run: record it in the run's manifest.
    if args.manifest_root:
        append_manifest(args.manifest_root, args.ckpt_run_id, {
            "stage": f"tokens/{Path(args.output_dir).name}", "mode": "encode",
            "tokenizer_ckpt": args.tokenizer_ckpt, "data_dir": args.data_dir,
            "meta_path": args.meta_path})

    run_encode(
        tokenizer_ckpt=args.tokenizer_ckpt,
        data_dir=args.data_dir,
        meta_path=args.meta_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        imagenet_root=args.imagenet_root,
        test=args.test,
        n_test=args.n,
        ckpt_run_id=args.ckpt_run_id,
        shard=args.shard,
        num_shards=args.num_shards,
        hflip=args.hflip,
    )


if __name__ == "__main__":
    main()
