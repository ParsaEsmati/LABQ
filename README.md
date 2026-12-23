<div align="center">

# Visual Tokenization with Latent Anchored Binary Quantization

**Parsa Esmati**<sup>2</sup> &nbsp; **Junha Hyung**<sup>3</sup> &nbsp; **Emanuele Aiello**<sup>1</sup> &nbsp; **Raluca Stevenson**<sup>1</sup> &nbsp; **Tianyu He**<sup>1</sup> &nbsp; **Jiang Bian**<sup>1</sup> &nbsp; **Majid Mirmehdi**<sup>2</sup> &nbsp; **Katja Hofmann**<sup>1</sup>

<sup>1</sup>Microsoft Research &nbsp;&nbsp; <sup>2</sup>University of Bristol &nbsp;&nbsp; <sup>3</sup>KAIST

[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-LABQ-yellow)](https://huggingface.co/parsaest/LABQ)
[![BibTeX](https://img.shields.io/badge/BibTeX-citation-blue)](#citation)

</div>

LABQ is a binary image tokenizer that learns its codes against the fixed latents of a pretrained VAE (SD3), together
with a map that recovers the latent from the code, and uses a trainable copy of the SD3 encoder as its discriminator.
It reaches an rFID of 0.29 on ImageNet at 0.5625 bits per pixel. On a version with 256 tokens of 36 bits per image, a
MaskGIT generator with chained bit-group prediction and AR warmup sampling reaches a gFID of 2.47 on ImageNet 256 × 256.

**TL;DR, by what you are looking for:**

- **The LABQ tokenizer**: [`labq/models/tokenizers/bittokenizer.py`](labq/models/tokenizers/bittokenizer.py). The frozen
  SD3 encoder, a ViT that turns its latent into bits, a ViT that recovers the latent from the bits, and the fine-tuned
  SD3 decoder.
- **The SD3 discriminator**: [`labq/models/discriminator/sd3disc.py`](labq/models/discriminator/sd3disc.py), a trainable
  copy of the SD3 encoder with a linear head, and its hinge loss in [`labq/modules/losses.py`](labq/modules/losses.py)
  (`disc_type: sd3`).
- **AR warmup sampling**: `draw_first_tokens` in
  [`labq/models/maskgit/two_phase_sampler.py`](labq/models/maskgit/two_phase_sampler.py), which draws the first K tokens
  one at a time before the parallel MaskGIT steps of `ImageBert.generate`
  ([`labq/models/maskgit/maskgit_backbone.py`](labq/models/maskgit/maskgit_backbone.py)).

For training and inference with our models, read on.

<p align="center"><img src="assets/framework.png" width="100%" alt="LABQ framework"></p>

<sub><b>(a)</b> The frozen SD3 VAE encoder maps the image to the latent <i>z</i>, which a ViT tokenizer binarizes into the
code <i>z<sub>q</sub></i>. A ViT recovery map returns the code to the latent, aligned with the frozen latent, and the
fine-tuned SD3 decoder turns it into pixels, refined by a discriminator built on a trainable copy of the VAE encoder.
<b>(b)</b> Generation and inference paths of the two-latent model.</sub>

## Overview

Code for the LABQ image tokenizer and the class-conditional MaskGIT generator trained on its tokens.

- **Tokenizer** (`labq/models/tokenizers/bittokenizer.py`): the frozen SD3 VAE encoder, a small ViT, a sign
  quantizer (each token is a vector of bits), a ViT recovery map back to the VAE latent, and the SD3 VAE decoder.
  Trained with L1 + LPIPS, the lookup-free quantizer terms and a latent alignment term, then refined with a GAN whose
  discriminator is a trainable copy of the SD3 VAE encoder.
- **Generator** (`labq/models/maskgit/`): a BERT-style MaskGIT over the tokens. The bits of a token are split
  into groups with one classifier each; a chain head predicts each group from the earlier groups of the same token;
  sampling draws the first K tokens one at a time (AR warmup) before the parallel MaskGIT steps.

## Install

```bash
conda env create -f environment.yaml && conda activate labq
# or: pip install -r requirements.txt && pip install -e .
```

The SD3 VAE and DINOv2 weights are downloaded on first use. The SD3 VAE comes from `vae_model_id` in the tokenizer
configs, by default `stabilityai/stable-diffusion-3-medium-diffusers`, a gated repository on Hugging Face: accept its
license and log in (`huggingface-cli login`), or set `vae_model_id` to a local copy of it. The released files use the
default.

## Data

Images are listed in a CSV with two columns: `videoid`, the image path relative to `data_dir`, and `name`, the class
index. For an ImageNet-style folder:

```bash
python tools/create_imagenet_csv.py --data_dir /path/to/data --split_dir imagenet/train \
    --output_csv /path/to/data/imagenet_train.csv
```

## Where things are written

A config path names a run: `labq/configs/<RUN_ID>/<stage>[_<variant>].yaml` writes to
`<ROOT>/<RUN_ID>/<stage>[/<variant>]/{config.yaml, models/, logs/}`, with `<ROOT>` = `$LABQ_ROOT` (default
`./runs`). Stages are `tokenizer` and `gen`. Token caches go to `<ROOT>/<RUN_ID>/tokens/` and evaluation results to
`<ROOT>/<RUN_ID>/results/`. Relaunching a stage that already has checkpoints needs `--resume_checkpoint` or
`--overwrite`. Common settings have command-line overrides (`python main.py --help`).

## Tokenizer

```bash
python main.py --config labq/configs/LABQ-t256-b36/tokenizer.yaml       # 6 epochs without the discriminator
python main.py --config labq/configs/LABQ-t256-b36/tokenizer_gan.yaml   # 4 epochs with it
```

Set `data_dir` and `meta_dir_train` in the configs first. `batch_size` is per GPU; the configs state the node and GPU
counts they were written for. With `skip_missing_files: true` an image that is listed in the CSV but missing on disk
is replaced by another one, and with `tf32: true` float32 matrix products and convolutions run in TF32.

| Config | Tokens x bits | bpp | Changes from `LABQ-L` |
|---|---|---|---|
| `LABQ-L` | 1024 x 36 | 0.5625 | |
| `LABQ-M` | 1024 x 14 | 0.219 | `embedding_dim`, `bottleneck_dim`: 14; `entropy_group_size`: 7 |
| LABQ-S | 256 x 18 | 0.070 | `embedding_dim`, `bottleneck_dim`: 18; `entropy_group_size`: 9; `flux_patch_size`: 2 |
| `LABQ-t256-b36` | 256 x 36 | 0.14 | the tokenizer of the generator below |

`disc_type` in the GAN-stage config selects the discriminator, `sd3` (SD3 VAE encoder), `patchgan` or `dino`, and
`disc_backbone` the pretrained network it starts from: the tokenizer's `vae_model_id` for `sd3`, a DINOv2 model such as
`dinov2_vitb14` for `dino`.

Reconstruction metrics (PSNR, SSIM, LPIPS, rFID) on a folder of images:

```bash
python -m labq.evaluations.image_npz_data_pipeline \
    --checkpoint runs/LABQ-t256-b36/tokenizer/gan/models/last.ckpt \
    --data_root /path/to/imagenet/val --evaluate --drop_npz
```

## Generator

The generator is trained from scratch on the tokens of the tokenizer above (`LABQ-t256-b36`).

1. Encode the training images into tokens. `dataset` in the generator configs selects what the generator reads:
   - `image_precompute` (as shipped): one token file per image from `token_dir`, written by `tools/encode_imagenet.py`
     in the same folder layout as the images (`imagenet/train/n01440764/n01440764_10026.JPEG` ->
     `<token_dir>/imagenet/train/n01440764/n01440764_10026.JPEG.pt`).
   - `image`: the images themselves from `data_dir`, encoded by the frozen tokenizer at every training step, with the
     same tokens as the cache. It needs no token cache (skip the command below) but trains more slowly.

```bash
python tools/encode_imagenet.py --tokenizer_ckpt runs/LABQ-t256-b36/tokenizer/gan/models/last.ckpt \
    --data_dir /path/to/data --meta_path /path/to/data/imagenet_train.csv
```

   To also use REPA, compute its DINOv2 targets once, point `repa_dir` at them and set `repa_loss_weight` (0.5 in our
   runs) in both configs:

```bash
python tools/encode_repa_targets.py --data_dir /path/to/data --meta_path /path/to/data/imagenet_train.csv \
    --output_dir /path/to/data/repa_dinov2_vitb14_r256_g16
```

2. Train in two stages, one after the other:

```bash
python main.py --config labq/configs/LABQ-t256-b36/gen.yaml          # stage 1: epochs 1-617
python main.py --config labq/configs/LABQ-t256-b36/gen_chain.yaml    # stage 2: epochs 618-800
```

   Stage 2 loads the weights stage 1 saved (`load_checkpoint: runs/LABQ-t256-b36/gen/models/last.ckpt`), adds the
   chain head and runs the rest of the 800-epoch learning-rate schedule.

3. Sample and score with the ADM protocol (FID, sFID, IS, precision, recall against the ADM reference batch
   `VIRTUAL_imagenet256_labeled.npz`). AR warmup with K = 26 first tokens followed by the MaskGIT steps, 53 model
   passes in total:

```bash
python -m labq.evaluations.evaluate_generation --maskgit_ckpt runs/LABQ-t256-b36/gen/chain/models/last.ckpt \
    --ref /path/to/VIRTUAL_imagenet256_labeled.npz --samples_per_class 50 --batch_size 250 \
    --num_steps 32 --guidance_scale 2.75 --temperature 1 --temperature_decay constant \
    --early_tokens 26 --early_guidance 1.0 --early_guidance_end 2.75 --choice_temperature 30
```

`--early_tokens` is K, `--early_guidance` / `--early_guidance_end` the guidance scale of the first and the last of
those tokens, `--choice_temperature` the selection noise of the MaskGIT steps, and `--num_steps` the length of the
MaskGIT schedule (steps already covered by the first tokens are skipped).

## Released weights

The weights are on Hugging Face: [huggingface.co/parsaest/LABQ](https://huggingface.co/parsaest/LABQ).

| File | Model | Tokens x bits | ImageNet 256 x 256 |
|---|---|---|---|
| `labq_l.ckpt` | LABQ-L tokenizer | 1024 x 36 | rFID 0.29 |
| `labq_m.ckpt` | LABQ-M tokenizer | 1024 x 14 | rFID 0.83 |
| `labq_t256_b36.ckpt` | tokenizer of the generator | 256 x 36 | rFID 1.61 |
| `maskgit_t256_b36.ckpt` | MaskGIT generator with the chain head (196M parameters) | 256 x 36 | gFID 2.47 |

```bash
hf download parsaest/LABQ --local-dir checkpoints               # all four files
hf download parsaest/LABQ labq_l.ckpt --local-dir checkpoints   # one file
```

A released file holds the model weights and the architecture they belong to (`config`), and nothing about training,
so inference needs no config file:

```python
from labq.models.tokenizers.bittokenizer import load_tokenizer

tokenizer = load_tokenizer("checkpoints/labq_l.ckpt", device="cuda")
```

```bash
python -m labq.evaluations.image_npz_data_pipeline --checkpoint checkpoints/labq_l.ckpt \
    --data_root /path/to/imagenet/val --evaluate --drop_npz --output_dir results/labq_l_imagenet_val
```

`tools/encode_imagenet.py` and `labq/evaluations/evaluate_generation.py` take the same files. The training settings stay in the YAML configs:
to train from released weights, set `load_checkpoint` in a config to the file. The discriminator and the weight
average then start fresh.

For generation, name both files and an output folder in the `evaluate_generation` command above:
`--maskgit_ckpt checkpoints/maskgit_t256_b36.ckpt --tokenizer_ckpt checkpoints/labq_t256_b36.ckpt --output_dir results/gen`.

## Code map

| Path | Content |
|---|---|
| `main.py`, `config_utils.py` | training entry point and config handling |
| `labq/models/tokenizers/bittokenizer.py` | tokenizer and its training loop |
| `labq/modules/` | ViT blocks, sign quantizer, tokenizer loss, weight average |
| `labq/models/discriminator/` | SD3-encoder, PatchGAN and DINOv2 discriminators |
| `labq/models/maskgit/` | generator, chain head, sampler |
| `labq/data_pipeline/` | image (`images.py`) and token (`tokens.py`) datasets |
| `labq/evaluations/` | reconstruction metrics, generation sampling and scoring (`evaluate_generation.py`), ADM metrics |
| `tools/` | ImageNet CSV lists, token and REPA-target caches |
| `labq/utils/run_layout.py` | run folders, provenance records |

## Citation

The BibTeX entry will be added when the paper is on arXiv.
