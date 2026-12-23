"""Bit tokenizer: SD3 VAE encoder -> ViT encoder -> sign quantizer -> ViT recovery map -> SD3 VAE decoder."""
from contextlib import contextmanager

import einops
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchvision
from diffusers import AutoencoderKL
from einops import repeat
from pytorch_lightning.loggers.tensorboard import TensorBoardLogger
from pytorch_lightning.loggers.wandb import WandbLogger

from labq.modules.ema import LitEma
from labq.modules.quantizers import ViTLookupFreeQuantizer
from labq.modules.tokenizer import DIT_ZOO, Flux, FluxParams
from labq.utils.train_utils import get_lr_scheduler, get_optimizer, resolve_schedule_param

# Default of the `vae_model_id` option: a Hugging Face repository, or a local copy of one, with the VAE in `vae/`.
SD3_VAE = "stabilityai/stable-diffusion-3-medium-diffusers"

# Options of earlier configs and checkpoints, with the only values this code supports.
FIXED_OPTIONS = {
    "vae_type": ("sd3", "sd3-medium"),
    "vae_ckpt_path": (None, "None"),
    "quant_backbone": ("LFQ",),
    "quantization_type": ("basic",),
    "num_frames": (1,),
    "bit_flip_prob": (0.0,),
    "use_denoising_loss": (False,),
}


def position_ids(feature_map, patch_size):
    """(B, patches, 3) position ids (unused axis, row, column) of the patches of a (B, C, H, W) map."""
    bs, _, h, w = feature_map.shape
    ids = torch.zeros(h // patch_size, w // patch_size, 3, device=feature_map.device)
    ids[..., 1] = ids[..., 1] + torch.arange(h // patch_size, device=feature_map.device)[:, None]
    ids[..., 2] = ids[..., 2] + torch.arange(w // patch_size, device=feature_map.device)[None, :]
    return repeat(ids, "h w c -> b (h w) c", b=bs)


def build_vit(model_name, in_channels, out_channels, patch_size, depth, name):
    if model_name not in DIT_ZOO:
        raise ValueError(f"Unknown model_name: {model_name}. Available: {list(DIT_ZOO.keys())}")
    size = DIT_ZOO[model_name]
    params = FluxParams(
        in_channels=in_channels,
        out_channels=out_channels,
        patch_size=patch_size,
        hidden_size=size["hidden_size"],
        mlp_ratio=size["mlp_ratio"],
        num_heads=size["num_heads"],
        depth=depth if depth is not None else 6,
        axes_dim=size["axes_dim"],
        theta=size["theta"],
        qkv_bias=size["qkv_bias"],
    )
    return Flux(params=params, name=name)


class SD3VAE(nn.Module):
    """The SD3 VAE of `model_id`. `encode` returns the posterior mean, `decode` maps a latent to pixels in [-1, 1]."""

    def __init__(self, model_id=SD3_VAE, random_init=False):
        super().__init__()
        if random_init:
            config = AutoencoderKL.load_config(model_id, subfolder="vae")
            self.vae = AutoencoderKL.from_config(config).to(torch.float32)
        else:
            self.vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        # pixels per latent position along each axis (8 for the SD3 VAE)
        self.downsampling = 2 ** (len(self.vae.config.block_out_channels) - 1)

    def encode(self, x):
        return self.vae.encode(x).latent_dist.mode()

    def decode(self, z):
        return self.vae.decode(z.to(self.vae.dtype)).sample


class LABQ(pl.LightningModule):
    """The tokenizer and its training loop (two optimizers: tokenizer and discriminator).

    training_stage 1: VAE encoder frozen, everything after it trained (the paper's anchored tokenizer).
    training_stage 2: the VAE encoder is trained too (end-to-end baseline); forced by `random_init_vae`.
    """

    def __init__(self, config, loss=None):
        super().__init__()
        self.save_hyperparameters(ignore=['loss'])
        self.automatic_optimization = False
        self.config = config
        for key, allowed in FIXED_OPTIONS.items():
            if key in config and config[key] not in allowed:
                raise ValueError(f"{key}: {config[key]!r} is not supported (supported: {allowed})")

        self.reference_x_batch = None
        self.random_batch_validation = None

        self.random_init_vae = self.config.get("random_init_vae", False)
        self.continuous_vae = SD3VAE(self.config.get("vae_model_id", SD3_VAE), random_init=self.random_init_vae)
        self.training_stage = 2 if self.random_init_vae else self.config.get("training_stage", 1)
        if self.training_stage not in (1, 2):
            raise ValueError(f"Unknown training stage: {self.training_stage}. Supported stages are 1 and 2.")

        self.latent_channels = self.continuous_vae.vae.config.latent_channels
        if self.config.get("cnn_latent_channels", self.latent_channels) != self.latent_channels:
            raise ValueError(f"cnn_latent_channels {self.config['cnn_latent_channels']} differs from the "
                             f"{self.latent_channels} latent channels of the VAE")
        self.image_size = (self.config["image_size_per_y_axis"], self.config["image_size_per_x_axis"])
        self.latent_height = self.image_size[0] // self.continuous_vae.downsampling
        self.latent_width = self.image_size[1] // self.continuous_vae.downsampling
        self.patch_size = self.config.get("flux_patch_size", 1)
        self.num_tokens = (self.latent_height // self.patch_size) * (self.latent_width // self.patch_size)

        self.vit_encoder = build_vit(
            self.config.get("flux_encoder_name", "dit_s_4"),
            self.latent_channels,
            self.config["embedding_dim"],
            self.patch_size,
            self.config.get("flux_encoder_depth", None),
            name="encoder",
        )
        # The recovery map works on the token grid (patch size 1) and outputs one latent patch per token.
        self.vit_decoder = build_vit(
            self.config.get("flux_decoder_name", "dit_s_4"),
            self.config["embedding_dim"],
            self.latent_channels * self.patch_size * self.patch_size,
            1,
            self.config.get("flux_decoder_depth", None),
            name="decoder",
        )
        self.qvae = ViTLookupFreeQuantizer(
            bottleneck_dim=self.config["bottleneck_dim"],
            entropy_group_size=self.config["entropy_group_size"],
        )

        self.loss = loss

        ema_decay = self.config.get("ema_decay", None)
        self.use_ema = ema_decay is not None
        if self.use_ema:
            assert 0. < ema_decay < 1., f"EMA decay must be between 0 and 1, got {ema_decay}"

        for param in self.continuous_vae.vae.parameters():
            param.requires_grad = True
        if self.training_stage == 1:
            for param in self.continuous_vae.vae.encoder.parameters():
                param.requires_grad = False

        if self.use_ema:
            self.ema_modules = nn.ModuleList([
                self.continuous_vae,
                self.vit_encoder,
                self.vit_decoder,
                self.qvae
            ])
            self.model_ema = LitEma(self.ema_modules, decay=ema_decay)

    @contextmanager
    def ema_scope(self):
        """Run the enclosed code with the EMA weights."""
        if self.use_ema:
            self.model_ema.store(self.ema_modules.parameters())
            self.model_ema.copy_to(self.ema_modules)
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.ema_modules.parameters())

    def on_fit_start(self):
        # No average was loaded (new model, or training from a released file): start it from the weights.
        if self.use_ema and self.model_ema.num_updates == 0:
            self.model_ema.reset(self.ema_modules)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.use_ema:
            self.model_ema(self.ema_modules)

    def configure_optimizers(self):
        ae_params = list(self.vit_encoder.parameters()) + \
                    list(self.vit_decoder.parameters()) + \
                    list(self.qvae.parameters()) + \
                    list(self.continuous_vae.vae.parameters())
        disc_params = list(self.loss.discriminator.parameters())

        opt_ae = get_optimizer(parameters=ae_params, variant=self.config)
        opt_disc = get_optimizer(parameters=disc_params, variant=self.config)

        max_steps = self.trainer.estimated_stepping_batches
        max_epoch = self.config.get("max_epoch", 1)
        steps_per_epoch = max_steps / max_epoch

        variant = {**self.config, "step_per_epoch_train": int(steps_per_epoch)}
        lr_scheduler_ae = get_lr_scheduler(opt_ae, max_steps=max_steps, variant=variant)
        lr_scheduler_disc = get_lr_scheduler(opt_disc, max_steps=max_steps, variant=variant)

        self.loss.discriminator_iter_start = resolve_schedule_param(
            self.loss.discriminator_iter_start, int(steps_per_epoch)
        )

        return (
            [opt_ae, opt_disc],
            [
                {"scheduler": lr_scheduler_ae, "interval": "step"},
                {"scheduler": lr_scheduler_disc, "interval": "step"},
            ],
        )

    def _tokens(self, x):
        """Images in [-1, 1] -> (VAE latent, continuous token features before quantization)."""
        z = self.continuous_vae.encode(x)
        return z, self.vit_encoder(z, position_ids(z, self.patch_size))

    def encode(self, x):
        """Images in [-1, 1] -> (codes, commitment loss, entropy terms, metrics, VAE latent)."""
        z, z_tokens = self._tokens(x)
        zq, commitment_loss, entropy_tuple, all_metrics = self.qvae(z_tokens)
        return zq, commitment_loss, entropy_tuple, all_metrics, z

    def decode_pointwise(self, zq):
        """Codes (B, tokens, bits) -> (images in [-1, 1], recovered VAE latent)."""
        gh = self.latent_height // self.patch_size
        gw = self.latent_width // self.patch_size
        zq = einops.rearrange(zq, "b (gh gw) c -> b c gh gw", gh=gh, gw=gw)
        z_hat = self.vit_decoder(zq, position_ids(zq, 1))
        z_hat = einops.rearrange(
            z_hat,
            "b (ph pw c) gh gw -> b c (gh ph) (gw pw)",
            ph=self.patch_size,
            pw=self.patch_size,
            c=self.latent_channels,
        )
        return self.continuous_vae.decode(z_hat), z_hat

    def forward(self, input):
        zq, commitment_loss, entropy_tuple, all_metrics, z = self.encode(input)
        xhat, z_hat = self.decode_pointwise(zq)
        reg_loss = torch.mean(torch.abs(z_hat - z.detach()))    # alignment of the recovered latent to the VAE's
        return xhat, commitment_loss, entropy_tuple, all_metrics, reg_loss

    def _transform_input(self, x):
        return (x / 255.0) * 2.0 - 1.0

    def get_input(self, batch):
        """The images of a batch, in [-1, 1]."""
        return self._transform_input(batch["images"])

    def log_metrics(self, all_metrics, split):
        metrics_dict = {f"{split}/{key}": float(value) for key, value in all_metrics.items()}
        self.log_dict(metrics_dict, prog_bar=True, logger=True, on_step=True, on_epoch=True)

    def _log_images(self, image, label):
        images = (torch.clip((image + 1) / 2, 0, 1) * 255).byte()
        for logger in self.loggers:
            if isinstance(logger, TensorBoardLogger):
                grid = torchvision.utils.make_grid(images)
                logger.experiment.add_image(label, grid, global_step=self.current_epoch, dataformats="CHW")
            elif isinstance(logger, WandbLogger):
                logger.log_image(key=label, images=[images[i] for i in range(images.shape[0])])

    def on_train_batch_start(self, batch, batch_idx):
        if self.reference_x_batch is None:
            self.reference_x_batch = self.get_input(batch).clone().detach()
            self._log_images(self.reference_x_batch, "Original Images")

    def on_validation_batch_start(self, batch, batch_idx, dataloader_idx=0):
        if self.reference_x_batch is None:
            self.reference_x_batch = self.get_input(batch).clone().detach()
        if self.random_batch_validation is None:
            self.random_batch_validation = self.get_input(batch).clone().detach()

    def training_step(self, batch, batch_idx):
        opt_ae, opt_disc = self.optimizers()

        x = self.get_input(batch)
        xrec, commitment_loss, entropy_tuple, all_metrics, reg_loss = self(x)

        self.log_metrics(all_metrics, split="train")
        self.log("train/reg_loss", reg_loss, prog_bar=True, logger=True, on_step=True, on_epoch=True)

        opt_ae.zero_grad()
        aeloss, log_dict_ae = self.loss(commitment_loss, entropy_tuple, x, xrec, reg_loss, 0, self.global_step,
                                        split="train")
        self.manual_backward(aeloss)
        opt_ae.step()

        self.log("train/aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=True)

        opt_disc.zero_grad()
        discloss, log_dict_disc = self.loss(commitment_loss, entropy_tuple, x, xrec, reg_loss, 1, self.global_step,
                                            split="train")
        self.manual_backward(discloss)
        opt_disc.step()

        self.log("train/discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=True)

        sched_ae, sched_disc = self.lr_schedulers()
        sched_ae.step()
        sched_disc.step()

    def validation_step(self, batch, batch_idx):
        log_dict = self._validation_step(batch, batch_idx)
        if self.use_ema:
            with self.ema_scope():
                self._validation_step(batch, batch_idx, postfix="_ema")
        return log_dict

    def _validation_step(self, batch, batch_idx, postfix=""):
        x = self.get_input(batch)
        xrec, commitment_loss, entropy_tuple, all_metrics, reg_loss = self(x)

        self.log_metrics(all_metrics, split=f"val{postfix}")
        self.log(f"val{postfix}/reg_loss", reg_loss, prog_bar=True, logger=True, on_step=True, on_epoch=True)

        aeloss, log_dict_ae = self.loss(commitment_loss, entropy_tuple, x, xrec, reg_loss, 0, self.global_step,
                                        split=f"val{postfix}")
        self.log_dict(log_dict_ae)
        return log_dict_ae

    def _reconstruct(self, x):
        zq, _, _, _, _ = self.encode(x)
        return self.decode_pointwise(zq)[0]

    def on_validation_epoch_end(self):
        self._log_images(self.random_batch_validation, "Original Images")

        with torch.no_grad():
            reference_recon = self._reconstruct(self.reference_x_batch)
            random_recon = self._reconstruct(self.random_batch_validation)
        self._log_images(reference_recon, "Reconstruction (reference)")
        self._log_images(random_recon, "Reconstruction (random)")

        if self.use_ema:
            with torch.no_grad(), self.ema_scope():
                reference_recon_ema = self._reconstruct(self.reference_x_batch)
                random_recon_ema = self._reconstruct(self.random_batch_validation)
            self._log_images(reference_recon_ema, "Reconstruction EMA (reference)")
            self._log_images(random_recon_ema, "Reconstruction EMA (random)")

        self.random_batch_validation = None

    def _encode_eval_with_z(self, x):
        """Images in [0, 255] -> (codes as the decoder receives them, continuous token features)."""
        _, z_tokens = self._tokens(self._transform_input(x))
        zq, _, _, _ = self.qvae(z_tokens)
        return zq, z_tokens

    def _encode_eval(self, x):
        """Images in [0, 255] -> codes."""
        return self._encode_eval_with_z(x)[0]

    def _decode_eval(self, zq):
        """Codes in {-1, +1} -> images in [0, 1]."""
        xhat, _ = self.decode_pointwise(zq)
        return (xhat.clamp(-1, 1) + 1) / 2


def load_tokenizer(checkpoint_path, device="cpu"):
    """Build a tokenizer in eval mode and load its weights.

    The architecture is read from the file: a released file stores it as `config` (no training settings), a training
    checkpoint stores the config of its run.
    """
    data = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = data["config"] if "config" in data else data["hyper_parameters"]["config"]
    if config.get("model_type", "tokenizer") != "tokenizer":
        raise ValueError(f"{checkpoint_path} is a {config['model_type']} checkpoint, not a tokenizer")

    model = LABQ(config)
    missing = model.load_state_dict(data["state_dict"], strict=False).missing_keys
    if missing:
        raise RuntimeError(f"{checkpoint_path} lacks {len(missing)} tokenizer weights, e.g. {missing[:5]}")
    return model.eval().to(device)
