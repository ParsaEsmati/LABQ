"""Lightning module that trains the MaskGIT generator, on pre-encoded tokens or on images that a frozen tokenizer encodes
at every step, and decodes its samples."""

import copy

import pytorch_lightning as pl
import torch

from labq.models.maskgit.maskgit_backbone import ImageBert
from labq.utils.train_utils import get_lr_scheduler, get_optimizer

# Options that a config or checkpoint may carry, each with the only value this code supports.
FIXED_OPTIONS = {
    "architecture": "bert",
    "quant_type": "lfq",
    "mask_granularity": "token",
    "use_bit_linear_embedding": False,
    "tie_head": True,
    "group_chain_order": "ar",
    "high_mask_prob": 0.0,
    "align_loss_weight": 0.0,
}


def masked_mean(values, mask):
    """Mean of [B, L, G] values over the masked tokens [B, L] of the batch, for each group [G]."""
    mask = mask.unsqueeze(-1).to(values.dtype)
    return (values * mask).sum(dim=(0, 1)) / mask.sum().clamp(min=1)


class MaskGITModel(pl.LightningModule):

    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()
        self.config = config if isinstance(config, dict) else dict(config)
        options, training = config["maskgit"], config.get("training", {})
        for name, supported in FIXED_OPTIONS.items():
            value = options.get(name)
            if value is not None and value != supported:
                raise ValueError(f"maskgit.{name} = {value!r} is not supported (only {supported!r})")

        self.repa_loss_weight = float(options.get("repa_loss_weight", 0.0))
        use_repa = self.repa_loss_weight > 0
        if use_repa and not (options.get("repa_align_depth", 0) > 0 and options.get("repa_target_dim", 0) > 0):
            raise ValueError("repa_loss_weight > 0 needs repa_align_depth and repa_target_dim "
                             "(main.py reads repa_target_dim from the files in repa_dir)")
        group_chain = options.get("group_chain")
        self.maskgit_model = ImageBert(
            num_classes=options["condition_num_classes"],
            image_seq_len=options["image_seq_len"],
            bottleneck_dim=options["bottleneck_dim"],
            num_subvectors=options["num_subvectors"],
            hidden_size=options["hidden_size"],
            num_hidden_layers=options["num_hidden_layers"],
            num_attention_heads=options["num_attention_heads"],
            intermediate_size=options["intermediate_size"],
            dropout=options["dropout"],
            attn_drop=options["attn_drop"],
            group_chain=None if group_chain == "none" else group_chain,
            group_chain_hidden=options.get("group_chain_hidden", 2048),
            group_chain_heads=options.get("group_chain_heads", 12),
            freeze_trunk=options.get("freeze_trunk", False),
            repa_align_depth=options["repa_align_depth"] if use_repa else 0,
            repa_target_dim=options["repa_target_dim"] if use_repa else 0,
            repa_projector_dim=options.get("repa_projector_dim", 2048),
        )
        self.cond_drop_prob = training.get("cond_drop_prob", 0.1)
        self.tokenizer = None  # only needed to encode or decode images; attached from outside, never trained

        # Moving average of the weights, saved with the checkpoint. ema_updates is -1 until it is first filled.
        self.ema_decay = float(training.get("ema_decay") or 0.0)
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"training.ema_decay must lie in [0, 1), got {self.ema_decay}")
        if self.ema_decay > 0:
            self.maskgit_ema = copy.deepcopy(self.maskgit_model).requires_grad_(False)
            self.register_buffer("ema_updates", torch.tensor(-1, dtype=torch.long))

    # ---- training ----

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def _step(self, batch, stage):
        repa_target = None
        if self.repa_loss_weight > 0:
            repa_target = batch.get("repa_feat")
            if repa_target is None:
                raise RuntimeError("repa_loss_weight > 0 but the batch has no 'repa_feat': set repa_dir")
        tokens = batch["tokens"] if "tokens" in batch else self.tokens_from_images(batch["images"])
        ce, correct, mask, repa = self.maskgit_model.training_forward(
            tokens, batch["labels"], self.cond_drop_prob, repa_target)

        ce_per_group = masked_mean(ce, mask)
        loss = ce_loss = ce_per_group.mean()
        metrics = {"ce_loss": ce_loss, "accuracy": masked_mean(correct, mask).mean(), "mask_ratio": mask.float().mean()}
        metrics.update({f"ce_g{g}": value for g, value in enumerate(ce_per_group)})
        if repa is not None:
            metrics["repa_loss"] = repa.mean()
            loss = ce_loss + self.repa_loss_weight * metrics["repa_loss"]
        metrics["loss"] = loss
        for name, value in metrics.items():
            self.log(f"{stage}/{name}", value, on_step=stage == "train", on_epoch=True,
                     prog_bar=name in ("loss", "accuracy"), batch_size=len(mask))
        return {"loss": loss, "accuracy": metrics["accuracy"]}

    def on_before_optimizer_step(self, optimizer):
        """Log the gradient norm before clipping."""
        grads = [p.grad for p in self.maskgit_model.parameters() if p.grad is not None]
        if grads:
            norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)).float())
            self.log("train/grad_norm_preclip", norm, on_step=True, on_epoch=False, batch_size=1)

    def configure_optimizers(self):
        optimizer = get_optimizer([p for p in self.maskgit_model.parameters() if p.requires_grad], variant=self.config)
        max_steps = self.trainer.estimated_stepping_batches
        steps_per_epoch = int(max_steps / self.config.get("max_epoch", 1))
        scheduler = get_lr_scheduler(optimizer, max_steps=max_steps,
                                     variant={**self.config, "step_per_epoch_train": steps_per_epoch})
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    # ---- weight average ----

    def on_fit_start(self):
        if self.ema_decay > 0 and self.ema_updates < 0:
            self._start_ema()

    def on_train_start(self):
        self._last_step = self.trainer.global_step

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # With gradient accumulation only some batches take an optimizer step.
        if self.ema_decay > 0 and self.trainer.global_step != self._last_step:
            self._last_step = self.trainer.global_step
            self._update_ema()

    @torch.no_grad()
    def _start_ema(self):
        self.maskgit_ema.load_state_dict(self.maskgit_model.state_dict())
        self.ema_updates.fill_(0)

    @torch.no_grad()
    def _update_ema(self):
        for average, weight in zip(self.maskgit_ema.parameters(), self.maskgit_model.parameters()):
            average.lerp_(weight, 1.0 - self.ema_decay)
        self.ema_updates += 1

    def use_ema_weights(self):
        """Replace the weights by their moving average, for sampling. Returns the number of updates in it."""
        if self.ema_decay <= 0:
            raise ValueError("this model was trained without training.ema_decay: it has no averaged weights")
        if self.ema_updates < 0:
            raise ValueError("the averaged weights were never filled")
        self.maskgit_model.load_state_dict(self.maskgit_ema.state_dict())
        return int(self.ema_updates)

    # ---- images ----

    def attach_frozen_tokenizer(self, tokenizer):
        """Encode the images of every batch with `tokenizer` (dataset: image). It stays outside this module's
        parameters and checkpoints: it is never trained or saved, and every process loads it from the same file."""
        self.__dict__["tokenizer"] = tokenizer.eval().requires_grad_(False)

    @torch.no_grad()
    def tokens_from_images(self, images):
        """Token ids of images [B, C, H, W] in [0, 255], computed as tools/encode_imagenet.py does: in the tokenizer's
        precision, outside mixed precision."""
        if next(self.tokenizer.parameters()).device != images.device:
            self.tokenizer.to(images.device)
        with torch.autocast(device_type=images.device.type, enabled=False):
            return self.encode_images(images)

    @torch.no_grad()
    def encode_images(self, images):
        """Images [B, C, H, W] -> token ids [B, L]."""
        bits = self.tokenizer._encode_eval(images.to(self._tokenizer_dtype())) > 0
        return (bits.long() << self._bit_positions(images.device)).sum(dim=-1)

    @torch.no_grad()
    def decode_images(self, tokens):
        """Token ids [B, L] -> images [B, C, H, W]."""
        bits = (tokens.unsqueeze(-1) >> self._bit_positions(tokens.device)) & 1
        return self.tokenizer._decode_eval(bits.to(self._tokenizer_dtype()) * 2 - 1)

    def _bit_positions(self, device):
        return torch.arange(self.maskgit_model.bottleneck_dim, device=device)

    def _tokenizer_dtype(self):
        if self.tokenizer is None:
            raise RuntimeError("no tokenizer attached to this model")
        return next(self.tokenizer.parameters()).dtype
