"""Optimizer and learning-rate schedule, built from a config's optim_spec and lr_spec."""
import numpy as np
import torch


def resolve_schedule_param(value, steps_per_epoch):
    """A schedule length or step: a number of optimizer steps, or a string such as "3ep" / "0.5ep" for epochs."""
    value_str = str(value).strip()
    if value_str.endswith("ep"):
        return int(float(value_str[:-2]) * steps_per_epoch)
    return float(value) if isinstance(value, str) else value


def get_sqrt_cooldown_lr_scheduler(optimizer, max_steps, lr_spec, variant):
    """Linear warmup over warmup_steps, constant LR until cooldown_start, then a square-root decay to ~0 over
    cooldown_steps.

    schedule_offset / rewarm_steps: for a stage that continues another run's schedule from its weights (load_checkpoint,
    so a fresh optimizer). Step s of this stage takes that run's LR at step s + schedule_offset, ramped up linearly over
    the first rewarm_steps because the AdamW moments start from zero.
    """
    steps_per_epoch = max_steps / variant.get("max_epoch", 1)
    warmup_steps = resolve_schedule_param(lr_spec.get("warmup_steps", 0), steps_per_epoch)
    cooldown_start = resolve_schedule_param(lr_spec["cooldown_start"], steps_per_epoch)
    cooldown_steps = resolve_schedule_param(lr_spec["cooldown_steps"], steps_per_epoch)

    offset = resolve_schedule_param(lr_spec.get("schedule_offset", 0), steps_per_epoch)
    rewarm = resolve_schedule_param(lr_spec.get("rewarm_steps", 0), steps_per_epoch)
    if offset < 0 or rewarm < 0:
        raise ValueError(f"schedule_offset ({offset}) and rewarm_steps ({rewarm}) must not be negative")

    def factor(step):
        if step < cooldown_start:
            return min((step + 1) / warmup_steps, 1) if warmup_steps else 1
        # ends at 1e-20 instead of 0; max() keeps the factor from turning negative after the decay
        return 1e-20 + max(0.0, 1 - np.sqrt((step - cooldown_start) / cooldown_steps))

    if offset == 0 and rewarm == 0:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def continued(step):
        return factor(step + offset) * (min((step + 1) / rewarm, 1) if rewarm else 1)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, continued)


def get_lr_scheduler(optimizer, max_steps, variant):
    """The schedule of variant["lr_spec"]. max_steps counts optimizer steps (trainer.estimated_stepping_batches,
    which already accounts for gradient accumulation)."""
    lr_spec = variant["lr_spec"]
    if lr_spec["lr_schedule"] != "sqrt_cooldown":
        raise NotImplementedError(f"Unknown lr_schedule {lr_spec['lr_schedule']!r}: only 'sqrt_cooldown' exists")
    return get_sqrt_cooldown_lr_scheduler(optimizer, max_steps, lr_spec, variant)


def get_optimizer(parameters, variant):
    """AdamW with lr, eps, beta1, beta2 of lr_spec and weight_decay of optim_spec."""
    optim_spec, lr_spec = variant["optim_spec"], variant["lr_spec"]
    if optim_spec["optimizer"] != "adamw":
        raise NotImplementedError(f"Unknown optimizer {optim_spec['optimizer']!r}: only 'adamw' exists")
    return torch.optim.AdamW(parameters, lr=lr_spec["lr"], weight_decay=optim_spec["weight_decay"],
                             eps=lr_spec.get("eps", 1e-8), betas=(lr_spec.get("beta1", 0.9), lr_spec.get("beta2", 0.999)))
