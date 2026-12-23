"""Training entry point for the tokenizer and the generator.

    python main.py --config labq/configs/<RUN_ID>/<stage>.yaml [--resume_checkpoint [path] | --overwrite]
"""
import datetime
import importlib
import inspect
import logging
import os

from omegaconf import OmegaConf

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from pytorch_lightning.strategies import DDPStrategy, SingleDeviceStrategy
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning import seed_everything
import torch

from labq.utils.experiment_utils import (
    is_main_process,
    summarise_model,
    WeightsCallback,
)
from config_utils import (
    create_final_config,
    print_config,
)
from labq.utils.run_layout import (
    GEN,
    bind_generator,
    build_layout,
    check_token_source,
    default_wandb_project,
    labq_root,
    resolve_resume,
    stage_root,
)

from labq.data_pipeline.images import ImageDataModule
from labq.data_pipeline.tokens import TokenDataModule
from labq.models.tokenizers.bittokenizer import load_tokenizer


# Every run family lives directly under one root: <ROOT>/<RUN_ID>/{tokenizer,gen,tokens,results},
# with the run ID and stage read off the config path (labq/utils/run_layout.py).
LOG_DIR = str(labq_root())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def instantiate_from_config(config, global_config=None):
    """Instantiate {target: "module.ClassName", params: {...}}.

    With global_config (models): params are merged into it and passed as the single `config` argument.
    Without (the loss): params are passed as keyword arguments.
    """
    if "target" not in config:
        raise KeyError("Expected key `target` to instantiate.")

    params = dict(config.get("params", {}))

    if global_config is not None:
        merged_config = OmegaConf.merge(global_config, params)
        return get_obj_from_str(config["target"])(config=merged_config)
    else:
        return get_obj_from_str(config["target"])(**params)


def get_num_gpu_devices(config):
    num_nodes = config["num_nodes"]
    gpu_devices = config["gpu_devices"]
    if num_nodes > 1:
        assert isinstance(gpu_devices, int), "When using multiple nodes, you must specify the number of GPU devices per node."
        total_gpu_count = gpu_devices * num_nodes
    else:
        total_gpu_count = len(gpu_devices) if isinstance(gpu_devices, list) else gpu_devices
    return total_gpu_count


def assert_valid_gpu_devices(gpu_devices):
    """The single_gpu strategy needs exactly one device."""
    if isinstance(gpu_devices, str):
        if ',' in gpu_devices:
            condition = len(gpu_devices.split(',')) == 1
        else:
            condition = int(gpu_devices) == 1
    elif isinstance(gpu_devices, list):
        condition = len(gpu_devices) == 1
    else:
        condition = int(gpu_devices) == 1

    assert condition, "If pl_dist_strategy is single_gpu, 'gpu_devices' must be int with value `1` or a list with length one."


def setup_wandb(config, run_name, stage, logger):
    """The wandb logger, or None when the config turns wandb off.

    Run name = "<RUN_ID>/<stage>" (from the layout). Project: the config's wandb_project, else
    $WANDB_PROJECT, else one project per stage type. Files go to $WANDB_DIR (default: the working directory).
    """
    if not getattr(config, 'wandb', True):
        logger.info("Wandb disabled, skipping wandb setup")
        return None

    logger.info(f"Setting up wandb with run name: {run_name}")

    project_name = (getattr(config, 'wandb_project', None) or os.environ.get("WANDB_PROJECT")
                    or default_wandb_project(stage))
    logger.info(f"Using wandb project: {project_name}")

    wandb_logger = WandbLogger(
        project=project_name,
        name=run_name,
        save_dir=os.environ.get("WANDB_DIR") or ".",
    )

    return wandb_logger


def experiment(config):
    num_nodes = config.get("num_nodes", 1)
    assert config.get("num_checkpoints", 1) > 0, "Must have at least one checkpoint to save"

    seed_everything(config.seed)

    # Global rank from the environment: RANK if the launcher exports it, else SLURM_PROCID, else 0.
    global_rank = int(
        os.environ.get('RANK',
        os.environ.get('SLURM_PROCID', 0))
    )
    # The config path is the run identity: configs/<RUN_ID>/tokenizer.yaml -> <ROOT>/<RUN_ID>/tokenizer/,
    # configs/<RUN_ID>/gen.yaml -> <ROOT>/<RUN_ID>/gen/. Every rank derives the same layout from the
    # same file. A re-run must say --resume_checkpoint or --overwrite rather than silently
    # clobbering a stage that already holds checkpoints.
    resume = config.get("resume_checkpoint") is not None
    overwrite = bool(config.get("overwrite", False))
    layout = build_layout(config.config_path, LOG_DIR)
    layout.prepare(is_rank_zero=is_main_process(num_nodes=num_nodes),
                   resume=resume, overwrite=overwrite)
    run_name = f"{layout.run_id}/{layout.stage}"
    logger.info(f"Run layout:\n{layout.describe()}")

    # A generator trains on its own run's tokenizer (<RUN_ID>/tokenizer) and on the tokens that
    # checkpoint encoded (<RUN_ID>/tokens/<ckpt-stem>/). Both are derived; tokenizer.ckpt_path /
    # token_dir in the config bind somewhere else explicitly. source.json must name the bound checkpoint.
    # A generator trained on images (dataset: image) needs the tokenizer but no token cache.
    gen_on_images = stage_root(layout.stage) == GEN and config.dataset == "image"
    if stage_root(layout.stage) == GEN:
        tok_cfg = config.get("tokenizer") or {}
        bound, token_dir = bind_generator(LOG_DIR, layout.run_id, tok_cfg.get("ckpt_path"), tok_cfg.get("epoch"),
                                          config.get("token_dir"), need_tokens=not gen_on_images)
        OmegaConf.update(config, "tokenizer.ckpt_path", str(bound), force_add=True)
        if gen_on_images:
            logger.info(f"Generator bound to tokenizer {bound}, which encodes the images of every batch")
        else:
            OmegaConf.update(config, "token_dir", str(token_dir), force_add=True)
            logger.info(f"Generator bound to tokenizer {bound}\n  tokens {token_dir}")
            check_token_source(token_dir, bound, layout.run_id)

    # The run's name and locations travel in the config: models can read them, and the saved config.yaml records them.
    config.run_name = run_name
    OmegaConf.update(config, "run_layout", layout.as_dict(), force_add=True)

    if is_main_process(num_nodes=num_nodes):
        print_config(config, title="Experiment Configuration")

    # wandb on rank 0 only, so the other ranks do not open runs of their own
    wandb_logger = setup_wandb(config, run_name, layout.stage, logger) if global_rank == 0 else None

    # TensorBoard writes to <stage>/logs
    tb_dir = str(layout.logs)
    os.makedirs(tb_dir, exist_ok=True)
    logger.info(f"Setting TensorBoard directory to {tb_dir}")
    tb_logger = TensorBoardLogger(save_dir=tb_dir, name="", version="")

    # REPA is optional: its targets in repa_dir are read only when maskgit.repa_loss_weight > 0
    if stage_root(layout.stage) == GEN and not float(config.maskgit.get("repa_loss_weight", 0.0)) > 0:
        OmegaConf.update(config, "repa_dir", None, force_add=True)

    tokenizer = None
    if gen_on_images:                              # generator on images: its frozen tokenizer encodes every batch
        if float(config.get("hflip_prob") or 0) > 0:
            raise ValueError("hflip_prob needs dataset: image_precompute (it reads the flipped token cache)")
        with torch.random.fork_rng(devices=[]):   # building it must not move the RNG: same seed, same generator
            tokenizer = load_tokenizer(config.tokenizer.ckpt_path)
        if tokenizer.qvae.bottleneck_dim != config.maskgit.bottleneck_dim:
            raise ValueError(f"maskgit.bottleneck_dim {config.maskgit.bottleneck_dim} differs from the "
                             f"{tokenizer.qvae.bottleneck_dim} bits per token of {config.tokenizer.ckpt_path}")
        dp = ImageDataModule(config, size=tokenizer.image_size, token_seq_len=tokenizer.num_tokens,
                             repa_dir=config.get("repa_dir"))
    elif config.dataset == "image":                # images listed in a metadata CSV: tokenizer training
        dp = ImageDataModule(config)
    elif config.dataset == "image_precompute":     # tokens pre-encoded by tools/encode_imagenet.py: generator training
        dp = TokenDataModule(config)
    else:
        raise ValueError(f"dataset must be 'image' or 'image_precompute', got {config.dataset!r}")

    # tf32 (default true): float32 matrix products and convolutions run in TF32 on GPUs that have it
    tf32 = config.get("tf32", True)
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32

    # The sequence length comes from the token files (or the tokenizer), so it never needs to be set by hand
    if hasattr(dp, 'token_seq_len') and dp.token_seq_len is not None:
        OmegaConf.update(config, "maskgit.image_seq_len", dp.token_seq_len, merge=True)
        logger.info(f"Auto-set maskgit.image_seq_len={dp.token_seq_len} from the "
                    f"{'tokenizer' if tokenizer is not None else 'token files'}")

    # The REPA teacher feature dim comes from the precomputed targets, so the projector's output
    # dim always matches them.
    if getattr(dp, 'repa_dim', None) is not None:
        OmegaConf.update(config, "maskgit.repa_target_dim", dp.repa_dim, merge=True)
        logger.info(f"Auto-set maskgit.repa_target_dim={dp.repa_dim} from repa files")

    # The resolved config (CLI overrides, bound tokenizer/tokens, data-derived values) lives beside
    # the checkpoints it produced, and the manifest appends this launch (stamp, job id, git sha,
    # mode), so every checkpoint stays traceable to the code and command that made it.
    models_dir = str(layout.models)
    if is_main_process(num_nodes=num_nodes):
        layout.snapshot_config(config)
        layout.write_manifest(config, resume=resume, overwrite=overwrite)
        logger.info(f"Saved resolved configuration to: {layout.config_file}")
        if wandb_logger:
            # Skip when the wandb run already carries its config (a resumed run)
            if "seed" in wandb_logger.experiment.config:
                print("Skipping wandb logging as it's already been done.")
            else:
                config_dict = OmegaConf.to_container(config, resolve=True)
                wandb_logger.experiment.config.update(config_dict)
                wandb_logger.experiment.config["output_dir"] = str(layout.stage_dir)
                wandb_logger.experiment.config["run_name"] = run_name

    model = instantiate_from_config(config.model, global_config=config)
    if tokenizer is not None:
        model.attach_frozen_tokenizer(tokenizer)

    # The loss is attached only if the config specifies one (tokenizer training)
    if hasattr(config, 'loss') and config.loss:
        loss = instantiate_from_config(config.loss)
        logger.info("Loss module instantiated from config")
        model.loss = loss
        logger.info("Loss module assigned to model")

    # load_checkpoint: start from the weights of a checkpoint (fresh optimizer and schedule)
    load_checkpoint_path = getattr(config, 'load_checkpoint', None)
    if load_checkpoint_path is not None:
        if os.path.exists(load_checkpoint_path):
            logger.info(f"Loading model from checkpoint: {load_checkpoint_path}")
            checkpoint = torch.load(load_checkpoint_path, map_location='cpu', weights_only=False)
            state_dict = checkpoint['state_dict']

            # reinit_discriminator: drop the checkpoint's discriminator weights, so the discriminator of
            # this run (possibly another type) starts from its own initialisation.
            if getattr(config, 'reinit_discriminator', False):
                disc_keys = [k for k in state_dict if k.startswith('loss.discriminator.')]
                for k in disc_keys:
                    del state_dict[k]
                logger.info(
                    f"reinit_discriminator=True: removed {len(disc_keys)} discriminator "
                    f"keys from checkpoint — discriminator will be freshly initialised."
                )

            # strict=False (added parts such as a new chain head start from their own init), so say what
            # was not loaded: a misnamed key would otherwise leave weights at random init without a word.
            result = model.load_state_dict(state_dict, strict=False)
            logger.info(f"load_checkpoint: {len(state_dict)} tensors in the file, "
                        f"{len(result.missing_keys)} model keys missing from it, "
                        f"{len(result.unexpected_keys)} file keys unused")
            for name, keys in (("missing", result.missing_keys), ("unused", result.unexpected_keys)):
                if keys:
                    logger.info(f"load_checkpoint {name} ({len(keys)}): " + ", ".join(keys[:40])
                                + (" ..." if len(keys) > 40 else ""))
            logger.info("Checkpoint loaded successfully")
        else:
            raise FileNotFoundError(f"Checkpoint file not found: {load_checkpoint_path}")

    if model.automatic_optimization:
        grad_clip_val = getattr(config, 'gradient_clipping', None)
        grad_clip_algo = "norm"
        logger.info(f"Automatic optimization: gradient clipping enabled (val={grad_clip_val}, algo={grad_clip_algo})")
    else:
        grad_clip_val = None
        grad_clip_algo = None
        logger.info("Manual optimization (tokenizer): gradient clipping disabled")

    strategy_str = config.pl_dist_strategy
    if strategy_str == "ddp":
        strategy = DDPStrategy(find_unused_parameters=config.get("find_unused_parameters", False), static_graph=False, timeout=datetime.timedelta(seconds=3600))
    elif strategy_str == "single_gpu":
        assert_valid_gpu_devices(config.gpu_devices)
        strategy = SingleDeviceStrategy(device="cuda:0")
    elif strategy_str == "cpu":
        strategy = SingleDeviceStrategy(device="cpu")
    else:
        raise NotImplementedError(f"pl_dist_strategy {strategy_str} not implemented")

    checkpoint_dir = models_dir
    logger.info(f"Setting checkpoints path to {checkpoint_dir}")
    save_n_every_epoch = config.max_epoch // config.get('num_checkpoints', 1)
    # Lightning's default names: epoch=<E>-step=<S>.ckpt + last.ckpt. enable_version_counter=False:
    # on resume Lightning would otherwise write last-v1.ckpt and leave last.ckpt stale, but
    # last.ckpt is what a resume and the generator's tokenizer binding both read.
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir, save_top_k=config.get('num_checkpoints', 1),
        every_n_epochs=save_n_every_epoch, save_last=True, monitor="epoch",
        enable_version_counter=False,
    )

    progress_bar = TQDMProgressBar(refresh_rate=1)
    lr_monitor = LearningRateMonitor(logging_interval="step", log_momentum=False)

    callbacks_to_use = [checkpoint_callback, lr_monitor, progress_bar]
    # Optional extra checkpoints inside an epoch, all kept: epoch=<E>-step=<S>.ckpt every N global steps
    # (with the tokenizer's two optimizers both stepping each batch, N global steps = N/2 batches).
    every_steps = int(config.get('checkpoint_every_n_steps', 0) or 0)
    if every_steps > 0:
        callbacks_to_use.append(ModelCheckpoint(
            dirpath=checkpoint_dir, every_n_train_steps=every_steps, save_top_k=-1,
            save_last=False, enable_version_counter=False,
        ))
        logger.info(f"Also saving a checkpoint every {every_steps} global steps (all kept)")
    weight_freq = getattr(config, 'weight_logging_freq', 0)
    if weight_freq > 0:
        callbacks_to_use.append(WeightsCallback(weight_freq))

    loggers_to_use = [tb_logger]
    if wandb_logger:
        loggers_to_use.append(wandb_logger)

    num_gpu_devices = get_num_gpu_devices(config)
    num_gpu_devices_per_node = num_gpu_devices // num_nodes
    logger.info(f"num_gpu_devices={num_gpu_devices}")

    precision = "16-mixed" if getattr(config, 'mixed_precision', False) else 32
    if getattr(config, 'bfloat', False):
        precision = "bf16-mixed"
    # no mixed precision on the CPU
    if strategy_str == "cpu":
        precision = 32
        logger.info("Using CPU, setting precision to 32")
    logger.info(f"precision={precision}")

    print('----------------------------------------------------------------------')
    print(f"available devices: {torch.cuda.is_available()}")
    print(f"Using strategy: {strategy_str} with {num_nodes} nodes")
    print(f"Using {num_gpu_devices_per_node} GPUs")
    print('----------------------------------------------------------------------')

    trainer = pl.Trainer(
        default_root_dir=str(layout.stage_dir),  # nothing (e.g. lightning_logs/) escapes the run
        max_epochs=config.max_epoch,
        accelerator="gpu" if torch.cuda.is_available() and strategy_str != "cpu" else "cpu",
        devices=num_gpu_devices_per_node,
        num_nodes=num_nodes,
        strategy=strategy,
        accumulate_grad_batches=getattr(config, 'gradient_accumulation', 1),
        gradient_clip_val=grad_clip_val,
        gradient_clip_algorithm=grad_clip_algo,
        precision=precision,
        logger=loggers_to_use,
        callbacks=callbacks_to_use,
        log_every_n_steps=getattr(config, 'log_every_n_steps', 1),
        limit_val_batches=getattr(config, 'steps_per_epoch_val', None),
        limit_train_batches=getattr(config, 'steps_per_epoch_train', None),
    )

    if is_main_process(num_nodes=num_nodes):
        summarise_model(model)

    # Resume: bare --resume_checkpoint continues this stage from its own last.ckpt (fresh if there
    # is none yet, so a first launch and its continuations share one command); a typed path must exist.
    run_resume = resolve_resume(layout, config.get("resume_checkpoint"))
    if run_resume:
        logger.info(f"RESUMING {run_name} FROM {run_resume}")

    # torch>=2.6 defaults torch.load to weights_only=True, which cannot read the numpy scalars the
    # optimizer/scheduler states carry. Older Lightning has no such argument, so it is passed only
    # where it exists.
    fit_kwargs = ({"weights_only": False}
                  if "weights_only" in inspect.signature(pl.Trainer.fit).parameters else {})
    trainer.fit(model, datamodule=dp, ckpt_path=run_resume, **fit_kwargs)


if __name__ == "__main__":
    config = create_final_config()
    experiment(config)
