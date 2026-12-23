"""Training configuration: a YAML file, overridden by the command-line flags that were actually given."""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


class ConfigManager:
    """Loads the config file, merges the command-line overrides into it and validates the result."""

    MODE_KEYS = ("resume_checkpoint", "overwrite")

    def __init__(self):
        self.parser = self._create_argument_parser()

    def _create_argument_parser(self) -> argparse.ArgumentParser:
        """Every flag defaults to None, so only flags given on the command line override the config."""
        parser = argparse.ArgumentParser(
            description="LABQ training",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )

        parser.add_argument(
            "--config", "-c",
            type=str,
            required=True,
            help="Path to the configuration file (YAML format)"
        )

        # Experiment settings
        parser.add_argument("--seed", type=int, default=None,
                          help="Random seed")
        parser.add_argument("--wandb", action="store_true", default=None,
                          help="Enable wandb logging")
        parser.add_argument("--no-wandb", dest="wandb", action="store_false", default=None,
                          help="Disable wandb logging")
        parser.add_argument("--wandb_project", type=str, default=None,
                          help="Wandb project name")

        # Training settings
        parser.add_argument("--batch_size", type=int, default=None,
                          help="Batch size")
        parser.add_argument("--max_epoch", type=int, default=None,
                          help="Maximum number of epochs")
        parser.add_argument("--num_workers", type=int, default=None,
                          help="Number of data loader workers")
        parser.add_argument("--gradient_clipping", type=float, default=None,
                          help="Gradient clipping value")
        parser.add_argument("--gradient_accumulation", type=int, default=None,
                          help="Gradient accumulation steps")

        # Model settings
        parser.add_argument("--model_type", type=str, default=None,
                          help="Model type")
        parser.add_argument("--load_checkpoint", type=str, default=None,
                          help="Path to checkpoint to load")
        # Run mode flags (the YAML defines the run; these only say how to enter its directory).
        parser.add_argument("--resume_checkpoint", type=str, nargs="?", const="last",
                          default=None,
                          help="Resume training. Bare: this stage's own last.ckpt (fresh if none). "
                               "With a path: resume from that checkpoint instead.")
        parser.add_argument("--overwrite", action="store_true", default=None,
                          help="Discard the checkpoints of an existing stage directory and start fresh")

        # Data settings
        parser.add_argument("--dataset", type=str, default=None,
                          help="Dataset name")
        parser.add_argument("--data_dir", type=str, default=None,
                          help="Data directory path")
        parser.add_argument("--meta_dir_train", type=str, default=None,
                          help="Training metadata CSV")
        parser.add_argument("--meta_dir_val", type=str, default=None,
                          help="Validation metadata CSV")

        # Distributed training
        parser.add_argument("--num_nodes", type=int, default=None,
                          help="Number of nodes")
        parser.add_argument("--pl_dist_strategy", type=str, default=None,
                          help="PyTorch Lightning distribution strategy: ddp, single_gpu or cpu")

        # Hardware settings
        parser.add_argument("--gpu_devices", type=int, default=None,
                          help="GPU devices to use")
        parser.add_argument("--mixed_precision", action="store_true", default=None,
                          help="Enable mixed precision")
        parser.add_argument("--no-mixed_precision", dest="mixed_precision",
                          action="store_false", default=None,
                          help="Disable mixed precision")
        parser.add_argument("--bfloat", action="store_true", default=None,
                          help="Use bfloat16 precision")
        parser.add_argument("--no-bfloat", dest="bfloat", action="store_false", default=None,
                          help="Don't use bfloat16 precision")

        # Logging and checkpointing (output paths come from the run layout, never from flags)
        parser.add_argument("--num_checkpoints", type=int, default=None,
                          help="Number of checkpoints to save")
        parser.add_argument("--log_every_n_steps", type=int, default=None,
                          help="Log every N steps")
        parser.add_argument("--weight_logging_freq", type=int, default=None,
                          help="Weight logging frequency")

        parser.add_argument("--steps_per_epoch_train", type=int, default=None,
                          help="Limit on the training batches per epoch")
        parser.add_argument("--steps_per_epoch_val", type=int, default=None,
                          help="Limit on the validation batches per epoch")

        return parser

    def load_config_file(self, config_path: Union[str, Path]) -> DictConfig:
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        try:
            config = OmegaConf.load(config_path)
            logger.info(f"Loaded configuration from: {config_path}")
            return config
        except Exception as e:
            raise ValueError(f"Failed to load configuration file {config_path}: {e}")

    def _filter_none_values(self, args: argparse.Namespace) -> Dict[str, Any]:
        return {k: v for k, v in vars(args).items() if v is not None}

    def _merge_configs(self, base_config: DictConfig, args_dict: Dict[str, Any]) -> DictConfig:
        merged_config = OmegaConf.create(base_config)

        overrides_applied = []
        overrides_failed = []

        for key, value in args_dict.items():
            if key == "config":
                continue
            try:
                original_value = OmegaConf.select(merged_config, key)

                if original_value is not None:
                    OmegaConf.update(merged_config, key, value, merge=False)
                    overrides_applied.append(f"{key}: {original_value} -> {value}")
                else:
                    OmegaConf.update(merged_config, key, value, merge=False)
                    overrides_applied.append(f"{key}: <new> -> {value}")

            except Exception as e:
                overrides_failed.append(f"{key}: {e}")

        if overrides_applied:
            logger.info("Command-line overrides applied:")
            for override in overrides_applied:
                logger.info(f"  {override}")

        if overrides_failed:
            logger.warning("Some command-line overrides failed:")
            for failure in overrides_failed:
                logger.warning(f"  {failure}")

        return merged_config

    def _apply_defaults(self, config: DictConfig) -> DictConfig:
        defaults = {
            "num_checkpoints": 5,
            "wandb": True,
        }

        applied_defaults = []
        for key, default_value in defaults.items():
            if OmegaConf.select(config, key) is None:
                OmegaConf.update(config, key, default_value)
                applied_defaults.append(f"{key}={default_value}")

        if applied_defaults:
            logger.info(f"Applied defaults: {', '.join(applied_defaults)}")

        return config

    def _validate_config(self, config: DictConfig) -> None:
        """Raise ValueError when a required field is missing or invalid."""
        required_fields = {
            "model_type": {"type": str, "description": "Model architecture type"},
            "dataset": {"type": str, "description": "Dataset name"},
            "batch_size": {"type": int, "min": 1, "description": "Training batch size"},
            "max_epoch": {"type": int, "min": 1, "description": "Maximum training epochs"},
            "seed": {"type": int, "min": 0, "description": "Random seed"},
        }

        missing_fields = []
        for field, constraints in required_fields.items():
            value = OmegaConf.select(config, field)
            if value is None:
                missing_fields.append(f"{field} ({constraints['description']})")

        if missing_fields:
            raise ValueError(
                f"Missing required configuration fields:\n" +
                "\n".join(f"  - {field}" for field in missing_fields)
            )

        validation_errors = []
        for field, constraints in required_fields.items():
            value = OmegaConf.select(config, field)
            if value is None:
                continue

            expected_type = constraints["type"]
            if not isinstance(value, expected_type):
                validation_errors.append(
                    f"{field}: expected {expected_type.__name__}, got {type(value).__name__}"
                )
                continue

            if "min" in constraints and value < constraints["min"]:
                validation_errors.append(
                    f"{field}: must be >= {constraints['min']}, got {value}"
                )

        if OmegaConf.select(config, "pl_dist_strategy") == "single_gpu":
            gpu_devices = OmegaConf.select(config, "gpu_devices")
            if gpu_devices is not None:
                try:
                    if isinstance(gpu_devices, str) and "," in gpu_devices:
                        device_count = len(gpu_devices.split(","))
                    else:
                        device_count = int(gpu_devices)

                    if device_count != 1:
                        validation_errors.append(
                            f"pl_dist_strategy='single_gpu' requires gpu_devices=1, got {gpu_devices}"
                        )
                except (ValueError, TypeError):
                    validation_errors.append(f"Invalid gpu_devices format: {gpu_devices}")

        if validation_errors:
            raise ValueError(
                f"Configuration validation errors:\n" +
                "\n".join(f"  - {error}" for error in validation_errors)
            )

        logger.info("Configuration validation passed")

    def create_final_config(self, additional_args: Optional[List[str]] = None) -> DictConfig:
        logger.info("Creating final configuration...")

        if additional_args is not None:
            args = self.parser.parse_args(additional_args)
        else:
            args = self.parser.parse_args()

        if not args.config:
            self.parser.error("the following arguments are required: --config/-c")

        config_path = args.config

        base_config = self.load_config_file(config_path)

        # A launched config is frozen; whether a launch continues or replaces its run is
        # decided per launch on the command line, never inside the YAML.
        in_yaml = [k for k in self.MODE_KEYS if OmegaConf.select(base_config, k) is not None]
        if in_yaml:
            raise ValueError(f"{config_path} sets {in_yaml}; pass these on the command line "
                             f"(--resume_checkpoint [path] | --overwrite), not in the config.")

        args_dict = self._filter_none_values(args)
        merged_config = self._merge_configs(base_config, args_dict)
        merged_config = self._apply_defaults(merged_config)

        self._validate_config(merged_config)

        # The run layout derives the run ID and stage from this path
        # (configs/<RUN_ID>/<stage>[_<variant>].yaml), and the resolved config.yaml saved
        # beside the checkpoints records its own origin.
        merged_config.config_path = str(config_path)

        logger.info("Final configuration created successfully")
        return merged_config


def create_final_config(additional_args: Optional[List[str]] = None) -> DictConfig:
    """The config of this launch: the --config file with the command-line overrides applied (sys.argv, or
    additional_args when given)."""
    manager = ConfigManager()
    return manager.create_final_config(additional_args)


def print_config(config: DictConfig, title: str = "Configuration") -> None:
    print(f"\n{'=' * 80}")
    print(f"{title:^80}")
    print(f"{'=' * 80}")
    print(OmegaConf.to_yaml(config))
    print(f"{'=' * 80}\n")
