import os
import pprint

from pytorch_lightning.callbacks import Callback
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.utilities import rank_zero_only
from pytorch_lightning.utilities.model_summary import ModelSummary


class WeightsCallback(Callback):
    """Logs a histogram of every parameter to TensorBoard every log_freq backward passes (rank 0 only)."""

    @rank_zero_only
    def __init__(self, log_freq, log_scalars=False):
        self.log_freq = log_freq
        self.timestep = -1
        self.log_scalars = log_scalars

    @rank_zero_only
    def on_after_backward(self, trainer, model):
        self.timestep += 1
        if self.timestep % self.log_freq != 0:
            return
        tb_logger = trainer.logger  # the trainer's first logger
        if not isinstance(tb_logger, TensorBoardLogger):
            print("The first logger is not a TensorBoardLogger. Skipping weights logging.")
            return
        for name, param_model in model.named_parameters():
            param = param_model.detach()
            tb_logger.experiment.add_histogram(f"model/{name}", param.data.cpu().numpy(), trainer.global_step)
            if self.log_scalars:
                model.log(f"model_l2/{name}", param.data.norm(2).item(), on_step=True, on_epoch=False)
                model.log(f"model_min/{name}", param.data.min().item(), on_step=True, on_epoch=False)
                model.log(f"model_max/{name}", param.data.max().item(), on_step=True, on_epoch=False)


def is_main_process(num_nodes=1):
    """Whether this process is rank 0, read from the environment: RANK when a launcher exports it (several nodes,
    or MASTER_ADDR set), otherwise the process the user started (the ranks Lightning spawns carry LOCAL_RANK)."""
    if num_nodes > 1:
        return "RANK" in os.environ and str(os.environ["RANK"]) == str(0)
    elif num_nodes == 1 and "MASTER_ADDR" in os.environ:
        return "RANK" in os.environ and str(os.environ["RANK"]) == str(0)
    else:
        return "MASTER_ADDR" not in os.environ and "LOCAL_RANK" not in os.environ


def summarise_model(model):
    pprint.pp(ModelSummary(model, max_depth=4))
