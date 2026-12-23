"""Images listed in a metadata CSV: the tokenizer's training data, the generator's with dataset: image, and the input
of the token and REPA encoders."""
import os
from functools import partial

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from PIL import Image
from pytorch_lightning.utilities import rank_zero_only
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2


@rank_zero_only
def print0(*args, **kwargs):
    """print, on rank 0 only."""
    print(*args, **kwargs)


def read_meta(meta_path, nrows=None):
    """The metadata CSV (its first nrows rows): `videoid` = file path relative to the data directory, `name` = class."""
    return pd.read_csv(meta_path, nrows=nrows, on_bad_lines="skip", encoding="ISO-8859-1", engine="python", sep=",")


def class_mapping(metadata):
    """Class name -> index, in the sorted order of the names."""
    return {name: idx for idx, name in enumerate(sorted(metadata["name"].unique()))}


def worker_init_fn(_):
    """Re-seed numpy in a DataLoader worker from its current state plus the worker id."""
    worker_id = torch.utils.data.get_worker_info().id
    return np.random.seed(np.random.get_state()[1][0] + worker_id)


class CsvImageDataset(Dataset):
    """The images of a metadata CSV: {"images": float [3, H, W] in [0, 255] at the file's size, "paths": absolute
    path, "labels": class index}, plus "repa_feat", the image's REPA target from repa_dir/<videoid>.pt
    (tools/encode_repa_targets.py), when repa_dir is set.

    A sample whose image or REPA target is missing is replaced by another random image when skip_missing_files is
    set, and stops the run otherwise. An unreadable file always stops it.
    """

    def __init__(self, data_dir, meta_path, skip_missing_files=True, repa_dir=None):
        self.data_dir = data_dir
        self.meta_path = meta_path
        self.skip_missing_files = skip_missing_files
        self.repa_dir = repa_dir
        metadata = read_meta(meta_path)
        self.class_to_idx = class_mapping(metadata)
        self.metadata = metadata.dropna()
        print0(f"[CsvImageDataset] {len(self.metadata)} images of {meta_path} in {data_dir}")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        path = os.path.join(self.data_dir, str(row["videoid"]))
        repa_path = os.path.join(self.repa_dir, str(row["videoid"]) + ".pt") if self.repa_dir else None
        missing = [p for p in (path, repa_path) if p is not None and not os.path.isfile(p)]
        if missing:
            if not self.skip_missing_files:
                raise FileNotFoundError(f"{missing[0]}, listed in {self.meta_path}, does not exist")
            print0(f"[CsvImageDataset] missing {missing[0]}: drawing another image")
            return self[np.random.choice(len(self))]
        image = torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1).float()
        sample = {"images": image, "paths": path, "labels": self.class_to_idx.get(row["name"], 0)}
        if repa_path is not None:
            sample["repa_feat"] = torch.load(repa_path, weights_only=True)["repa_feat"]
        return sample


def collate_images(samples, size):
    """Resize the short side and centre-crop every image to size = (height, width).
    Returns {"images": float [B, 3, height, width] in [0, 255], "paths": list, "labels": LongTensor [B]}, and
    "repa_feat" [B, L, C] when the samples carry REPA targets."""
    height, width = size
    transform = v2.Compose([v2.Resize(height, antialias=True), v2.CenterCrop((height, width))])
    batch = {"images": torch.stack([transform(s["images"]) for s in samples]),
             "paths": [s["paths"] for s in samples],
             "labels": torch.tensor([s["labels"] for s in samples], dtype=torch.long)}
    if "repa_feat" in samples[0]:
        batch["repa_feat"] = torch.stack([s["repa_feat"] for s in samples])
    return batch


class ImageDataModule(pl.LightningDataModule):
    """Loaders of training images. Reads from the training config: data_dir, meta_dir_train, meta_dir_val (optional),
    batch_size, num_workers and skip_missing_files (default true).

    The tokenizer's images take their size from image_size_per_y_axis / image_size_per_x_axis. A generator trained
    on images (dataset: image) passes its tokenizer's image size and tokens per image (token_seq_len) instead, and
    repa_dir for REPA targets; repa_dim is then read from the first of them.
    """

    def __init__(self, config, size=None, token_seq_len=None, repa_dir=None):
        super().__init__()
        self.config = config
        self.size = tuple(size) if size is not None else (config.image_size_per_y_axis, config.image_size_per_x_axis)
        self.token_seq_len = token_seq_len
        self.repa_dir = repa_dir
        self.repa_dim = self._peek_repa_dim() if repa_dir else None
        self.train_set = self.val_set = None

    def _peek_repa_dim(self) -> int:
        """The REPA feature dim, from the target of the first train-CSV image that has one. Its length must equal the
        tokens per image, since the loss pairs teacher features and tokens one to one."""
        for vid in read_meta(self.config.meta_dir_train, nrows=64).dropna()["videoid"].astype(str):
            fp = os.path.join(self.repa_dir, vid + ".pt")
            if os.path.isfile(fp):
                feat = torch.load(fp, weights_only=True)["repa_feat"]
                if feat.shape[0] != self.token_seq_len:
                    raise ValueError(f"REPA target {fp} has {feat.shape[0]} positions for {self.token_seq_len} tokens "
                                     f"per image: re-run tools/encode_repa_targets.py with --grid "
                                     f"{int(round(self.token_seq_len ** 0.5))}")
                print0(f"[ImageDataModule] REPA feature dim {feat.shape[1]}, read from {fp}")
                return int(feat.shape[1])
        raise RuntimeError(f"None of the first images of {self.config.meta_dir_train} has a REPA target "
                           f"<repa_dir>/<videoid>.pt in repa_dir={self.repa_dir}.")

    def setup(self, stage=None):
        skip = self.config.get("skip_missing_files", True)
        self.train_set = CsvImageDataset(self.config.data_dir, self.config.meta_dir_train, skip, self.repa_dir)
        if self.config.get("meta_dir_val"):
            self.val_set = CsvImageDataset(self.config.data_dir, self.config.meta_dir_val, skip, self.repa_dir)

    def _loader(self, dataset, shuffle, prefetch_factor):
        workers = self.config.num_workers
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=shuffle, num_workers=workers,
                          collate_fn=partial(collate_images, size=self.size), pin_memory=True,
                          worker_init_fn=worker_init_fn, persistent_workers=workers > 0,
                          prefetch_factor=prefetch_factor if workers > 0 else None)

    def train_dataloader(self):
        return self._loader(self.train_set, shuffle=True, prefetch_factor=10)

    def val_dataloader(self):
        return None if self.val_set is None else self._loader(self.val_set, shuffle=False, prefetch_factor=1)
