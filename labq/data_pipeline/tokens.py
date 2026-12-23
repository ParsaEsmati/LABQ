"""Pre-encoded tokens (encode_imagenet.py) for generator training, with optional REPA targets and flipped tokens."""
import json
import os

import numpy as np
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset

from labq.data_pipeline.images import class_mapping, print0, read_meta, worker_init_fn
from labq.data_pipeline.token_pack import TokenPack
from labq.utils.run_layout import read_token_source


class TokenDataset(Dataset):
    """Token files written by encode_imagenet.py, addressed by the meta CSV's videoid:

        token_dir/<videoid>.pt   {"tokens": LongTensor [L], "z_features": HalfTensor [L, D] or absent, "class_idx": int}

    Returns {"tokens", "labels", "z_features", "repa_feat"}. With repa_dir set, repa_feat is the image's teacher
    features from repa_dir/<videoid>.pt (encode_repa_targets.py); otherwise None. With hflip_prob > 0, a sample's
    tokens are those of the mirrored image with that probability, read from hflip_token_dir.

    A sample whose token or REPA file is missing is replaced by another random image when skip_missing_files is set
    (at most MAX_RESAMPLES times in a row), and stops the run otherwise. An unreadable file always stops it.
    """

    MAX_RESAMPLES = 100

    def __init__(self, token_dir, meta_path, skip_missing_files=True, repa_dir=None, hflip_token_dir=None,
                 hflip_prob=0.0):
        self.token_dir = token_dir
        self.meta_path = meta_path
        self.repa_dir = repa_dir
        self.skip_missing_files = skip_missing_files
        metadata = read_meta(meta_path)
        self.class_to_idx = class_mapping(metadata)
        self.metadata = metadata.dropna()
        print0(f"[TokenDataset] {len(self.metadata)} images of {meta_path}, tokens in {token_dir}"
               + (f", REPA targets in {repa_dir}" if repa_dir else ""))
        self._setup_hflip(hflip_token_dir, hflip_prob)

    # Horizontal-flip augmentation: with probability hflip_prob a sample's tokens are those of the mirrored image,
    # read from the packed cache that encode_imagenet.py --hflip wrote with the same tokenizer. Mirroring the token
    # grid instead would be wrong: a code describes its patch with a left-right orientation.
    HFLIP_MIN_COVERAGE = 0.999

    def _setup_hflip(self, hflip_token_dir, hflip_prob):
        self.hflip_prob = float(hflip_prob or 0.0)
        self._hflip_pack = None
        self._hflip_rows = None
        if self.hflip_prob == 0.0:
            return
        if not 0.0 < self.hflip_prob <= 1.0:
            raise ValueError(f"hflip_prob must lie in [0, 1], got {self.hflip_prob}")
        if not hflip_token_dir:
            raise ValueError(f"hflip_prob {self.hflip_prob} needs hflip_token_dir (encode_imagenet.py --hflip)")
        if self.repa_dir:
            raise ValueError("hflip_prob > 0 with repa_dir set: the REPA targets were computed for the unflipped "
                             "images only. Turn REPA off (no repa_dir) or encode flipped targets first.")
        pack = TokenPack(hflip_token_dir)
        rows = pack.rows_for(self.metadata["videoid"].astype(str))
        coverage = float((rows >= 0).mean()) if len(rows) else 0.0
        if coverage < self.HFLIP_MIN_COVERAGE:
            raise ValueError(f"{hflip_token_dir} holds flipped tokens for only {coverage:.2%} of the "
                             f"{len(rows)} images of {self.meta_path}; it must cover them (same CSV videoids).")
        own, flipped = read_token_source(self.token_dir), read_token_source(hflip_token_dir)
        if own and flipped:
            if not flipped.get("hflip"):
                raise ValueError(f"{hflip_token_dir}/source.json does not say hflip: not a flipped cache")
            for key in ("tokenizer_name", "tokenizer_bytes"):
                if own.get(key) != flipped.get(key):
                    raise ValueError(f"{hflip_token_dir} was encoded by another tokenizer than {self.token_dir} "
                                     f"({key}: {flipped.get(key)} vs {own.get(key)})")
        else:
            print0(f"[TokenDataset] no source.json in {'token_dir' if not own else 'hflip_token_dir'}: cannot "
                   f"check that both caches come from the same tokenizer.")
        self._hflip_pack, self._hflip_rows = pack, rows
        print0(f"[TokenDataset] hflip_prob={self.hflip_prob} from {hflip_token_dir}: {len(pack)} flipped rows, "
               f"{pack.seq_len} tokens, covers {coverage:.2%}")

    def _flipped_tokens(self, idx):
        """The mirrored image's tokens for metadata row idx when this draw is a flip, else None. Uses torch's RNG,
        which DataLoader seeds per worker and per epoch."""
        if self._hflip_rows is None:
            return None
        row = int(self._hflip_rows[idx])
        if row < 0 or torch.rand(()).item() >= self.hflip_prob:
            return None
        return torch.from_numpy(self._hflip_pack.get(row))

    def token_path(self, idx):
        return os.path.join(self.token_dir, str(self.metadata.iloc[idx]["videoid"]) + ".pt")

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        for _ in range(self.MAX_RESAMPLES + 1):
            row = self.metadata.iloc[idx]
            label = self.class_to_idx.get(row["name"], 0)
            flipped = self._flipped_tokens(idx)
            if flipped is not None:
                return {"tokens": flipped, "labels": label, "z_features": None, "repa_feat": None}

            token_fp = self.token_path(idx)
            repa_fp = os.path.join(self.repa_dir, str(row["videoid"]) + ".pt") if self.repa_dir else None
            missing = [fp for fp in (token_fp, repa_fp) if fp is not None and not os.path.isfile(fp)]
            if not missing:
                return self._load(token_fp, repa_fp, label)
            if not self.skip_missing_files:
                raise FileNotFoundError(f"{missing[0]} does not exist")
            print0(f"[TokenDataset] missing {missing[0]}: drawing another image")
            idx = np.random.choice(len(self))
        raise RuntimeError(f"[TokenDataset] {self.MAX_RESAMPLES + 1} images in a row had missing files; the caches "
                           f"must hold <dir>/<videoid>.pt for the videoids of {self.meta_path}.")

    def _load(self, token_fp, repa_fp, label):
        data = torch.load(token_fp, weights_only=True)
        tokens = data["tokens"]                                                    # [L] int64
        z_features = data.get("z_features")                                       # [L, D] float16 or None
        if self._hflip_rows is not None:
            z_features = None               # the flipped cache has none: keep every batch the same
        repa_feat = None
        if repa_fp is not None:
            repa_feat = torch.load(repa_fp, weights_only=True)["repa_feat"]       # [L, C] float16
            if repa_feat.ndim != 2 or repa_feat.shape[0] != tokens.shape[0]:
                raise ValueError(f"REPA target {repa_fp} {tuple(repa_feat.shape)} does not match the "
                                 f"{tokens.shape[0]} tokens of {token_fp}")
        return {"tokens": tokens, "labels": label, "z_features": z_features, "repa_feat": repa_feat}


def collate_tokens(samples):
    tokens = torch.stack([s["tokens"] for s in samples])                 # [B, L]
    labels = torch.tensor([s["labels"] for s in samples], dtype=torch.long)  # [B]
    z_list = [s["z_features"] for s in samples]
    z_features = torch.stack(z_list) if all(z is not None for z in z_list) else None  # [B, L, D] or None
    r_list = [s.get("repa_feat") for s in samples]
    n_repa = sum(r is not None for r in r_list)
    if 0 < n_repa < len(r_list):
        raise RuntimeError(f"REPA targets for only {n_repa} of {len(r_list)} samples in a batch; with REPA on "
                           f"every sample must carry its own target.")
    repa_feat = torch.stack(r_list) if n_repa else None                  # [B, L, C] or None
    return {"tokens": tokens, "labels": labels, "z_features": z_features, "repa_feat": repa_feat}


class TokenDataModule(pl.LightningDataModule):
    """Loaders of pre-encoded tokens for generator training (no images, no tokenizer). Reads from the training
    config: token_dir, meta_dir_train, meta_dir_val (optional), repa_dir (optional), hflip_token_dir and hflip_prob
    (optional, training set only), batch_size, num_workers and skip_missing_files (default true)."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_dir = config.token_dir
        self.repa_dir = config.get("repa_dir")
        self.train_meta_path = config.meta_dir_train
        self.hflip_token_dir = config.get("hflip_token_dir")
        self.hflip_prob = float(config.get("hflip_prob") or 0.0)
        self.train_set = self.val_set = None

        self.token_seq_len = self._peek_token_seq_len()
        self.repa_dim = self._peek_repa_dim() if self.repa_dir else None
        if self.hflip_prob > 0:
            if not self.hflip_token_dir:
                raise ValueError(f"hflip_prob {self.hflip_prob} needs hflip_token_dir")
            flip_len = TokenPack(self.hflip_token_dir).seq_len
            if flip_len != self.token_seq_len:
                raise ValueError(f"flipped tokens have {flip_len} tokens per image, the token cache "
                                 f"{self.token_seq_len}: {self.hflip_token_dir} is not this tokenizer's cache")

    def _first_videoids(self):
        return read_meta(self.train_meta_path, nrows=64).dropna()["videoid"].astype(str)

    def _peek_token_seq_len(self) -> int:
        """The sequence length, from the token file of the first train-CSV image that has one. It is read by the
        loader's own path <token_dir>/<videoid>.pt, so a cache in another layout fails here."""
        for vid in self._first_videoids():
            fp = os.path.join(self.token_dir, vid + ".pt")
            if os.path.isfile(fp):
                seq_len = int(torch.load(fp, weights_only=True)["tokens"].shape[0])
                print0(f"[TokenDataModule] {seq_len} tokens per image, read from {fp}")
                return seq_len
        raise RuntimeError(f"None of the first images of {self.train_meta_path} has a token file "
                           f"<token_dir>/<videoid>.pt in token_dir={self.token_dir}.")

    def _peek_repa_dim(self) -> int:
        """The teacher feature dim, from the REPA target of the first train-CSV image that has tokens.

        It is read by the loader's own path (<repa_dir>/<videoid>.pt, the token cache's layout), so a cache
        written under another root fails here instead of being missed for every sample. Also checks that the
        teacher grid matches the token grid, since the loss pairs teacher and generator tokens 1:1.
        """
        for vid in self._first_videoids():
            token_fp = os.path.join(self.token_dir, vid + ".pt")
            if not os.path.isfile(token_fp):
                continue
            repa_fp = os.path.join(self.repa_dir, vid + ".pt")
            if not os.path.isfile(repa_fp):
                raise RuntimeError(
                    f"REPA target {repa_fp} is missing for an image whose tokens exist ({token_fp}). The loader "
                    f"reads <repa_dir>/<videoid>.pt, so encode_repa_targets.py must write the token cache's "
                    f"relative paths (the meta CSV's videoid).")
            feat = torch.load(repa_fp, weights_only=True)["repa_feat"]
            n_tokens = int(torch.load(token_fp, weights_only=True)["tokens"].shape[0])
            repa_len, repa_dim = int(feat.shape[0]), int(feat.shape[1])
            if repa_len != n_tokens:
                raise ValueError(
                    f"REPA target length ({repa_len}) != token length ({n_tokens}) for {vid}. "
                    f"Re-run encode_repa_targets.py with --grid {int(round(n_tokens ** 0.5))} "
                    f"so the teacher grid matches the generator's token grid.")
            src = os.path.join(self.repa_dir, "source.json")
            if os.path.isfile(src):
                with open(src) as f:
                    rec = json.load(f)
                print0(f"[TokenDataModule] REPA targets: {rec.get('teacher')} preprocess={rec.get('preprocess')} "
                       f"grid={rec.get('grid')} complete={rec.get('complete')}")
            else:
                print0(f"[TokenDataModule] {self.repa_dir} has no source.json: cannot tell which teacher "
                       f"and preprocessing produced these targets.")
            print0(f"[TokenDataModule] REPA feature dim {repa_dim}, read from {repa_fp}")
            return repa_dim
        raise RuntimeError(f"None of the first images of {self.train_meta_path} has a token file in {self.token_dir}.")

    def setup(self, stage=None):
        skip = self.config.get("skip_missing_files", True)
        self.train_set = TokenDataset(self.token_dir, self.train_meta_path, skip, self.repa_dir,
                                      self.hflip_token_dir, self.hflip_prob)
        if self.config.get("meta_dir_val"):
            self.val_set = TokenDataset(self.token_dir, self.config.meta_dir_val, skip, self.repa_dir)
        # Load the first samples once and print their path and shape, so a stale cache shows up at the start.
        for name, dataset in (("train", self.train_set), ("val", self.val_set)):
            for i in range(min(2, len(dataset)) if dataset is not None else 0):
                sample = dataset[i]
                print0(f"[TokenDataModule] {name} sample {i}: {dataset.token_path(i)} "
                       f"tokens {tuple(sample['tokens'].shape)} label {sample['labels']}")

    def _loader(self, dataset, shuffle):
        workers = self.config.num_workers
        return DataLoader(dataset, batch_size=self.config.batch_size, shuffle=shuffle, num_workers=workers,
                          collate_fn=collate_tokens, pin_memory=True, persistent_workers=workers > 0,
                          worker_init_fn=worker_init_fn)

    def train_dataloader(self):
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self):
        return None if self.val_set is None else self._loader(self.val_set, shuffle=False)
