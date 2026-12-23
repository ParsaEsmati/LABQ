"""Packed token cache: one int64 array per encode shard instead of one file per image.

Used for the horizontally flipped tokens of the generator's flip augmentation (encode_imagenet.py --hflip writes it,
TokenDataset reads it), so a second view of ImageNet costs a handful of files instead of 1.28M.

    <dir>/hflip_tokens.shard<k>of<N>.npy   int64 [n_k, L], row i = the tokens of
    <dir>/hflip_tokens.shard<k>of<N>.txt   line i: the meta CSV's videoid

A directory is usable only when all N shards are there (N is read from the file names).
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

PACK_STEM = "hflip_tokens"
_PACK_RE = re.compile(rf"^{PACK_STEM}\.shard(\d+)of(\d+)\.npy$")


def pack_paths(pack_dir, shard: int, num_shards: int):
    """(.npy, .txt) of one shard."""
    stem = f"{PACK_STEM}.shard{shard}of{num_shards}"      # (not with_suffix: the stem itself holds a dot)
    return Path(pack_dir) / (stem + ".npy"), Path(pack_dir) / (stem + ".txt")


def write_pack(pack_dir, shard: int, num_shards: int, tokens, videoids) -> int:
    """Write one shard atomically (temporary names, then rename; the .npy last, since its presence marks the shard
    as done). A videoid that occurs twice (the image loader resamples when a file is missing) keeps its first row.
    Returns the number of rows written."""
    tokens = np.ascontiguousarray(np.asarray(tokens, dtype=np.int64))
    videoids = [str(v) for v in videoids]
    if tokens.ndim != 2 or tokens.shape[0] != len(videoids):
        raise ValueError(f"tokens {tokens.shape} must be [n, L] with one row per videoid ({len(videoids)})")
    if any("\n" in v for v in videoids):
        raise ValueError("a videoid contains a line break")
    keep = ~pd.Index(videoids).duplicated()
    tokens, videoids = tokens[keep], [v for v, k in zip(videoids, keep) if k]
    npy, txt = pack_paths(pack_dir, shard, num_shards)
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp_txt, tmp_npy = txt.with_name("." + txt.name + ".tmp"), npy.with_name("." + npy.name + ".tmp")
    tmp_txt.write_text("".join(v + "\n" for v in videoids))
    with open(tmp_npy, "wb") as f:
        np.save(f, tokens)
    os.replace(tmp_txt, txt)
    os.replace(tmp_npy, npy)
    return len(videoids)


class TokenPack:
    """Read access to a packed token cache. The arrays are memory-mapped lazily in whichever process reads first,
    so the object can be handed to DataLoader workers (it pickles as a list of paths)."""

    def __init__(self, pack_dir):
        self.pack_dir = str(pack_dir)
        found = {}
        if os.path.isdir(self.pack_dir):
            for name in os.listdir(self.pack_dir):
                m = _PACK_RE.match(name)
                if m:
                    found.setdefault(int(m.group(2)), set()).add(int(m.group(1)))
        if not found:
            raise FileNotFoundError(f"no {PACK_STEM}.shard<k>of<N>.npy in {self.pack_dir} "
                                    f"(write it with encode_imagenet.py --hflip)")
        if len(found) != 1:
            raise ValueError(f"{self.pack_dir} holds packs of several shard counts {sorted(found)}; keep one")
        (self.num_shards, shards), = found.items()
        missing = sorted(set(range(self.num_shards)) - shards)
        if missing:
            raise FileNotFoundError(f"{self.pack_dir}: shards {missing} of {self.num_shards} are missing "
                                    f"(the flipped encode has not finished)")
        self.npy_files = [str(pack_paths(self.pack_dir, k, self.num_shards)[0]) for k in range(self.num_shards)]
        self.txt_files = [str(pack_paths(self.pack_dir, k, self.num_shards)[1]) for k in range(self.num_shards)]
        shapes = [np.load(f, mmap_mode="r").shape for f in self.npy_files]
        if any(len(s) != 2 for s in shapes) or len({s[1] for s in shapes}) != 1:
            raise ValueError(f"{self.pack_dir}: shard arrays {shapes} must all be [n, L] with the same L")
        self.seq_len = int(shapes[0][1])
        self.counts = [int(s[0]) for s in shapes]
        self._cum = np.concatenate([[0], np.cumsum(self.counts)]).astype(np.int64)
        self._mm = None

    def __len__(self):
        return int(self._cum[-1])

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_mm"] = None              # memory maps are reopened in the receiving process
        return state

    def videoids(self):
        """The videoid of every row, in row order (read from the .txt files; not kept in memory)."""
        out = []
        for k, f in enumerate(self.txt_files):
            with open(f) as fh:
                ids = fh.read().splitlines()
            if len(ids) != self.counts[k]:
                raise ValueError(f"{f} has {len(ids)} lines for {self.counts[k]} rows in its array")
            out.extend(ids)
        return out

    def rows_for(self, videoids) -> np.ndarray:
        """Row of each given videoid, -1 where the pack has none. A videoid stored twice uses its first row."""
        index = pd.Index(self.videoids())
        first = ~index.duplicated()
        rows = np.flatnonzero(first)
        pos = index[first].get_indexer(pd.Index([str(v) for v in videoids]))
        return np.where(pos >= 0, rows[np.clip(pos, 0, None)], -1).astype(np.int64)

    def get(self, row: int) -> np.ndarray:
        """Tokens of one row, as an int64 array [L] of its own (not a view of the map)."""
        if not 0 <= row < len(self):
            raise IndexError(f"row {row} is outside the pack of {len(self)} rows")
        if self._mm is None:
            self._mm = [np.load(f, mmap_mode="r") for f in self.npy_files]
        k = int(np.searchsorted(self._cum, row, side="right")) - 1
        return np.array(self._mm[k][row - int(self._cum[k])], dtype=np.int64)
