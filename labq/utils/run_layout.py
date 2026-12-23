"""One run ID, one family of artifacts. The config path is the run identity.

    configs/<RUN_ID>/tokenizer.yaml        ->  <ROOT>/<RUN_ID>/tokenizer/     image tokenizer
    configs/<RUN_ID>/gen.yaml              ->  <ROOT>/<RUN_ID>/gen/           MaskGIT generator
    configs/<RUN_ID>/gen_<variant>.yaml    ->  <ROOT>/<RUN_ID>/gen/<variant>/

A family holds everything that run produced:

    <ROOT>/<RUN_ID>/
        manifest.json         one record appended per launch into any stage of this run
        <stage>/{config.yaml (resolved), models/, logs/}
        tokens/<ckpt-stem>/   data derived from one tokenizer checkpoint, + source.json
        results/<eval>/<stage>/<protocol>/<ckpt-stem>/   score files with provenance

There are no per-attempt subdirectories. A re-run continues (--resume_checkpoint) or replaces
(--overwrite) a stage; without either it refuses, so a duplicate launch cannot quietly destroy a
finished run. A different experiment gets a new run ID or a new stage variant.

Standard library only (OmegaConf is imported lazily by snapshot_config).
"""
from __future__ import annotations

import json
import logging
import os
import re
import socket
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]*$")
TOKENIZER = "tokenizer"
GEN = "gen"
STAGES = (TOKENIZER, GEN)

# One wandb project per stage type; a config's own `wandb_project` still wins.
WANDB_PROJECTS = {TOKENIZER: "labq", GEN: "labq-gen"}

CONFIG_HELP = ("labq/configs/<RUN_ID>/<stage>[_<variant>].yaml with stage in "
               f"{', '.join(STAGES)}")


def labq_root() -> Path:
    """The artifact root every run family sits under: $LABQ_ROOT if set, otherwise ./runs."""
    return Path(os.environ.get("LABQ_ROOT", "./runs"))


def current_stamp() -> str:
    """Identifier shared by every rank of one job; recorded, never used for naming."""
    return (os.environ.get("SNAPSHOT_STAMP")
            or os.environ.get("SLURM_JOB_ID")
            or datetime.now().strftime("%Y%m%d_%H%M%S"))


def _git_sha() -> Optional[str]:
    """HEAD of the checkout, or the contents of a GIT_SHA file at the repository root (a copy without .git)."""
    repo = Path(__file__).resolve().parents[2]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        pass
    try:
        return (repo / "GIT_SHA").read_text().strip() or None
    except OSError:
        return None


def parse_config_name(config_path) -> tuple[str, str]:
    """Config path -> (run_id, stage).

        configs/A/tokenizer.yaml        -> ("A", "tokenizer")
        configs/A/gen.yaml              -> ("A", "gen")
        configs/A/gen_mini.yaml         -> ("A", "gen/mini")
        configs/A/gen_mini_x.yaml       -> ("A", "gen/mini_x")

    Stage names contain no "_": everything after the first "_" is the variant.
    """
    path = Path(config_path)
    run_id = path.parent.name
    stage, sep, variant = path.stem.partition("_")
    if sep and not variant:
        raise ValueError(f"Config {path}: empty variant after '_' (would alias {stage}.yaml).")
    if stage not in STAGES:
        raise ValueError(f"Config {path}: unknown stage {stage!r}. Expected {CONFIG_HELP}.")
    if not RUN_ID_RE.match(run_id) or run_id == "configs":
        raise ValueError(
            f"Config {path} does not yield a usable run ID ({run_id!r}); it becomes a directory "
            f"name and must match {RUN_ID_RE.pattern}. Expected {CONFIG_HELP}.")
    if variant and not RUN_ID_RE.match(variant):
        raise ValueError(f"Config {path}: variant {variant!r} is not a valid path segment.")
    return run_id, f"{stage}/{variant}" if variant else stage


@dataclass
class RunLayout:
    root: Path            # <ROOT>/<run_id>
    run_id: str
    stage: str            # 'tokenizer' | 'gen' | 'gen/<variant>'
    stage_dir: Path
    models: Path
    logs: Path
    config_file: Path
    results: Path
    stamp: str

    @property
    def stage_slug(self) -> str:
        """The stage as one path segment, for results/<eval>/<stage_slug>/...: gen/mini -> gen-mini."""
        return self.stage.replace("/", "-")

    def describe(self) -> str:
        return (f"run={self.run_id} stage={self.stage}\n"
                f"  models  {self.models}\n"
                f"  logs    {self.logs}\n"
                f"  config  {self.config_file}\n"
                f"  results {self.results}")

    def as_dict(self) -> dict:
        """Plain-string view handed to models through config.run_layout (eval output paths)."""
        return {"root": str(self.root), "run_id": self.run_id, "stage": self.stage,
                "stage_dir": str(self.stage_dir), "results": str(self.results)}

    def existing_checkpoints(self) -> list[str]:
        if not self.models.is_dir():
            return []
        return sorted(p.name for p in self.models.glob("*.ckpt"))

    def prepare(self, is_rank_zero: bool = True, resume: bool = False,
                overwrite: bool = False) -> "RunLayout":
        """Create the directories, refusing to clobber a finished run."""
        if resume and overwrite:
            raise ValueError("Pass --resume_checkpoint or --overwrite, not both.")
        existing = self.existing_checkpoints()
        if existing and not (resume or overwrite):
            prev = self.previous_runs()
            raise FileExistsError(
                f"{self.models} already contains {len(existing)} checkpoint(s): "
                f"{existing[:4]}{' ...' if len(existing) > 4 else ''}\n"
                f"  previous launches: {prev if prev else 'unrecorded'}\n"
                f"  Pass --resume_checkpoint to continue this run, or --overwrite to discard it.")
        if existing and overwrite and self.models.is_symlink():
            raise PermissionError(
                f"{self.models} is a symlink; --overwrite would delete the checkpoints it points to. "
                f"Use a new run ID.")
        if is_rank_zero:
            if existing and overwrite:
                logger.warning("--overwrite: discarding %d checkpoint(s) in %s",
                               len(existing), self.models)
                for p in self.models.glob("*.ckpt"):
                    p.unlink()
            self.models.mkdir(parents=True, exist_ok=True)
            self.logs.mkdir(parents=True, exist_ok=True)
            self.results.mkdir(parents=True, exist_ok=True)
        return self

    def previous_runs(self) -> list[str]:
        try:
            m = json.loads((self.root / "manifest.json").read_text())
        except Exception:
            return []
        return [f"{r.get('stamp')}({r.get('stage')})" for r in m.get("runs", [])]

    def snapshot_config(self, config) -> None:
        """The resolved config actually used, beside the checkpoints it produced."""
        from omegaconf import OmegaConf
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        self.config_file.write_text(OmegaConf.to_yaml(config))

    def write_manifest(self, config, resume: bool = False, overwrite: bool = False) -> None:
        """Append this launch. The manifest is a history of runs into this directory."""
        append_manifest(self.root, self.run_id, {
            "stage": self.stage,
            "stamp": self.stamp,
            "config_path": config.get("config_path", None),
            "model_type": config.get("model_type", None),
            "seed": config.get("seed", None),
            "mode": "resume" if resume else ("overwrite" if overwrite else "fresh"),
        })


def append_manifest(run_root, run_id: str, record: dict) -> None:
    """Append one launch record to <ROOT>/<RUN_ID>/manifest.json (never rewritten). Training
    launches (main.py) and encodes (encode_imagenet.py, stage 'tokens/<stem>') both record."""
    path = Path(run_root) / "manifest.json"
    try:
        manifest = json.loads(path.read_text()) if path.exists() else {}
    except Exception:
        manifest = {}
    manifest.setdefault("run_id", run_id)
    manifest.setdefault("runs", []).append({
        "stamp": current_stamp(),
        "snapshot_stamp": os.environ.get("SNAPSHOT_STAMP"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "git_sha": _git_sha(),
        **record,
        "started": datetime.now().isoformat(timespec="seconds"),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))


def build_layout(config_path, log_root, stamp: Optional[str] = None) -> RunLayout:
    run_id, stage = parse_config_name(config_path)
    root = Path(log_root) / run_id
    stage_dir = root / stage
    return RunLayout(
        root=root, run_id=run_id, stage=stage, stage_dir=stage_dir,
        models=stage_dir / "models",
        logs=stage_dir / "logs",
        config_file=stage_dir / "config.yaml",
        results=root / "results",
        stamp=stamp or current_stamp(),
    )


def stage_root(stage: str) -> str:
    """'gen/mini' -> 'gen'."""
    return stage.split("/", 1)[0]


def default_wandb_project(stage: str) -> str:
    return WANDB_PROJECTS[stage_root(stage)]


def resolve_resume(layout: RunLayout, resume_checkpoint) -> Optional[str]:
    """The checkpoint Trainer.fit resumes from, or None to start fresh.

    'last' (a bare --resume_checkpoint) continues this stage from its own last.ckpt and starts
    fresh when there is none yet, so a first launch and its continuations share one command. A
    typed path must exist."""
    if resume_checkpoint is None:
        return None
    if resume_checkpoint == "last":
        last = layout.models / "last.ckpt"
        if last.exists():
            return str(last)
        logger.warning("--resume_checkpoint: no last.ckpt in %s; starting fresh", layout.models)
        return None
    if not Path(resume_checkpoint).exists():
        raise FileNotFoundError(f"RESUME CHECKPOINT {resume_checkpoint} DOES NOT EXIST")
    return str(resume_checkpoint)


def tokenizer_dir(log_root, run_id: str) -> Path:
    """Where a run's tokenizer lives: the generator's default binding."""
    return Path(log_root) / run_id / TOKENIZER


def _epoch_of(path: Path) -> int:
    m = re.search(r"epoch=(\d+)", path.name)
    return int(m.group(1)) if m else -1


def tokenizer_ckpt(log_root, run_id: str, epoch: Optional[int] = None) -> Path:
    """The tokenizer checkpoint a run's generator trains on.

    epoch=None picks last.ckpt, else the highest epoch. Pin an epoch to compare runs at the
    same training budget: 'last' is whatever a run happened to reach.
    """
    models = tokenizer_dir(log_root, run_id) / "models"
    epochs = sorted(models.glob("epoch=*.ckpt"), key=_epoch_of)
    if epoch is not None:
        for p in epochs:
            if _epoch_of(p) == int(epoch):
                return p
        raise FileNotFoundError(
            f"{run_id}/tokenizer has no epoch={epoch} checkpoint in {models}. "
            f"Available: {[_epoch_of(p) for p in epochs] or 'none'}.")
    last = models / "last.ckpt"
    if last.exists():
        return last
    if not epochs:
        raise FileNotFoundError(
            f"{run_id}/gen found no tokenizer to bind to in {models}. Train "
            f"{run_id}/tokenizer first, or set tokenizer.ckpt_path to train on another run's.")
    return epochs[-1]


def tokens_dir(root, run_id: str, ckpt) -> Path:
    """The tokens of one tokenizer checkpoint, inside the family that owns that checkpoint.

    Tokens belong to the checkpoint that produced them, not to a generator: several generators
    share one encoding. encode_imagenet.py and the generator derive this same path, so there is
    no token_dir to mistype and two epochs cannot overwrite each other.
    """
    return Path(root) / run_id / "tokens" / Path(ckpt).stem


def ckpt_identity(ckpt, root) -> Optional[tuple[str, str, str]]:
    """<ROOT>/<RUN>/<stage...>/models/<stem>.ckpt -> (RUN, stage, stem); None outside the layout."""
    # Absolute paths first, so a symlinked models/ inside the layout still counts as inside it;
    # fully resolved paths second, for a root reached through a symlink.
    rel = None
    for norm in (os.path.abspath, os.path.realpath):
        try:
            rel = Path(norm(ckpt)).relative_to(norm(root))
            break
        except ValueError:
            continue
    if rel is None:
        return None
    parts = rel.parts
    if len(parts) < 4 or parts[-2] != "models" or parts[1] not in STAGES:
        return None
    return parts[0], "/".join(parts[1:-2]), Path(parts[-1]).stem


def owner_run(ckpt, root) -> Optional[str]:
    ident = ckpt_identity(ckpt, root)
    return ident[0] if ident else None


def bind_generator(log_root, run_id: str, ckpt_path=None, epoch=None,
                   token_dir=None, need_tokens: bool = True) -> tuple[Path, Path | None]:
    """(tokenizer checkpoint, token dir) a generator stage of `run_id` trains on.

    Default: this run's own tokenizer (last.ckpt, or epoch=<epoch> if pinned) and the tokens it
    encoded. An explicit tokenizer.ckpt_path / token_dir overrides, e.g. to train on another
    run's tokenizer; its tokens are then derived inside the run that owns the checkpoint.
    need_tokens=False (a generator trained on images): the token dir is None.
    """
    if ckpt_path:
        bound = Path(ckpt_path)
        if not bound.exists():
            raise FileNotFoundError(f"tokenizer.ckpt_path {bound} does not exist")
    else:
        bound = tokenizer_ckpt(log_root, run_id, epoch)
    if not need_tokens:
        return bound, None
    if token_dir:
        return bound, Path(token_dir)
    owner = owner_run(bound, log_root)
    if owner is None:
        raise ValueError(
            f"tokenizer.ckpt_path {bound} is outside the run layout ({log_root}), so its tokens "
            f"cannot be derived. Set token_dir explicitly.")
    return bound, tokens_dir(log_root, owner, bound)


def resolve_encode_paths(root, run_id=None, epoch=None, ckpt=None, output_dir=None,
                         test: bool = False) -> dict:
    """encode_imagenet.py's paths. --run_id/--epoch -> that run's tokenizer checkpoint; the token
    dir is derived inside the run that owns the checkpoint (so a checkpoint inside the layout
    needs neither flag); --test -> <run>/results/encode_test/<stem>/, never the token dir.
    Explicit ckpt / output_dir win. manifest_root is set when the output is that run's own
    tokens/<stem>/ (the encode is then recorded as a launch in its manifest)."""
    root = Path(root)
    if run_id and not ckpt:
        ckpt = str(tokenizer_ckpt(root, run_id, epoch))
    if not ckpt:
        raise ValueError("Pass --run_id [--epoch] or --tokenizer_ckpt.")
    ckpt_run_id = owner_run(ckpt, root) or run_id
    if not output_dir:
        if not ckpt_run_id:
            raise ValueError(f"{ckpt} is outside the run layout ({root}): pass --run_id "
                             f"(the run adopting it) or an explicit --output_dir.")
        output_dir = (root / ckpt_run_id / "results" / "encode_test" / Path(ckpt).stem if test
                      else tokens_dir(root, ckpt_run_id, ckpt))
    manifest_root = None
    if not test and ckpt_run_id:
        run_root = Path(os.path.abspath(root / ckpt_run_id))
        if run_root in Path(os.path.abspath(output_dir)).parents:
            manifest_root = str(run_root)
    return {"tokenizer_ckpt": str(ckpt), "output_dir": str(output_dir),
            "ckpt_run_id": ckpt_run_id, "manifest_root": manifest_root}


def write_token_source(out_dir: Path, ckpt, run_id: str, extra: Optional[dict] = None) -> None:
    """Stamp which tokenizer produced these tokens, so a generator can check its pairing."""
    rec = {"run_id": run_id, "tokenizer_ckpt": str(ckpt), "tokenizer_name": Path(ckpt).name}
    try:
        rec["tokenizer_bytes"] = Path(ckpt).stat().st_size
    except OSError:
        pass
    rec.update(extra or {})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "source.json").write_text(json.dumps(rec, indent=2))


def shard_range(n: int, shard: int, num_shards: int) -> tuple[int, int]:
    """Contiguous [start, stop) block of n items for shard `shard` of `num_shards` (the blocks tile [0, n))."""
    if not 0 <= shard < num_shards:
        raise ValueError(f"shard {shard} is not in [0, {num_shards})")
    return n * shard // num_shards, n * (shard + 1) // num_shards


def record_shard_done(out_dir, shard: int, num_shards: int, rec: dict) -> Optional[dict]:
    """A sharded encode's completion: write <out_dir>/shards/shard_<k>_of_<N>.json (atomically) for this
    shard; once every shard has one, return the summed counts (n_saved, n_existing, n_images) for the
    directory's source.json, else None. Whichever shard finishes last sees all N records."""
    d = Path(out_dir) / "shards"
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".shard_{shard}_of_{num_shards}.json.tmp"
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, d / f"shard_{shard}_of_{num_shards}.json")
    recs = []
    for k in range(num_shards):
        f = d / f"shard_{k}_of_{num_shards}.json"
        if not f.exists():
            return None
        recs.append(json.loads(f.read_text()))
    return {"n_saved": sum(r["n_saved"] for r in recs), "n_existing": sum(r["n_existing"] for r in recs),
            "n_images": sum(r["n_dataset"] for r in recs)}


def read_token_source(token_dir) -> Optional[dict]:
    try:
        return json.loads((Path(token_dir) / "source.json").read_text())
    except Exception:
        return None


def check_token_source(token_dir, ckpt, run_id: str) -> None:
    """Refuse tokens produced by a different tokenizer than the one we bound to."""
    src = Path(token_dir) / "source.json"
    if not src.exists():
        logger.warning("%s has no source.json; cannot verify it came from %s",
                       token_dir, Path(ckpt).name)
        return
    try:
        rec = json.loads(src.read_text())
    except Exception:
        logger.warning("%s is unreadable; skipping tokenizer pairing check", src)
        return
    same = rec.get("tokenizer_ckpt") == str(ckpt)
    if not same and rec.get("tokenizer_ckpt"):   # the same file through an aliased path
        same = os.path.realpath(rec["tokenizer_ckpt"]) == os.path.realpath(ckpt)
    if not same and Path(ckpt).exists():
        try:
            same = (rec.get("tokenizer_name") == Path(ckpt).name
                    and rec.get("tokenizer_bytes") == Path(ckpt).stat().st_size)
        except OSError:
            pass
    if not same:
        raise ValueError(
            f"Tokens in {token_dir} came from {rec.get('run_id')} "
            f"{rec.get('tokenizer_name')}, but this generator ({run_id}) is bound to "
            f"{Path(ckpt).name}. Re-encode, or point tokenizer.ckpt_path at the "
            f"tokenizer these tokens actually came from.")
    if rec.get("complete") is False:
        logger.warning("%s: source.json says the encode did not finish; the loader skips "
                       "missing files, so this would train on a partial dataset", token_dir)


def results_dir(root, ckpt, eval_name: str, protocol: str) -> Optional[Path]:
    """<ROOT>/<RUN>/results/<eval>/<stage>/<protocol>/<ckpt-stem>/ for a checkpoint inside the
    layout; the run is read off the checkpoint's own path, so a score cannot be filed under the
    wrong run. None for a checkpoint outside the layout (caller then needs --output_dir)."""
    ident = ckpt_identity(ckpt, root)
    if ident is None:
        return None
    run_id, stage, stem = ident
    return Path(root) / run_id / "results" / eval_name / stage.replace("/", "-") / protocol / stem


def write_eval_record(record_dir, metrics: dict, **extra) -> Path:
    """metrics.json = the metrics + provenance (git sha, launch stamp, job id, eval settings)."""
    record_dir = Path(record_dir)
    record_dir.mkdir(parents=True, exist_ok=True)
    out = record_dir / "metrics.json"

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return str(v)

    out.write_text(json.dumps({"metrics": {k: num(v) for k, v in metrics.items()},
                               "provenance": provenance(**extra)}, indent=2, default=str))
    return out


def eval_protocol(data_root, resolution, max_images=None) -> str:
    """'<data>/coco/val2017', 256 -> 'coco-val2017_r256' (+ '_n<N>' when capped)."""
    parts = Path(str(data_root)).parts
    name = "-".join(parts[-2:]) if len(parts) >= 2 else (parts[-1] if parts else "data")
    return f"{name}_r{int(resolution)}" + (f"_n{int(max_images)}" if max_images else "")


def provenance(**extra) -> dict:
    """What every score file carries: code version, launch identity, host, time, + extra."""
    rec = {"git_sha": _git_sha(), "stamp": current_stamp(),
           "snapshot_stamp": os.environ.get("SNAPSHOT_STAMP"),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "host": socket.gethostname(),
           "written": datetime.now().isoformat(timespec="seconds")}
    rec.update(extra)
    return rec
