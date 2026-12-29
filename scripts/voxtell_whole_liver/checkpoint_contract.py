"""Shared checkpoint locations for the nested trainer and scheduler callback."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


def _checked_absolute(path: Path) -> Path:
    path = Path(path).expanduser()
    if not path.is_absolute():
        raise ValueError(f"Checkpoint paths must be absolute: {path}")
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError(f"Checkpoint path traverses a symlink: {path}")
    return path.resolve()


def checkpoint_paths(config: dict, training_output: Path) -> tuple[Path, Path]:
    """Return latest/best, keeping Whole Liver's only pair at scheduler LAB_DIR.

    Historical groups retain their existing checkpoints/ layout. Whole Liver's
    resolved job config pins the top-level directory explicitly, so independent
    evaluation uses the same files without changing the injected EarlyStop.
    """
    output = _checked_absolute(training_output)
    configured = config.get("whole_liver_transfer", {}).get("checkpoint_dir")
    if configured is None:
        directory = output / "checkpoints"
    else:
        directory = _checked_absolute(Path(configured))
        if directory != output and directory not in output.parents:
            raise ValueError("Whole Liver training output is outside its checkpoint LAB_DIR")
    latest = _checked_absolute(directory / "latest.ckpt")
    best = _checked_absolute(directory / "best.ckpt")
    return latest, best


def scheduler_checkpoint_path(requested: Path, expected_best: Path) -> Path:
    """Accept only the canonical best path, never an arbitrary callback target."""
    destination = _checked_absolute(requested)
    expected = _checked_absolute(expected_best)
    if destination != expected:
        raise ValueError(f"EarlyStop checkpoint differs from canonical best: {destination}")
    return destination


def record_checkpoint_write(checkpoint: Path, temporary: Path) -> None:
    """Record ownership before creating a checkpoint temporary."""
    checkpoint = _checked_absolute(checkpoint)
    temporary = _checked_absolute(temporary)
    if temporary.parent != checkpoint.parent:
        raise ValueError("Checkpoint temporary must be in the checkpoint directory")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    registry = _checked_absolute(checkpoint.parent / "checkpoint_writes.jsonl")
    with registry.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"checkpoint": str(checkpoint), "temporary": str(temporary),
                                 "pid": os.getpid()}, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def cleanup_checkpoint_writes(latest: Path, best: Path, *, reason: str) -> dict:
    """Clean only registered pair temporaries, with the trainer's lock held.

    This never walks the top-level LAB_DIR, which also contains scheduler-owned
    files. An unregistered file, a symlink, or a file outside this pair is kept.
    """
    latest, best = _checked_absolute(latest), _checked_absolute(best)
    if latest.parent != best.parent:
        raise ValueError("Best/latest must share their checkpoint directory")
    registry = _checked_absolute(latest.parent / "checkpoint_writes.jsonl")
    removed, skipped = [], []
    released = 0
    seen = set()
    if registry.is_file():
        with registry.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    record = json.loads(line)
                    checkpoint = _checked_absolute(Path(record["checkpoint"]))
                    temporary = _checked_absolute(Path(record["temporary"]))
                    pattern = re.escape(checkpoint.name) + r"(?:\.\d+)?\.writing"
                    if (checkpoint not in {latest, best} or temporary.parent != checkpoint.parent
                            or not re.fullmatch(pattern, temporary.name)):
                        raise ValueError("registered temporary does not belong to this checkpoint pair")
                    if temporary in seen:
                        continue
                    seen.add(temporary)
                    if temporary.is_file():
                        size = temporary.stat().st_size
                        temporary.unlink()
                        released += size
                        removed.append({"path": str(temporary), "bytes": size})
                except (OSError, ValueError, KeyError, TypeError) as error:
                    skipped.append({"registry_line": line_number, "error": str(error)})
    result = {"objects": removed, "skipped": skipped, "reason": reason,
              "released_bytes": released, "retained_weights": [str(best), str(latest)]}
    cleanup_log = _checked_absolute(latest.parent / "cleanup.jsonl")
    cleanup_log.parent.mkdir(parents=True, exist_ok=True)
    with cleanup_log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return result
