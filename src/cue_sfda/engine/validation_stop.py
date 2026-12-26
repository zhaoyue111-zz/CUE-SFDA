from __future__ import annotations

import math
from pathlib import Path


STRICT_DECLINE_STOP_REASON = "three_strict_validation_declines_below_0.3"
STRICT_DECLINE_THRESHOLD = 0.3
PAIRED_COLLAPSE_STOP_REASON = "joint_validation_collapse"


def complete_validation_flag(value) -> bool:
    """Old atomic_json encoded bool as int; normalize exactly True or legacy 1."""
    return value is True or (type(value) is int and value == 1)


class StrictValidationEarlyStop:
    """Task-specific EarlyStop.update interface, with no patience or minimum step."""

    def __init__(self, history: list[dict] | None = None):
        self.history = []
        self.pending = None
        for row in history or []:
            self.set_validation(int(row["step"]), int(row["case_count"]), row["validation_complete"])
            self.update(float(row["mean_dice"]), lambda _path: None)

    def set_validation(self, step: int, case_count: int, complete: bool = True):
        if int(case_count) != 44 or not complete_validation_flag(complete) or int(step) < 0:
            raise ValueError("EarlyStop requires a complete Validation44 node")
        self.pending = {"step": int(step), "case_count": 44, "validation_complete": True}

    def update(self, metric: float, save_best) -> bool:
        if self.pending is None or not math.isfinite(float(metric)):
            raise ValueError("EarlyStop requires a bound, finite Validation44 mean")
        row = {**self.pending, "mean_dice": float(metric)}
        previous = next((r for r in self.history if r["step"] == row["step"]), None)
        if previous is not None:
            if previous != row:
                raise ValueError("Conflicting validation metrics at the same step")
            return strict_decline_below_threshold(self.history)
        if self.history and row["step"] <= self.history[-1]["step"]:
            raise ValueError("Validation nodes must be committed in increasing step order")
        best = max((r["mean_dice"] for r in self.history), default=-math.inf)
        if float(metric) > best:
            save_best("checkpoints/best.ckpt")
        self.history.append(row)
        return strict_decline_below_threshold(self.history)

    def state_dict(self) -> dict:
        best = max(self.history, key=lambda r: r["mean_dice"], default=None)
        return {"rule": STRICT_DECLINE_STOP_REASON, "validation_history": list(self.history),
                "best_step": best["step"] if best else None,
                "best_metric": best["mean_dice"] if best else None,
                "stopped": strict_decline_below_threshold(self.history)}


def make_strict_early_stop(history: list[dict] | None = None):
    """Adapt an injected legacy interface to the task's exact rule, never its patience."""
    try:
        from lab_stop import EarlyStop
    except ModuleNotFoundError as exc:
        if exc.name != "lab_stop":
            raise
        # CPU checks and snapshots without injected helpers use the same API.
        EarlyStop = StrictValidationEarlyStop
    stop = EarlyStop()
    controller = StrictValidationEarlyStop(history)
    stop.update = controller.update
    stop.set_validation = controller.set_validation
    stop.state_dict = controller.state_dict
    return stop


def validation_history_from_nodes(nodes_dir: str | Path, expected_case_count: int = 44) -> list[dict]:
    """Load only complete, committed, finite validation means, deduplicated by step."""
    root = Path(nodes_dir)
    by_step: dict[int, dict] = {}
    if not root.is_dir():
        return []
    for path in sorted(root.glob("step_*.json")):
        try:
            import json

            row = json.loads(path.read_text(encoding="utf-8"))
            step = int(row["step"])
            dice = float(row["mean_dice"])
            count = int(row.get("case_count", row.get("summary", {}).get("case_count", -1)))
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if (row.get("status") != "committed" or not complete_validation_flag(row.get("validation_complete"))
                or count != int(expected_case_count) or not math.isfinite(dice)):
            continue
        summary = row.get("summary", {})
        item = {"step": step, "mean_dice": dice, "case_count": count,
                "validation_complete": True}
        for key in ("mean_precision", "mean_recall", "fp", "tp", "fn",
                    "empty_prediction_cases", "predicted_voxels"):
            if key in summary:
                item[key] = summary[key]
        by_step[step] = item
    return [by_step[step] for step in sorted(by_step)]


def paired_collapse_record(history: list[dict], expected_case_count: int = 44) -> dict | None:
    """Return the predeclared joint-collapse evidence for the latest node."""
    valid = []
    for row in history:
        try:
            item = {
                "step": int(row["step"]), "case_count": int(row.get("case_count", -1)),
                "mean_dice": float(row["mean_dice"]),
                "mean_precision": float(row["mean_precision"]),
                "fp": int(row["fp"]), "tp": int(row["tp"]),
                "empty_prediction_cases": int(row.get("empty_prediction_cases", 0)),
            }
        except (TypeError, ValueError, KeyError):
            continue
        if (item["case_count"] != int(expected_case_count) or
                not all(math.isfinite(item[name]) for name in ("mean_dice", "mean_precision")) or
                item["fp"] < 0 or item["tp"] < 0):
            continue
        valid.append(item)
    if not valid:
        return None
    current = valid[-1]
    if current["empty_prediction_cases"] == int(expected_case_count) and any(row["tp"] > 0 for row in valid[:-1]):
        return {"reason": "all_validation_predictions_empty_after_prior_hits", "current": current}
    if len(valid) < 2:
        return None
    previous = valid[-2]
    best = max(valid[:-1], key=lambda row: (row["mean_dice"], -row["step"]))
    dice_drop_from_previous = current["mean_dice"] < previous["mean_dice"]
    dice_below_best = (best["mean_dice"] > 0 and current["mean_dice"] <= 0.9 * best["mean_dice"])
    precision_below_best = (best["mean_precision"] > 0 and
                            current["mean_precision"] <= 0.9 * best["mean_precision"])
    fp_growth = current["fp"] >= 1.5 * best["fp"] and current["fp"] > best["fp"]
    if dice_drop_from_previous and dice_below_best and precision_below_best and fp_growth:
        return {
            "reason": PAIRED_COLLAPSE_STOP_REASON, "current": current, "previous": previous,
            "best": best, "checks": {
                "dice_below_previous": bool(dice_drop_from_previous),
                "dice_at_most_90pct_best": bool(dice_below_best),
                "precision_at_most_90pct_best": bool(precision_below_best),
                "fp_at_least_1_5x_best_and_increased": bool(fp_growth),
            },
        }
    return None


def strict_decline_below_threshold(
    history: list[dict], threshold: float = STRICT_DECLINE_THRESHOLD, expected_case_count: int = 44,
) -> bool:
    """Stop only when the latest three complete means are strictly decreasing and below threshold."""
    if len(history) < 3 or not math.isfinite(float(threshold)):
        return False
    by_step: dict[int, dict] = {}
    for row in history:
        try:
            step = int(row["step"])
            dice = float(row["mean_dice"])
            case_count = int(row.get("case_count", -1))
        except (ValueError, TypeError, KeyError):
            continue
        complete = row.get("validation_complete", False)
        if complete_validation_flag(complete) and case_count == int(expected_case_count) and math.isfinite(dice):
            by_step[step] = {"step": step, "mean_dice": dice}
    recent = [by_step[step]["mean_dice"] for step in sorted(by_step)[-3:]]
    if len(recent) != 3:
        return False
    a, b, c = recent
    return threshold > a > b > c

