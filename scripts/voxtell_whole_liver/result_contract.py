"""Numeric-only validation payload accepted by the experiment scheduler."""
from __future__ import annotations

import math


def numeric_validation_metrics(details: dict) -> dict[str, int | float]:
    """Keep defined aggregate numbers; retain metadata/undefined values separately.

    In particular, undefined surface distances from empty predictions must never
    be replaced by zero merely to satisfy the scheduler's finite-number schema.
    """
    dice = details.get("Dice")
    if type(dice) not in (int, float) or not math.isfinite(dice) or not 0 <= dice <= 1:
        raise ValueError("A finite Mean Foreground Dice in [0,1] is required")
    if type(details.get("case_count")) is not int or details["case_count"] != 44:
        raise ValueError("Whole Liver validation must retain all 44 cases")
    return {key: value for key, value in details.items()
            if type(value) in (int, float) and math.isfinite(value)}
