"""Prediction-quality group sampling for the fixed Liver101 protocol."""
from __future__ import annotations

import torch


def sample_primary_case(cases, route, generator, *, mode: str = "uniform", high_probability: float = 0.75):
    """Draw a primary case; group then case sampling is uniform within each group."""
    if not cases:
        raise ValueError("Cannot sample from an empty fitting set")
    if mode == "uniform":
        index = int(torch.randint(len(cases), (1,), generator=generator).item())
        return cases[index], "uniform"
    if mode != "quality_guided":
        raise ValueError(f"Unknown case sampling mode: {mode}")
    if not 0.0 <= float(high_probability) <= 1.0:
        raise ValueError("high_probability must be in [0,1]")
    group = "high" if float(torch.rand((), generator=generator).item()) < float(high_probability) else "low"
    members = [case for case in cases if route.get(case.name) == group]
    if not members:
        raise ValueError(f"Selected quality group {group!r} has no fitting cases")
    index = int(torch.randint(len(members), (1,), generator=generator).item())
    return members[index], group
