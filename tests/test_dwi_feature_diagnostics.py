from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/voxtell_dual"))

from dwi_feature_diagnostics import _fixed_split_groups


def test_diagnostics_uses_historical_split_best_fixed_13_hit_8_missed_groups(tmp_path):
    metrics = tmp_path / "validation" / "best_reload" / "metrics_per_case.csv"
    metrics.parent.mkdir(parents=True)
    with metrics.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("case", "tp"))
        writer.writeheader()
        for index in range(44):
            writer.writerow({"case": f"case-{index:02d}.nii.gz", "tp": int(index < 13)})
    route = {f"case-{index:02d}.nii.gz": ("low" if index < 21 else "high")
             for index in range(44)}

    hit, missed, source = _fixed_split_groups(tmp_path, route, set(route))
    assert len(hit) == 13
    assert len(missed) == 8
    assert hit.isdisjoint(missed)
    assert hit | missed == {name for name, quality in route.items() if quality == "low"}
    assert source == metrics
