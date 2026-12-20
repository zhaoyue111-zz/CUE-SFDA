"""GPU smoke on real label-free cases, isolated from formal runs."""

import gc
import shutil
import torch
from common import CACHE, OUT, NAMES, read, write, guard_labels
from train import Trainer


def snapshot(params):
    return torch.cat([p.detach().flatten() for p in params]).clone()


def main():
    guard_labels()
    try:
        open("/unavailable/labels/probe")
    except PermissionError:
        pass
    else:
        raise AssertionError("label guard absent")
    meta = read(CACHE / "manifest.json")["rows"][:101]

    def example(group):
        choices = [
            r
            for r in meta
            if r["group"] == group and r["r_fg"] > 64 and r["fn"] + r["fp"] > 0
        ]
        return min(choices, key=lambda r: r["patches"])["index"]

    high, low = map(example, ["high", "low"])
    report = {}
    for arm in ["D2", "D3", "pair", "D5", "D4", "capacity"]:
        d = OUT / "audit" / "smoke" / arm
        d.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            OUT / NAMES[arm] / "experiment_contract.json",
            d / "experiment_contract.json",
        )
        runner = Trainer(d)
        assert all(
            not p.requires_grad or "lora_" in k or "correction_" in k
            for k, p in runner.rt.model.named_parameters()
        )
        if runner.paired:
            rows = [runner.iteration(1, [(high, low), (low, high)])]
            assert rows[0]["valid_pair"] == 1
            if arm == "D3":
                assert rows[0]["dot_after"] >= -1e-5
        else:
            a = snapshot(runner.rt.shared)
            b = snapshot(runner.rt.correction) if arm == "D4" else None
            rows = [runner.iteration(1, [(high, low)])]
            assert not torch.equal(a, snapshot(runner.rt.shared))
            if arm == "D4":
                assert torch.equal(b, snapshot(runner.rt.correction))
                a = snapshot(runner.rt.shared)
            rows.append(runner.iteration(301, [(low, high)]))
            if arm == "D4":
                assert torch.equal(a, snapshot(runner.rt.shared))
                assert not torch.equal(b, snapshot(runner.rt.correction))
        assert all(r["optimizer_step"] for r in rows)
        report[arm] = dict(rows=rows, params=runner.params)
        print(arm, report[arm], flush=True)
        if arm == "D2":
            runner.save()
            expected = snapshot(runner.rt.shared)
            with torch.no_grad():
                runner.rt.shared[0].zero_()
            runner.restore()
            assert torch.equal(expected, snapshot(runner.rt.shared))
        del runner
        gc.collect()
        torch.cuda.empty_cache()
    assert (
        report["D4"]["params"]["shared"] * 2 == report["capacity"]["params"]["shared"]
    )
    write(OUT / "audit/smoke.json", report)


if __name__ == "__main__":
    main()
