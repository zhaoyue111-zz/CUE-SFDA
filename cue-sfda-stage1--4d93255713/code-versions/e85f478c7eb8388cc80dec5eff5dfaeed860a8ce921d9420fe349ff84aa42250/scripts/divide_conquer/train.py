"""Single-stage student training. This process has no label or metric reader."""

import json
import os
import random
import sys
import time
import numpy as np
import pandas as pd
import torch
from common import OUT, CACHE, EMBED, NAMES, read, write, sha, split
import method as M
from cue_sfda.data import TargetVolumeStore
from cue_sfda.engine.ema_self_training import SharedBackboneEMATeacher
from cue_sfda.engine.hierarchical_sampling import sample_primary_case
from cue_sfda.method.augmentations import StrongViewGenerator
from cue_sfda.modeling.voxtell import build_runtime
from cue_sfda.modeling.lora import lora_disabled


def runtime(cfg):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    rt = build_runtime(cfg, EMBED)
    rt.shared = rt.trainable_parameters.copy()
    rt.correction = M.add_correction(rt.model) if cfg["intervention"]["dual"] else []
    rt.trainable_parameters = rt.shared + rt.correction
    assert set(rt.trainable_parameters) == {
        p for p in rt.model.parameters() if p.requires_grad
    }
    rt.model.train()
    return rt


def slices(slicer, roi):
    # Losses are zero outside the valid unpadded ROI. Intersect before BCE.
    out, src = [], []
    for s, (a, b) in zip(slicer, roi):
        left, right = max(a, s.start), min(b, s.stop)
        assert left < right
        out.append(slice(left - s.start, right - s.start))
        src.append(slice(left - a, right - a))
    return tuple(out), tuple(src)


def plan(cases, groups, s):
    rng = torch.Generator().manual_seed(42)
    names = {c.name: i for i, c in enumerate(cases)}
    paired = s["sampling"] == "paired"
    mode = "uniform" if s["sampling"] == "uniform" else "quality_guided"
    result = []
    for _ in range(600):
        batch = []
        for prob in [1.0, 0.0] if paired else [0.75]:
            case, _ = sample_primary_case(
                cases, groups, rng, mode=mode, high_probability=prob
            )
            batch.append(
                [names[case.name], int(torch.randint(len(cases), (1,), generator=rng))]
            )
        result.append(batch)
    return result


class Trainer:
    def __init__(self, d, *, cohort=None):
        self.d = d
        cfg = self.cfg = read(d / "experiment_contract.json")
        self.mask_dir = CACHE
        if cohort is None:
            assert cfg["manifest"] == sha(CACHE / "manifest.json")
            self.meta = read(CACHE / "manifest.json")["rows"][:101]
            self.cases = split()[0]
        else:
            self.cases, self.meta = cohort
        self.s = cfg["intervention"]
        self.t = cfg["train"]
        self.paired = self.s["sampling"] == "paired"
        self.batches = [] if cohort is not None else plan(
            self.cases, {m["case_id"]: m["group"] for m in self.meta}, self.s
        )
        rt = self.rt = runtime(cfg)
        self.teacher = SharedBackboneEMATeacher(rt, self.t["ema_decay"])
        self.opt = torch.optim.AdamW(
            rt.trainable_parameters,
            lr=self.t["learning_rate"],
            weight_decay=self.t["weight_decay"],
        )
        self.store = TargetVolumeStore(rt.patch_size, cache_size=10)
        self.steps = self.shared_steps = self.correction_steps = 0
        self.scale = 256.0
        self.rows = []
        self.initial_counts = {}
        self.params = dict(
            shared=sum(p.numel() for p in rt.shared),
            correction=sum(p.numel() for p in rt.correction),
        )
        print("parameters", self.params, "modules", rt.lora_modules, flush=True)

    def branch(self, i, j, partner, w):
        low = self.meta[j]["group"] == "low"
        rt = self.rt
        params = M.activate(rt, low)
        vol, sl, geo = self.store.sliding_window_with_geometry(self.cases[j], 0.5)
        other, oslices = self.store.sliding_window(self.cases[partner], 0.5)
        meta = self.meta[j]
        assert (
            list(geo["padded_shape"]) == meta["padded"]
            and self.cases[j].name == meta["case_id"]
        )
        mask_index = meta.get("index", j)
        with np.load(self.mask_dir / f"{mask_index:03}.npz") as z:
            masks = {
                k: torch.from_numpy(z[k]).to(rt.device)
                for k in ("r", "fn", "fp", "protect", "soft")
            }
            masks["u"] = ~masks["r"]
        info = dict(
            index=j,
            partner=partner,
            group=meta["group"],
            patches=len(sl),
            active=0,
            fn_only=0,
            raw_fg=0,
            reliable_fg=0,
            ema_reliable_fg=0,
            fn_seen=0,
            fp_seen=0,
            fn_used=0,
            fp_used=0,
            suppressed_bg=0,
            gate_trace="",
            loss=0.0,
        )
        sums = {}
        for n, s in enumerate(sl):
            patch, roi = slices(s, meta["roi"])
            m = {k: x[roi] for k, x in masks.items()}
            x = vol[(None, slice(None), *s)].to(rt.device)
            with self.teacher.activate(), torch.no_grad(), torch.autocast("cuda"):
                raw = rt.model(x, rt.embedding)
            target = M.finite(raw[0, 0][patch].float()).sigmoid()
            fg = target >= 0.5
            nf, nfp = int(m["fn"].sum()), int(m["fp"].sum())
            info["ema_reliable_fg"] += int((fg & m["r"]).sum())
            # Once EMA starts moving, recover the same initial gate for an
            # unseen patch (also on resume) without loading any adapted state.
            if (j, n) not in self.initial_counts:
                gate_fg = fg
                if self.teacher.update_count:
                    rt.model.eval()
                    with (
                        lora_disabled(rt.model),
                        torch.no_grad(),
                        torch.autocast("cuda"),
                    ):
                        initial = rt.model(x, rt.embedding)
                    rt.model.train()
                    gate_fg = M.finite(initial[0, 0][patch].float()).sigmoid() >= 0.5
                    del initial
                self.initial_counts[j, n] = (
                    int(gate_fg.sum()),
                    int((gate_fg & m["r"]).sum()),
                )
            raw_count, nr = self.initial_counts[j, n]
            assert raw_count >= nr
            info["raw_fg"] += raw_count
            info["reliable_fg"] += nr
            info["fn_seen"] += nf
            info["fp_seen"] += nfp
            mode = M.gate(self.s, low, nr, nf)
            info["gate_trace"] += dict(normal="N", skip="S", fn_only="F")[mode]
            if mode == "skip":
                continue
            info["fn_only"] += int(mode == "fn_only")
            if (low or self.s["high_directions"]) and w["D"]:
                info["fn_used"] += nf
                if mode == "normal":
                    info["fp_used"] += nfp
            if low and self.s["low_protect"] and mode == "normal":
                info["suppressed_bg"] += int(m["protect"].sum())
            y = other[(None, slice(None), *oslices[n % len(oslices)])].to(rt.device)
            view = StrongViewGenerator(
                self.cfg["method"], 43 + i * 10000 + j * 64 + n
            ).make_views(x, y, 2)[1]
            with torch.autocast("cuda"):
                logits = rt.model(view.image, rt.embedding)
            aligned = M.finite(view.align(logits)[0, 0][patch].float())
            p = aligned.sigmoid()
            terms = M.losses(self.s, w, low, mode, p, target, m, logits=aligned)
            info["loss"] += float(sum(terms.values()).detach())
            info["active"] += 1
            for k, v in terms.items():
                info["loss_" + k] = info.get("loss_" + k, 0.0) + float(v.detach())
            grads = M.gradients(
                terms, params, self.scale, self.paired or self.s["curriculum"]
            )
            for k, g in grads.items():
                if k in sums:
                    sums[k].add_(g)
                else:
                    sums[k] = g
            del p, logits, aligned, terms, grads
        for k, v in sums.items():
            v.div_(info["active"])
            info["grad_" + k] = float(v.norm())
        info["loss"] /= max(info["active"], 1)
        return info, sums, params

    def iteration(self, i, batch):
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        w = M.weights(self.s, (i - 1) / 599)
        # Overflow retries repeat the exact same samples and augmentation streams.
        state = torch.cuda.get_rng_state()
        for attempt in range(6):
            try:
                parts = [self.branch(i, j, k, w) for j, k in batch]
                break
            except FloatingPointError as exc:
                if self.scale <= 1 or attempt == 5:
                    raise
                print("AMP retry", i, self.scale, exc, flush=True)
                self.scale = max(1.0, self.scale / 4)
                torch.cuda.set_rng_state(state)
        params = parts[-1][2]
        zero = torch.zeros(sum(p.numel() for p in params), device=self.rt.device)
        stats = {}
        if self.paired:
            high, low = parts[0][1], parts[1][1]
            h = high.get("A", zero)
            l = sum(low.values(), zero)
            post, stats = M.project(h, l, self.s["projection"])
            vector = h + post + high.get("B", zero)
        else:
            vector = sum(parts[0][1].values(), zero)
            if len(parts) == 2:
                vector = vector + self.t['extra_weight'] * sum(parts[1][1].values(), zero)
        before_clip = float(vector.norm())
        success = M.step(self.opt, params, vector, self.t["max_grad_norm"])
        if success:
            self.steps += 1
            if params is self.rt.correction:
                self.correction_steps += 1
            else:
                self.shared_steps += 1
            if self.steps % self.t["ema_every"] == 0:
                self.teacher.update()
        row = dict(
            iteration=i,
            optimizer_step=int(success),
            steps=self.steps,
            ema=self.teacher.update_count,
            shared_steps=self.shared_steps,
            correction_steps=self.correction_steps,
            scale=self.scale,
            overflow_retries=attempt,
            gradient_norm=before_clip,
            clipped_norm=float(vector.norm()),
            **{"w_" + k: v for k, v in w.items()},
            **stats,
        )
        seen_groups = set()
        for info, _, _ in parts:
            group = info["group"]
            prefix = group if group not in seen_groups else group + "_extra"
            seen_groups.add(group)
            row.update({prefix + "_" + k: v for k, v in info.items()})
        torch.cuda.synchronize()
        row.update(
            peak_mb=torch.cuda.max_memory_allocated() / 1e6,
            seconds=time.monotonic() - start,
        )
        self.rows.append(row)
        return row

    def save(self):
        i = len(self.rows)
        path = self.d / "checkpoints" / f"{i:04}.pt"
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                iteration=i,
                initial_counts=self.initial_counts,
                contract=sha(self.d / "experiment_contract.json"),
                rows=self.rows,
                student=[p.detach().cpu() for p in self.rt.trainable_parameters],
                teacher=self.teacher.state_dict(),
                optimizer=self.opt.state_dict(),
                scale=self.scale,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
            ),
            tmp,
        )
        tmp.replace(path)
        write(path.with_suffix(".sha256"), sha(path))
        write(
            self.d / "training_curve.csv", pd.DataFrame(self.rows).to_csv(index=False)
        )
        print(time.ctime(), "checkpoint", path, flush=True)

    def restore(self):
        for marker in sorted((self.d / "checkpoints").glob("*.sha256"), reverse=True):
            path = marker.with_suffix(".pt")
            if not path.exists() or sha(path) != marker.read_text():
                print("damaged checkpoint", path)
                continue
            state = torch.load(path, map_location="cpu", weights_only=False)
            assert state["contract"] == sha(self.d / "experiment_contract.json")
            with torch.no_grad():
                for p, x in zip(
                    self.rt.trainable_parameters, state["student"], strict=True
                ):
                    p.copy_(x)
                for p, x in zip(
                    self.teacher.teacher_parameters, state["teacher"], strict=True
                ):
                    p.copy_(x)
            self.opt.load_state_dict(state["optimizer"])
            self.scale = state["scale"]
            self.initial_counts = state["initial_counts"]
            self.rows = state["rows"]
            if self.rows:
                for k in ["steps", "shared_steps", "correction_steps"]:
                    setattr(self, k, self.rows[-1][k])
                self.teacher.update_count = self.rows[-1]["ema"]
            torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            np.random.set_state(state["numpy_rng"])
            random.setstate(state["python_rng"])
            print("resumed", path, flush=True)
            return
        self.save()

    def run(self):
        self.restore()
        for i in range(len(self.rows) + 1, 601):
            row = self.iteration(i, self.batches[i - 1])
            print(time.ctime(), json.dumps(row), flush=True)
            if i % 30 == 0:
                self.save()
            write(
                self.d / "heartbeat.json",
                dict(
                    phase="training",
                    pid=os.getpid(),
                    iteration=i,
                    steps=self.steps,
                    checkpoint=str(self.d / "checkpoints" / f"{i // 30 * 30:04}.pt"),
                    time=time.time(),
                ),
            )
        write(
            self.d / "training_curve.csv", pd.DataFrame(self.rows).to_csv(index=False)
        )
        write(
            self.d / "training_summary.json",
            dict(
                iterations=len(self.rows),
                steps=self.steps,
                parameters=self.params,
                shared_steps=self.shared_steps,
                correction_steps=self.correction_steps,
                ema=self.teacher.update_count,
                peak_mb=max(r["peak_mb"] for r in self.rows),
                seconds=sum(r["seconds"] for r in self.rows),
                amp_retries=sum(r["overflow_retries"] for r in self.rows),
            ),
        )


if __name__ == "__main__":
    from common import guard_labels

    guard_labels()
    Trainer(OUT / NAMES[sys.argv[1]]).run()
