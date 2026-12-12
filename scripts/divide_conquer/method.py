"""Loss permissions, parameter isolation and one-sided gradient guidance."""

import math
import torch
from torch.nn import functional as F
from cue_sfda.modeling.lora import LoRALinear, LoRAMultiheadAttention
from cue_sfda.engine.p3a_refreshed_supervision import compute_refreshed_patch_losses
from cue_sfda.method.losses import masked_binary_cross_entropy


class DualAttention(LoRAMultiheadAttention):
    correction_enabled = False

    def _delta(self, letter):
        delta = super()._delta(letter)
        if self.correction_enabled:
            a, b = [getattr(self, f"correction_{letter}_{k}") for k in "AB"]
            delta = delta + (b @ a) * self.scaling
        return delta


class DualLinear(LoRALinear):
    correction_enabled = False

    def forward(self, x):
        out = super().forward(x)
        if self.adapter_enabled and self.correction_enabled:
            out = (
                out
                + F.linear(F.linear(x, self.correction_A), self.correction_B)
                * self.scaling
            )
        return out


def add_correction(model):
    """Keep original Parameter objects and backbone. New B matrices start at zero."""
    correction = []
    for parent in list(model.modules()):
        for name, old in list(parent.named_children()):
            if type(old) is LoRALinear:
                new = DualLinear(old.base, old.rank, old.rank * old.scaling)
            elif type(old) is LoRAMultiheadAttention:
                new = DualAttention(old.base, old.rank, old.alpha)
            else:
                continue
            for k, p in old.named_parameters(recurse=False):
                ck = k.replace("lora_", "correction_")
                q = getattr(new, k)
                setattr(new, k, p)
                new.register_parameter(ck, q)
                correction.append(q)
            setattr(parent, name, new)
    assert correction
    return correction


def route(model, combined):
    for m in model.modules():
        if isinstance(m, (DualAttention, DualLinear)):
            m.correction_enabled = combined


def activate(rt, low):
    combined = low and bool(rt.correction)
    route(rt.model, combined)
    for p in rt.shared:
        p.requires_grad_(not combined)
    for p in rt.correction:
        p.requires_grad_(combined)
    return rt.correction if combined else rt.shared


def weights(s, t):
    a, b, c, d = 1.0, 0.1, 1.0, 1.0
    if s["curriculum"]:
        b *= 0.2 + 0.8 * t
        c = 0.25 + 0.75 * t
        d = min(1.0, max(0.0, (t - 0.1) / 0.4))
    return dict(A=a, B=b if s["high_weak"] else 0.0, C=c, D=d)


def gate(s, low, reliable_fg, fn_count):
    if reliable_fg >= 8:
        return "normal"
    return "fn_only" if s["fn_gate"] and low and fn_count > 0 else "skip"


def losses(s, w, low, mode, p, target, masks, logits=None):
    r, fn, fp = masks["r"], masks["fn"], masks["fp"]
    if mode == "skip":
        return {}
    if low and s["low_protect"]:
        r = r & ~masks["protect"]
    if not low and not s["high_directions"]:
        fn, fp = torch.zeros_like(fn), torch.zeros_like(fp)
    only = mode == "fn_only"
    if only:
        fp = torch.zeros_like(fp)
    if logits is not None:
        # Same N1 means and forward clamp. The existing stable primitive
        # differentiates BCE wrt the logit even at saturated probabilities.
        from cue_sfda.method.losses import (
            balanced_masked_binary_cross_entropy_from_logits as balanced,
            masked_soft_dice_loss,
            _BCEValueWithStableLogitGradient,
        )

        terms = {}
        if not only:
            k = "C" if low else "A"
            terms[k] = w[k] * (
                balanced(logits, target, r) + masked_soft_dice_loss(p, target, r)
            )
        if w["D"] and bool((fn | fp).any()):
            terms["D" if low else "B"] = w["D"] * balanced(logits, fn.float(), fn | fp)
        if not low and s["high_weak"]:
            weak = _BCEValueWithStableLogitGradient.apply(logits, masks["soft"])
            u = masks["u"]
            terms["B"] = w["B"] * (weak * u).sum() / u.sum().clamp_min(1)
        return terms
    # Historical probability implementation retained for parity tests.
    parts = compute_refreshed_patch_losses(
        "N4" if only else "N1", p, target, r, fn, fp, not only, 0.5, 1.0, 1.0
    )
    terms = {}
    if parts["use_high"]:
        k = "C" if low else "A"
        terms[k] = parts["loss_high"] * w[k]
    if parts["use_low"] and w["D"]:
        terms["D" if low else "B"] = parts["loss_low"] * w["D"]
    if not low and s["high_weak"]:
        terms["B"] = w["B"] * masked_binary_cross_entropy(p, masks["soft"], masks["u"])
    return terms


def finite(x):
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite tensor")
    return x


def project(h, l, enabled, eps=1e-12):
    finite(h)
    finite(l)
    hh = float(h @ h)
    dot = float(h @ l)
    hn, ln = math.sqrt(hh), float(l.norm())
    if not all(map(math.isfinite, [hn, ln, dot])):
        raise FloatingPointError("nonfinite inner product")
    valid = hh > eps and ln > math.sqrt(eps)
    apply = enabled and dot < 0 and hh > eps
    post = l - h * (dot / (hh + eps)) if apply else l
    return finite(post), dict(
        dot=dot,
        cosine=dot / (hn * ln) if valid else None,
        conflict=int(dot < 0 and valid),
        valid_pair=int(valid),
        projected=int(apply),
        norm_high=hn,
        norm_low=ln,
        norm_after=float(post.norm()),
        adjustment=float((post - l).norm()),
        dot_after=float(h @ post),
    )


def gradients(terms, params, scale, separate):
    """Gradient of each weighted component, explicitly unscaled in FP32."""
    if not separate:
        terms = {"total": sum(terms.values())}
    result = {}
    for i, (k, v) in enumerate(terms.items()):
        finite(v)
        grads = torch.autograd.grad(
            v * scale, params, retain_graph=i + 1 < len(terms), allow_unused=True
        )
        g = torch.cat(
            [
                (a if a is not None else torch.zeros_like(p)).flatten()
                for a, p in zip(grads, params)
            ]
        )
        result[k] = finite(g.float() / scale)
    return result


def step(opt, params, vector, max_norm):
    opt.zero_grad(set_to_none=True)
    if not bool(finite(vector).any()):
        return False
    offset = 0
    for p in params:
        assert p.requires_grad
        p.grad = vector[offset : offset + p.numel()].view_as(p)
        offset += p.numel()
    assert offset == vector.numel()
    torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return True
