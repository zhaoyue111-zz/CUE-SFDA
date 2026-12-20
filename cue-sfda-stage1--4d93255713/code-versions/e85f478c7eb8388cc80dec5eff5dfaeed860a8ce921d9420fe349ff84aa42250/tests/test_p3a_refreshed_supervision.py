import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cue_sfda.engine.otsu_ema_self_training import otsu_threshold
from cue_sfda.engine.p3a_refreshed_supervision import (
    build_n_candidates, compute_refreshed_patch_losses, fingerprint, n3_supervision, n4_patch_mode, pe300,
    current_evaluation_is_complete, refreshed_patch_mode, refreshed_regions,
    roi_bounds_to_slicer, roi_slicer_to_bounds, validate_p3a300_checkpoint_payload,
    validate_refreshed_cache_binding, validate_train_test_split,
)
from cue_sfda.engine.p3a_stage2 import _directional_soft_bce
from cue_sfda.modeling.lora import LoRALinear, lora_disabled


def test_pe300_matches_historical_entropy_expression():
    rng = np.random.default_rng(7)
    image = rng.uniform(0, 1, (10, 2, 3, 4)).astype(np.float32)
    prompt = rng.uniform(0, 1, (4, 2, 3, 4)).astype(np.float32)
    def h(p):
        p = np.clip(p.astype(np.float32), 1e-6, 1 - 1e-6)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    expected = .5 * h(image.mean(0)) + .5 * h(prompt.mean(0))
    assert np.allclose(pe300(image, prompt), expected, atol=1e-7)


def test_otsu_degenerate_cases_and_region_partition():
    assert otsu_threshold(np.array([])) == (None, "empty")
    assert otsu_threshold(np.ones(7)) == (1.0, "constant")
    assert otsu_threshold(np.r_[np.zeros(20), np.ones(20)])[1] == "otsu"
    p = np.linspace(.05, .95, 60, dtype=np.float32).reshape(3, 4, 5)
    pe = np.linspace(0, 1, 60, dtype=np.float32).reshape(p.shape)
    valid = np.ones_like(p, bool); valid[0, 0, 0] = False
    regions = refreshed_regions(p, pe, valid)
    assert np.array_equal(regions["reliable"] | regions["uncertain"], valid)
    assert not np.any(regions["reliable"] & regions["uncertain"])
    assert np.array_equal(regions["uf"] | regions["ub"], regions["uncertain"])
    assert not np.any(regions["uf"] & regions["ub"])
    assert not regions["valid"][0, 0, 0]


def test_constant_pe_uses_historical_otsu_inclusion():
    p = np.array([[[.9, .1], [.9, .1]]], dtype=np.float32)
    regions = refreshed_regions(p, np.full_like(p, .25), np.ones_like(p, bool))
    assert regions["reliable"].all()
    assert not regions["uncertain"].any()


def test_n1_regions_remain_u0_but_candidate_direction_uses_p300():
    # Every voxel gets 3-vote agreement with varied evidence so historical Otsu
    # retains a subset. The test checks direction and mask scope rather than count.
    shape = (2, 3, 4)
    p = np.full(shape, .8, np.float32); p.flat[::2] = .2
    prompts = np.empty((4, *shape), np.float32); prompts[0] = p
    for i, val in enumerate((.55, .7, .9)):
        prompts[i + 1] = val
    prompts[1, :, :, 1::2] = .1; prompts[2, :, :, 1::2] = .2; prompts[3, :, :, 1::2] = .4
    valid = np.ones(shape, bool); valid[0, 0, 1] = False; reliable = np.zeros(shape, bool)
    regions = {"valid": valid, "reliable": reliable, "uncertain": valid, "uf": valid & (p >= .5), "ub": valid & (p < .5)}
    u0 = valid.copy(); u0[0, 0, 0] = False
    c = build_n_candidates(p, prompts, regions, n1_u0=u0)
    assert not (c["n1_fn"] & (p >= .5)).any()
    assert not (c["n1_fp"] & (p < .5)).any()
    assert not (c["n1_fn"] | c["n1_fp"])[0, 0, 0]
    for key, mask in c.items():
        assert not (mask & ~valid).any(), key
    assert not (c["n2_fn"] & (p >= .5)).any()
    assert not (c["n2_fp"] & (p < .5)).any()
    assert np.array_equal(c["n3_a"], c["n2_fn"])
    assert np.array_equal(c["n3_b"], c["n2_fp"])
    assert not (c["n2_fn"] & reliable).any() and not (c["n2_fp"] & reliable).any()


def test_n3_reconstruction_has_disjoint_direction_masks():
    a = np.array([1, 0, 0, 0], bool); b = np.array([0, 1, 0, 0], bool)
    c = np.array([0, 0, 1, 0], bool); d = np.array([0, 0, 0, 1], bool)
    fg, bg = n3_supervision({"n3_a": a, "n3_b": b, "n3_c": c, "n3_d": d})
    assert np.array_equal(fg, [1, 0, 1, 0])
    assert np.array_equal(bg, [0, 1, 0, 1])
    bad = {"n3_a": a, "n3_b": b, "n3_c": a, "n3_d": d}
    try: n3_supervision(bad)
    except ValueError: pass
    else: raise AssertionError("overlapping N3 classes were accepted")


def test_build_n_candidates_produces_all_four_n3_classes_with_correct_directions():
    # Four disjoint 12-voxel zones: A/B corrections and C/D confirmations.
    shape=(1,1,48); p=np.empty(shape,dtype=np.float32); p[...,:12]=.2; p[...,12:24]=.8; p[...,24:36]=.8; p[...,36:]=.2
    prompts=np.zeros((4,*shape),dtype=np.float32);prompts[0]=p
    confidence=np.linspace(.60,.98,12,dtype=np.float32)
    for group,fg in ((slice(0,12),True),(slice(12,24),False),(slice(24,36),True),(slice(36,48),False)):
        q=confidence if fg else 1.0-confidence
        prompts[1,0,0,group]=q
        prompts[2,0,0,group]=np.clip(q-(.01 if fg else -.01),0,1)
        prompts[3,0,0,group]=np.clip(q-(.02 if fg else -.02),0,1)
    valid=np.ones(shape,dtype=bool);current_fg=p>=.5;regions={"valid":valid,"reliable":np.zeros(shape,bool),"uncertain":valid,"uf":current_fg,"ub":~current_fg}
    candidates=build_n_candidates(p,prompts,regions)
    for key in ("n3_a","n3_b","n3_c","n3_d"):
        assert candidates[key].any(),f"{key} unexpectedly empty after Otsu"
    assert not np.any((candidates["n3_a"]|candidates["n3_d"])&current_fg)
    assert not np.any((candidates["n3_b"]|candidates["n3_c"])&~current_fg)
    all_masks=[candidates[k] for k in ("n3_a","n3_b","n3_c","n3_d")]
    for i,left in enumerate(all_masks):
        for right in all_masks[i+1:]:assert not np.any(left&right)
    target_fg,target_bg=n3_supervision(candidates)
    assert np.array_equal(target_fg,candidates["n3_a"]|candidates["n3_c"])
    assert np.array_equal(target_bg,candidates["n3_b"]|candidates["n3_d"])
    assert not np.any(target_fg&target_bg)


def test_candidate_builder_supports_stricter_fn_only_prompt_agreement():
    shape=(1,1,16);p=np.full(shape,.2,dtype=np.float32)
    confidence=np.linspace(.6,.99,16,dtype=np.float32)
    prompts=np.empty((4,*shape),dtype=np.float32);prompts[0]=p
    prompts[1,0,0]=confidence;prompts[2,0,0]=confidence-.01;prompts[3,0,0]=.4
    valid=np.ones(shape,dtype=bool);regions={"valid":valid,"reliable":np.zeros(shape,bool),"uncertain":valid,"uf":np.zeros(shape,bool),"ub":valid}
    ordinary=build_n_candidates(p,prompts,regions,n1_u0=valid,min_fn_agreement=2)
    strict=build_n_candidates(p,prompts,regions,n1_u0=valid,min_fn_agreement=3)
    assert ordinary["n1_fn"].any() and ordinary["n2_fn"].any()
    assert not strict["n1_fn"].any() and not strict["n2_fn"].any()


def test_n4_covers_all_patch_gate_combinations():
    combos=((True,True),(True,False),(False,True),(False,False))
    assert [n4_patch_mode(h,l) for h,l in combos]==["high+low","high","low","skip"]
    for method in ("N1","N2","N3"):
        assert [refreshed_patch_mode(method,h,l) for h,l in combos]==["high+low","high","skip","skip"]


def test_roi_runtime_slices_and_json_integer_bounds_are_distinct():
    runtime=(slice(83,108),slice(0,297),slice(0,376))
    assert roi_slicer_to_bounds(runtime)==[[83,108],[0,297],[0,376]]
    decoded=roi_bounds_to_slicer([[83,108],[0,297],[0,376]])
    assert all(isinstance(x,slice) for x in decoded)
    assert tuple((x.start,x.stop) for x in decoded)==((83,108),(0,297),(0,376))
    try: roi_slicer_to_bounds([[83,108],[0,297],[0,376]])
    except TypeError: pass
    else: raise AssertionError("JSON bounds were treated as runtime slices")


def test_n4_low_only_patch_has_candidate_gradient_without_high_loss():
    logits = nn.Parameter(torch.tensor([0.1, -0.2]))
    optimizer = torch.optim.SGD([logits], lr=0.1)
    before = logits.detach().clone()
    probability = torch.sigmoid(logits).reshape(1, 1, 1, 1, 2)
    fg = torch.tensor([[[[[True, False]]]]]); bg = ~fg
    assert n4_patch_mode(False, True) == "low"
    loss = compute_refreshed_patch_losses("N4",probability,fg.float(),torch.zeros_like(fg),fg,torch.zeros_like(bg),False,.5,1,1)
    assert loss["mode"]=="low" and not loss["use_high"] and loss["use_low"]
    assert loss["loss_high"].item()==0 and loss["low_patch_voxels"]==1
    loss=loss["loss_total"]
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, logits.detach())


def test_n1_n3_training_loss_path_computes_both_terms_and_changes_gradients():
    target=torch.tensor([1.,0.,1.,0.,1.,0.]).reshape(1,1,1,1,6)
    reliable=torch.tensor([1,1,0,0,0,0],dtype=torch.bool).reshape_as(target)
    low_fg=torch.tensor([0,0,1,0,0,0],dtype=torch.bool).reshape_as(target)
    low_bg=torch.tensor([0,0,0,1,0,0],dtype=torch.bool).reshape_as(target)
    for method in ("N1","N2","N3"):
        both_logits=nn.Parameter(torch.tensor([.2,-.3,.1,.4,-.2,.3]))
        both=compute_refreshed_patch_losses(method,torch.sigmoid(both_logits).reshape_as(target),target,reliable,low_fg,low_bg,True,.5,1.,1.)
        assert both["mode"]=="high+low" and both["loss_high"].item()>0 and both["loss_low"].item()>0
        assert both["low_patch_voxels"]>0
        both["loss_total"].backward();both_gradient=both_logits.grad.detach().clone()
        high_logits=nn.Parameter(torch.tensor([.2,-.3,.1,.4,-.2,.3]))
        empty=torch.zeros_like(low_fg)
        high_only=compute_refreshed_patch_losses(method,torch.sigmoid(high_logits).reshape_as(target),target,reliable,empty,empty,True,.5,1.,1.)
        assert high_only["mode"]=="high" and high_only["loss_low"].item()==0
        high_only["loss_total"].backward()
        assert not torch.allclose(both_gradient,high_logits.grad),method


def test_empty_refreshed_low_directions_are_finite_zero():
    logits = torch.zeros(4, requires_grad=True)
    probability = torch.sigmoid(logits).reshape(1, 1, 1, 1, 4)
    empty = torch.zeros_like(probability, dtype=torch.bool)
    loss = _directional_soft_bce(probability, empty.float(), empty, empty)
    assert loss.item() == 0 and torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.count_nonzero(logits.grad) == 0


def test_lora_context_default_disables_and_explicit_p3a_keeps_adaptation():
    spec = importlib.util.spec_from_file_location("image_benchmark", Path(__file__).parents[1] / "scripts/run_image_level_benchmark.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    model = nn.Sequential(LoRALinear(nn.Linear(2, 2, bias=False), rank=1, alpha=1)).eval()
    with torch.no_grad(): model[0].lora_B.fill_(1)
    x = torch.ones(1, 2)
    adapted = model(x)
    with module.prediction_lora_context(model): source = model(x)
    with module.prediction_lora_context(model, disable_lora=False): restored = model(x)
    assert not torch.allclose(adapted, source)
    assert torch.equal(adapted, restored)


def test_fingerprint_is_stable_and_sensitive():
    assert fingerprint({"x": 1, "y": 2}) == fingerprint({"y": 2, "x": 1})
    assert fingerprint({"x": 1}) != fingerprint({"x": 2})


def test_p3a_checkpoint_and_train_test_cache_binding_validation():
    validate_p3a300_checkpoint_payload({"iteration":300,"student_lora_state":{"lora":torch.ones(1)}})
    validate_p3a300_checkpoint_payload({"iteration":870,"student_lora_state":{"lora":torch.ones(1)}}, expected_iteration=870)
    try:validate_p3a300_checkpoint_payload({"iteration":870,"student_lora_state":{"lora":torch.ones(1)}})
    except ValueError:pass
    else:raise AssertionError("legacy P3a@300 validation default was not preserved")
    for payload in ({"iteration":299,"student_lora_state":{"x":1}},{"iteration":300}):
        try:validate_p3a300_checkpoint_payload(payload)
        except ValueError:pass
        else:raise AssertionError("invalid base checkpoint passed validation")
    train,test=validate_train_test_split(["a","b"],["c"],expected_train=2,expected_test=1)
    assert train==["a","b"] and test==["c"]
    try:validate_train_test_split(["a","b"],["b"],expected_train=2,expected_test=1)
    except ValueError:pass
    else:raise AssertionError("overlapping split passed validation")
    contract={"checkpoint_sha256":"abc"};views={"contract":contract,"status":"complete","expected_train_cases":2,"completed_cases":["a","b"]}
    candidates={"schema":"p3a-refreshed-candidates-v1","status":"complete","case_count":2,"views_contract":contract}
    validate_refreshed_cache_binding("abc",candidates,views,["a","b"])
    try:validate_refreshed_cache_binding("different",candidates,views,["a","b"])
    except ValueError:pass
    else:raise AssertionError("checkpoint/cache mismatch passed validation")


def test_resume_replays_only_missing_or_incomplete_current_evaluation():
    nodes=(300,330,360,390,420,450)
    summary=[{"iteration":n,"group":g} for n in nodes for g in ("train","test","all")]
    cases=[{"iteration":n,"case_id":cid} for n in nodes for cid in ("case-a","case-b")]
    assert current_evaluation_is_complete(summary,cases,nodes,450,2)
    assert not current_evaluation_is_complete([r for r in summary if r["iteration"]!=450],cases,nodes,450,2)
    partial=[r for r in cases if not (r["iteration"]==450 and r["case_id"]=="case-b")]
    assert not current_evaluation_is_complete(summary,partial,nodes,450,2)
    with_missing_older=[r for r in summary if not (r["iteration"]==420 and r["group"]=="test")]
    try:current_evaluation_is_complete(with_missing_older,cases,nodes,450,2)
    except RuntimeError:pass
    else:raise AssertionError("earlier incomplete evaluation should not be replayed")

