import importlib.util
from pathlib import Path

import torch

from cue_sfda.engine.otsu_ema_self_training import p3a_high_bce
from cue_sfda.engine.p3a_refreshed_supervision import compute_refreshed_patch_losses
from cue_sfda.engine.p3a_stage2 import _directional_soft_bce

ROOT = Path(__file__).resolve().parents[1]

def load_search():
    spec=importlib.util.spec_from_file_location('liver_n1_search',ROOT/'scripts/liver_n1/search.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def test_stage1_search_sizes_and_lora_scaling():
    search=load_search()
    assert len(search.stage1a_specs())==13
    assert len(search.stage2_specs())==14
    cfg=search.apply_spec({'model':{},'train':{},'ema_self_training':{},'liver_n1_search':{}},{'rank':4})
    assert cfg['model']['lora_rank']==4 and cfg['model']['lora_alpha']==8
    assert cfg['liver_n1_search']['config_parameters']['lora_alpha_over_rank']==2

def test_stage2_directional_weights_default_to_exact_n1_average():
    prob=torch.tensor([.15,.3,.7,.9],requires_grad=True).reshape(1,1,1,1,4)
    fn=torch.tensor([1,0,0,0],dtype=torch.bool).reshape_as(prob)
    fp=torch.tensor([0,0,1,0],dtype=torch.bool).reshape_as(prob)
    target=fn.float()
    expected=_directional_soft_bce(prob,target,fn,fp)
    default=compute_refreshed_patch_losses('N1',prob,target,torch.ones_like(fn),fn,fp,True,.5,1.,1.)['loss_low']
    assert torch.equal(expected,default)
    weighted=compute_refreshed_patch_losses('N1',prob,target,torch.ones_like(fn),fn,fp,True,.5,1.,1.,low_loss_weight=.25,fn_loss_weight=.5,fp_loss_weight=2.)['loss_low']
    assert torch.isfinite(weighted) and weighted.item()!=default.item()

def test_stage1_balance_search_changes_actual_p3a_bce():
    logits=torch.tensor([2.,-1.,-.5,-.5],requires_grad=True).reshape(1,1,1,1,4)
    target=torch.tensor([1.,0.,0.,0.]).reshape_as(logits)
    weight=torch.ones_like(target)
    balanced=p3a_high_bce(logits,target,weight,balanced=True)
    unbalanced=p3a_high_bce(logits,target,weight,balanced=False)
    assert torch.isfinite(balanced) and torch.isfinite(unbalanced)
    assert not torch.isclose(balanced,unbalanced)
