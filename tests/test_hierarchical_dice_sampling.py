from types import SimpleNamespace
import torch
import pytest
from cue_sfda.engine.hierarchical_sampling import sample_primary_case


def fixture_cases():
    cases=[SimpleNamespace(name=f'h{i}') for i in range(47)] + [SimpleNamespace(name=f'l{i}') for i in range(34)]
    route={c.name:('high' if c.name.startswith('h') else 'low') for c in cases}
    return cases,route


def test_quality_sampler_10000_draw_probability_and_group_uniformity():
    cases,route=fixture_cases();g=torch.Generator().manual_seed(42)
    groups={'high':0,'low':0};counts={c.name:0 for c in cases}
    for _ in range(10000):
        case,group=sample_primary_case(cases,route,g,mode='quality_guided',high_probability=.75)
        groups[group]+=1;counts[case.name]+=1
        assert route[case.name]==group
    assert abs(groups['high']/10000-.75)<.02
    assert abs(groups['low']/10000-.25)<.02
    assert max(counts[n] for n in counts if n.startswith('h'))-min(counts[n] for n in counts if n.startswith('h'))<100
    assert max(counts[n] for n in counts if n.startswith('l'))-min(counts[n] for n in counts if n.startswith('l'))<100


def test_sampler_rng_state_resume_is_exact():
    cases,route=fixture_cases();g1=torch.Generator().manual_seed(2026)
    for _ in range(137):sample_primary_case(cases,route,g1,mode='quality_guided')
    saved=g1.get_state();expected=[sample_primary_case(cases,route,g1,mode='quality_guided') for _ in range(300)]
    g2=torch.Generator();g2.set_state(saved)
    actual=[sample_primary_case(cases,route,g2,mode='quality_guided') for _ in range(300)]
    assert [(x.name,y) for x,y in actual]==[(x.name,y) for x,y in expected]


def test_sampler_rejects_empty_group_and_bad_probability():
    cases,route=fixture_cases()
    with pytest.raises(ValueError,match='no fitting cases'):
        sample_primary_case([SimpleNamespace(name='h')],{'h':'high'},torch.Generator().manual_seed(1),mode='quality_guided',high_probability=0)
    with pytest.raises(ValueError,match='high_probability'):
        sample_primary_case(cases,route,torch.Generator().manual_seed(1),mode='quality_guided',high_probability=1.1)


def test_uniform_mode_keeps_uniform_draw_contract():
    cases,route=fixture_cases();g=torch.Generator().manual_seed(42)
    draws=[sample_primary_case(cases,route,g,mode='uniform') for _ in range(10000)]
    assert all(group=='uniform' for _,group in draws)
    assert all(case in cases for case,_ in draws)


def test_internal_stage2_membership_excludes_validation_from_training(tmp_path):
    import csv
    from cue_sfda.engine.p3a_stage2 import _load_stage2_groups
    protocol=__import__('pathlib').Path(__file__).resolve().parents[1]/'analysis/hierarchical_dice_self_training'
    split=list(csv.DictReader((protocol/'internal_split.csv').open()))
    route=protocol/'quality_route_case_names.csv'
    fit=[SimpleNamespace(name=r['case_id']) for r in split if r['split']=='fit']
    val=[SimpleNamespace(name=r['case_id']) for r in split if r['split']=='validation']
    cfg={'liver_dice_protocol':{'defer_test_until_locked':True},'liver_quality_sampling':{'quality_route_csv':str(route),'fit_validation_split_csv':str(protocol/'internal_split.csv')}}
    groups=_load_stage2_groups(cfg,fit,val)
    assert len(groups)==101
    assert all('train' in groups[c.name] and 'validation' not in groups[c.name] for c in fit)
    assert all(groups[c.name]=={'validation'} for c in val)
    assert not any('test' in memberships for memberships in groups.values())
