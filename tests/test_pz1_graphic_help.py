"""Production pixel parity, PZ1 terminology, paired trial and saved origins."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import threading

import cv2
import numpy as np
import pytest

from test_pz1_procedural_stage3b2a import config
from auto_annotation_tool.gui import z4_pz1_copy as words
from auto_annotation_tool.gui import z4_pz1_help as help_ui
from auto_annotation_tool.gui import z4_quality_measurements as inspection
from auto_annotation_tool.synthetic_plates import render
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile
from auto_annotation_tool.training.pz1_composition import read_composition, project_counts


def test_catalog_is_shared_and_technical_terms_are_confined_to_details():
    assert words.COLUMNS == ('Zbiór', 'Przed', 'Do dodania', 'Maks.', 'Zapisano')
    assert [words.LABELS[k] for k in ('real_mixed', 'synthetic_train_real_evaluation', 'synthetic_experiment')] == [
        'Oryginały z opcjonalnymi dodatkami', 'Wyłącznie syntetyczny TRAIN', 'Całkowicie proceduralny dataset']
    assert len(words.QUALITY_FIELDS) == len(set(words.QUALITY_FIELDS)) == 7
    assert words.HELP['plain'].endswith('Nadal są syntetyczne.')
    assert 'dylatacja' in words.QUALITY_EXPLANATION
    for key in words.QUALITY_FIELDS:
        assert words.HELP[key].endswith('.') and words.LABELS[key].startswith('Min. ')
    for text in (*words.LABELS.values(), *words.HELP.values(), *words.DOMAINS.values()):
        assert not any(t in text.casefold() for t in ('gramatyka','rodowód','protokół','budżet','qc','rdzeń','dylatacja'))
    assert project_counts(dict(train=379,val=47,test=48),dict(train=15)) == dict(train=394,val=47,test=48)


def test_technical_diagnostics_keep_the_cause_and_identify_the_mode():
    from auto_annotation_tool.gui.z4_procedural_plan import operator_message
    for original,proposed in words.DIAGNOSTICS:
        assert operator_message(original)==proposed
    assert operator_message('Niepotwierdzony rodowód pochodnej przed podziałem.') == (
        'Nie potwierdzono pochodzenia obrazu przed podziałem.')


def test_pinned_offline_assets_are_complete():
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    folder=help_ui.EXAMPLES.parent/'lucide'
    data=json.loads((folder/'PZ1_ICONS.json').read_text('utf-8'))
    assert data['version']=='1.88.0' and sha(folder/'LICENSE')==data['license_sha256']
    assert len(data['icons'])==len(help_ui.ICONS)==20
    assert help_ui.ICONS['preset']=='dice-perspective'
    assert [Path(src['source']).stem for src in data['icons']['dice-perspective']['derived_from']]==[
        'box','dice-1','dice-2','dice-3']
    assert help_ui.ICONS['unlocked']=='lock-open'
    assert set(help_ui.ICONS.values())=={r['name'] for r in data['icons'].values()}
    for item in data['icons'].values():
        name=item['name']
        assert sha(folder/'icons'/f'{name}.svg')==item['svg_sha256']
        for size,expected in item['png_sha256'].items():
            assert sha(folder/'icons'/f'{name}-{size}.png')==expected
    examples=json.loads((help_ui.EXAMPLES/'SOURCES.json').read_text('utf-8'))
    assert set(examples['hashes'])=={'photo.jpg','changed.png','base.png','effect.png'}
    for name,expected in examples['hashes'].items():
        assert sha(help_ui.EXAMPLES/name)==expected


@pytest.fixture
def cpu():
    engine=create_backend('cpu')
    try:
        yield engine
    finally:
        engine.close()


@pytest.mark.parametrize('effect',[False,True])
def test_actual_measurements_and_thresholds_do_not_change_raster_or_masks(cpu,effect):
    sample=render.render_clean('FZI099ML','ordinary',seed=78,quality={'supersampling':4,'downsample':'area'},backend=cpu)
    profile=AugmentationProfile(task_target='char',brightness_limit=.16,randomness_mode='fixed').normalized()
    if effect:
        sample=render.with_effects(sample,profile,78,backend=cpu)
    def identity():
        return (sample.image.tobytes(), *(m.tobytes() for m in sample.masks),repr(profile))
    original=identity()
    default=render.DEFAULT_QUALIFICATION_POLICY
    assert default.min_width==2
    for policy in (default,replace(default,min_width=7),replace(default,min_median_contrast=255),
                   replace(default,pixel_contrast=220,min_contrasting_fraction=1.),default):
        report,pixels=inspection.measure(sample,policy)
        assert report==render.evaluate_quality(sample,policy)
        assert identity()==original
        row=report['checks'][2]
        assert row['character']=='I' and row['width']==6
        if policy.min_width==7:
            assert 'Znak I: szerokość 6 px, wymagane co najmniej 7 px.' in [
                inspection.failure_text(f) for f in report['failures']]
        else:
            assert 'BBOX_WIDTH' not in {f['code'] for f in row['failures']}
        gray=cv2.cvtColor(sample.image,cv2.COLOR_BGR2GRAY)
        for i,mask in enumerate(sample.masks):
            d=pixels[i]
            core=mask>=160
            ring=(cv2.dilate((mask>=64).astype(np.uint8),np.ones((5,5),np.uint8))>0)&(np.maximum.reduce(sample.masks)<32)
            assert np.array_equal(d['core'],core) and np.array_equal(d['ring'],ring)
            assert np.array_equal(d['gray'],gray)
            check=report['checks'][i]
            assert (core.sum(),ring.sum())==(check['ink_pixels'],check['ring_pixels'])
            contrast=np.median(gray[ring])-gray[core].astype(float)
            assert np.array_equal(d['contrast'],contrast)
            assert np.array_equal(d['clear'],contrast>=policy.pixel_contrast)
            assert check['contrast_median']==np.median(contrast)
            assert check['contrasting_fraction']==np.mean(d['clear'])
            for array in d.values():
                with pytest.raises(ValueError):
                    array.setflags(write=True)
            for k,code in zip(words.QUALITY_FIELDS,inspection.CODES):
                actual,minimum,passed=inspection.result(check,policy,d,k)
                assert minimum==getattr(policy,'min_contrasting_fraction' if k=='pixel_contrast' else k)
                if k=='pixel_contrast':
                    assert actual==np.mean(d['clear'])
                    assert passed==('CONTRAST_FRACTION' not in {f['code'] for f in check['failures']})
                assert passed==(actual>=minimum)
                if code:
                    assert passed==(code not in {f['code'] for f in check['failures']})


def test_base_percentage_and_output_variants_use_per_category_rounding():
    from auto_annotation_tool.gui.z4_pz1_recipe_view import base_breakdown
    from auto_annotation_tool.training.pz1_procedural_plan import planned_requests
    cfg=config()
    cfg.update(clean_percent=50,variants=3)
    cfg['entries'][0]['count']=5
    assert base_breakdown('val',cfg)=='VAL · bazy bez efektów 2/5 (40,0%) · z efektami 3 × 3 = 9 obrazów'
    assert planned_requests(cfg)==11
    cfg['entries'].append(dict(cfg['entries'][0],category='historic'))
    assert '4/10 (40,0%)' in base_breakdown('train',cfg)
    assert planned_requests(cfg)==22


def test_active_material_includes_holdouts_and_preserves_unknown(tmp_path):
    records=[]
    def add(role,name,**origin):
        rel=f'images/{role}/{name}.png'
        path=tmp_path/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b'fixture')
        records.append(dict(image_path=rel,**origin))
    add('train','base',origin='SYNTH_GENERATED')
    add('val','effect',origin='AUG_SYNTH')
    add('test','old',procedural_root='old')
    add('train','derived',origin='AUG_REAL')
    add('train','unverified')
    add('train','photo',material_origin='original')
    records.append(dict(image_path=records[0]['image_path'],reference_only=True,material_origin='original'))
    (tmp_path/'metadata_manifest.json').write_text(json.dumps(dict(items=records)),'utf-8')
    data=read_composition(tmp_path)
    assert data['counts']==dict(train=4,val=1,test=1,total=6)
    assert data['origins']==dict(real=1,augmentation=1,procedural=3,unknown=1)
    assert data['plain']==data['effects']==data['unclassified']==1
    assert data['by_role']['test']==dict(procedural=1)


def test_comparison_shares_one_render_for_both_policies(cpu,monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg=config()
    cfg.update(seed=78,clean_percent=50)
    original=copy.deepcopy(cfg)
    policy=render.DEFAULT_QUALIFICATION_POLICY
    profile=AugmentationProfile(task_target='char',brightness_limit=.16,randomness_mode='fixed').normalized()
    rendered=[]
    def observe(func):
        def wrapper(*args,**kwargs):
            result=func(*args,**kwargs)
            rendered.append(hashlib.sha256(result.image.tobytes()).hexdigest())
            return result
        return wrapper
    for attr in ('render_clean','with_effects'):
        monkeypatch.setattr(render,attr,observe(getattr(render,attr)))
    stop=threading.Event()
    outcome=inspection.trial(cfg,profile,cpu,policy,replace(policy,min_median_contrast=255),stop)
    assert len(rendered)==30 and outcome['count']==20
    assert set(outcome['image_sha256'])<=set(rendered)
    assert outcome['saved']['accepted']==20 and outcome['edited']['rejected']==20
    assert outcome['edited']['reasons']['typowy kontrast']==20
    stop.set()
    assert inspection.trial(cfg,profile,cpu,policy,policy,stop) is None
    assert len(rendered)==30 and cfg==original and not list(tmp_path.iterdir())
