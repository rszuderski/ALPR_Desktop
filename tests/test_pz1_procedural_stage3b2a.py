"""3B2A: frozen configuration and native final composition on tiny fixtures."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import copy
import hashlib
import json
import cv2
import numpy as np
import pytest
import yaml
from auto_annotation_tool.training import pz1_procedural_plan as p
from auto_annotation_tool.synthetic_plates import batch as b,render as r
from auto_annotation_tool.synthetic_plates.grammar import ALPHABET
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile


def config():
    return dict(entries=[dict(geometry='car_single',category='ordinary',count=2,prefixes=[])],seed=55,mode='random',targets={},
        clean_percent=100,variants=1,effects=asdict(AugmentationProfile(task_target='char').normalized()),
        render_quality={'supersampling':2,'downsample':'area'},context={'project':'','iteration':0},backend='cpu',
        qualification_policy=r.qualification_policy_record())


def test_frozen_plan_units_and_binding(tmp_path):
    bound=p.binding(tmp_path,config()['context'])
    cfg=config();cfg['entries'][0]['count']=5;cfg['clean_percent']=50;cfg['variants']=3
    plan=p.create_plan(cfg,bound)
    assert plan['planned_requests']==11  # round(2.5)==2, three remaining bases x 3
    assert p.validate_plan(plan,bound)==plan
    cfg['entries'][0]['count']=7
    assert plan['config']['entries'][0]['count']==5
    wrong=copy.deepcopy(plan);wrong['config']['seed']+=1
    with pytest.raises(ValueError):p.validate_plan(wrong,bound)
    other=tmp_path/'other';other.mkdir()
    with pytest.raises(ValueError,match='Zmieniono'):p.validate_plan(plan,p.binding(other,cfg['context']))
    changed=copy.deepcopy(plan['config']);changed['mode']='targeted'
    with pytest.raises(ValueError,match='celu'):p.create_plan(changed,bound)


def test_capture_guard_and_no_hidden_plan_activation(tmp_path,monkeypatch):
    from auto_annotation_tool.gui import z4_procedural_plan as u
    bound=p.binding(tmp_path,config()['context']);plan=p.create_plan(config(),bound)
    monkeypatch.setattr(u,'current_binding',lambda host,info:bound)
    host=SimpleNamespace(_pz1_procedural_plan=plan,_pz1_procedural_editing=False)
    info={'ok':True,'has_generated':False}
    from dataclasses import replace
    mixed=AugmentationProfile(task_target='char',extra_count=0).normalized()
    captured=u.capture_plan(host,info,mixed)
    assert captured['procedural']==plan and captured['real_image_budget']==0
    combined=u.capture_plan(host,info,replace(mixed,extra_count=1,enabled=True))
    assert combined['real_image_budget']==1 and combined['procedural']==plan
    synthetic=u.capture_plan(host,info,replace(mixed,train_composition='synthetic_only'))
    assert synthetic['composition']=='synthetic_only'
    host._pz1_procedural_editing=True
    with pytest.raises(ValueError,match='Zakończ'):u.capture_plan(host,info,mixed)
    host._pz1_procedural_editing=False;host._pz1_procedural_plan=None
    assert u.capture_plan(host,info,mixed) is None


def real_fixture(root):
    rows=[]
    for i,split in enumerate(('train','val','test')):
        for kind in ('images','labels'):(root/kind/split).mkdir(parents=True,exist_ok=True)
        im=root/'images'/split/f'real_{i}.png';lab=root/'labels'/split/f'real_{i}.txt'
        img=np.full((64,256,3),100+i*30,np.uint8);img[10:25,20:33]=0
        assert cv2.imwrite(str(im),img)
        lab.write_text('10 0.1 0.3 0.05 0.2\n',encoding='utf-8')
        source_hash=hashlib.sha256(('photo '+str(i)).encode()).hexdigest()
        rows.append(dict(pid='real-'+str(i),image_path=im.relative_to(root).as_posix(),label_path=lab.relative_to(root).as_posix(),
            image_sha256=b.sha(im),label_sha256=b.sha(lab),split=split,material_origin='original',
            source_image_id='img-sha256-'+source_hash))
    (root/'data.yaml').write_text(yaml.safe_dump(dict(train='images/train',val='images/val',test='images/test',nc=36,names=list(ALPHABET))),encoding='utf-8')
    (root/'metadata_manifest.json').write_text(json.dumps(dict(dataset_type='char_yolo_detect',items=rows,plate_count=3,character_count=3,augmentation_mode='source_only')),encoding='utf-8')
    (root/'mz_training_variant_manifest.json').write_text(json.dumps(dict(generated_images=0,representation_required=False)),encoding='utf-8')
    return root


def digests(root):return {x.relative_to(root).as_posix():b.sha(x) for x in root.rglob('*') if x.is_file()}


def test_native_composition_keeps_source_and_holdouts(tmp_path):
    source=real_fixture(tmp_path/'real');before=digests(source)
    plan=p.create_plan(config(),p.binding(source,config()['context']))
    parent=tmp_path/'datasets';parts,_,dest=p.allocate_paths(parent)
    result=p.execute_plan(source,plan,parts,dest,workspace=tmp_path/'workspace')
    assert result['counts']==dict(train=3,val=1,test=1,total=5)
    assert digests(source)==before
    record=b.read(dest/'procedural_composition.json')['pz1_execution']
    assert record['counts']['originals_in_train']==1 and record['counts']['procedural_in_train']==2
    assert record['plan']==plan and record['train_before']['A']==1
    assert record['train_after']['A']>=1 and record['val_test_unchanged']
    assert not (dest/'mz_training_variant_manifest.json').exists()
    assert (dest/'_pz1_source_reports/mz_training_variant_manifest.json').read_bytes()==(source/'mz_training_variant_manifest.json').read_bytes()
    for split in ('val','test'):
        for kind in ('images','labels'):
            assert digests(source/kind/split)==digests(dest/kind/split)
    assert b.verify_dataset(dest)['total']==5


def test_balanced_uses_final_real_train_not_other_paths(tmp_path,monkeypatch):
    source=real_fixture(tmp_path/'real');cfg=config();cfg['mode']='balanced'
    cfg['histogram_source']=str(tmp_path/'wrong')
    plan=p.create_plan(cfg,p.binding(source,cfg['context']))
    captured={}
    def stop(parent,name,config,**kwargs):
        captured.update(config);raise ValueError('controlled stop before output')
    monkeypatch.setattr(b,'generate_batch',stop)
    with pytest.raises(ValueError,match='controlled stop'):
        p.execute_plan(source,plan,tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    assert captured['train_histogram']['A']==1 and sum(captured['train_histogram'].values())==1
    assert 'histogram_source' not in captured and not (tmp_path/'out').exists()


def test_rejects_preaugmented_source_before_generation(tmp_path,monkeypatch):
    source=real_fixture(tmp_path/'real');plan=p.create_plan(config(),p.binding(source,config()['context']))
    (source/'augmentation_manifest.json').write_text(json.dumps({'generated_files':[{}]}),encoding='utf-8')
    before=digests(source)
    def forbidden(*args,**kwargs):pytest.fail('Generation must not start on an already augmented base')
    monkeypatch.setattr(b,'generate_batch',forbidden)
    with pytest.raises(ValueError,match='pierwotny split'):p.execute_plan(source,plan,tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    assert digests(source)==before and not (tmp_path/'out').exists()
