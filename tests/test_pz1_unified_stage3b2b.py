"""3B2B: one native execution envelope, bounded allocation, composition.

The controlled real-engine fixture tests orchestration and real manifest
validation; the last test exercises the actual native real renderer too.
"""
from dataclasses import asdict,replace
from pathlib import Path
from types import SimpleNamespace
import copy
import hashlib
import json
import cv2
import numpy as np
import pytest
import yaml
from auto_annotation_tool.training import pz1_procedural_plan as p,pz1_unified_plan as u
from auto_annotation_tool.synthetic_plates import batch as b,render as r
from auto_annotation_tool.synthetic_plates.grammar import ALPHABET
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile


def config():
    return dict(entries=[dict(geometry='car_single',category='ordinary',count=2,prefixes=['WI'])],seed=55,mode='random',targets={},
        clean_percent=100,variants=1,effects=asdict(AugmentationProfile(task_target='char').normalized()),
        render_quality={'supersampling':2,'downsample':'area'},context={'project':'','iteration':0},backend='cpu',
        qualification_policy=r.qualification_policy_record())


def real_fixture(root):
    rows=[]
    for i,split in enumerate(('train','val','test')):
        for kind in ('images','labels'):(root/kind/split).mkdir(parents=True,exist_ok=True)
        im=root/'images'/split/f'real_{i}.png';lab=root/'labels'/split/f'real_{i}.txt'
        img=np.full((64,256,3),150+i*30,np.uint8);img[12:26,20:33]=0
        assert cv2.imwrite(str(im),img)
        lab.write_text('10 0.103515625 0.296875 0.05078125 0.21875\n',encoding='utf-8')
        source_hash=hashlib.sha256(('photo '+str(i)).encode()).hexdigest()
        rows.append(dict(pid='real-'+str(i),image_path=im.relative_to(root).as_posix(),label_path=lab.relative_to(root).as_posix(),
            image_sha256=b.sha(im),label_sha256=b.sha(lab),split=split,material_origin='original',
            source_image_id='img-sha256-'+source_hash))
    (root/'data.yaml').write_text(yaml.safe_dump(dict(train='images/train',val='images/val',test='images/test',nc=36,names=list(ALPHABET))),encoding='utf-8')
    (root/'metadata_manifest.json').write_text(json.dumps(dict(dataset_type='char_yolo_detect',items=rows,plate_count=3,character_count=3,augmentation_mode='source_only')),encoding='utf-8')
    return root


def digests(root):return {x.relative_to(root).as_posix():b.sha(x) for x in root.rglob('*') if x.is_file()}


def make_plan(source,goals,*,budget=1,proc=True,composition='mixed'):
    cfg=config();bound=p.binding(source,cfg['context'])
    profile=AugmentationProfile(task_target='char',extra_count=budget,enabled=budget>0,sample_size=1,
        train_composition=composition,randomness_mode='fixed',mz_geometry_on_crop=True,mz_work_area_mode='original',
        brightness_limit=.08,dark_relief_strength=0,night_light_strength=0).normalized()
    return u.create_plan(p.create_plan(cfg,bound) if proc else None,bound,profile,goals)


def controlled_real_engine(stage,profile,progress_callback=None,balance_plan=None):
    # Deliberately use the native manifest fields and Windows-style relative
    # paths (Path provides platform separators). The composer/finalizer is real.
    source=stage/'images/train/real_0.png';label=stage/'labels/train/real_0.txt'
    files=[]
    for i in range(profile.extra_count):
        image=stage/'images/train'/f'real_0__aug_{i+1}.png';out_label=stage/'labels/train'/f'real_0__aug_{i+1}.txt'
        arr=cv2.imread(str(source));arr[0,0]=i+1;assert cv2.imwrite(str(image),arr);out_label.write_bytes(label.read_bytes())
        files.append(dict(image=str(image.relative_to(stage)),label=str(out_label.relative_to(stage)),
            source_image=str(source.relative_to(stage)),source_label=str(label.relative_to(stage)),source_key='real_0',
            source_image_sha256=b.sha(source),source_label_sha256=b.sha(label),output_image_sha256=b.sha(image),
            output_label_sha256=b.sha(out_label),geometry={},material_origin='synthetic'))
    stats=dict(completion_ok=True,generated=len(files),train_before=1,train_after=1+len(files),attempts=len(files),skipped=0)
    b.atomic(stage/'augmentation_manifest.json',b.json_bytes(dict(schema='augmentation_profile_v1',profile=asdict(profile),stats=stats,generated_files=files)))
    return True,'controlled fixture',stats


def test_frozen_goal_units_and_budget(tmp_path):
    source=real_fixture(tmp_path/'base');plan=make_plan(source,{'A':4,'Q':2},budget=1)
    assert u.validate_plan(plan)==plan and plan['real_image_budget']==1 and plan['procedural_request_budget']==2
    assert u.remaining(plan['goals'],{'A':1})=={'A':3,'Q':2}
    wrong=copy.deepcopy(plan);wrong['goals']['A']=5
    with pytest.raises(ValueError,match='zamrożony'):u.validate_plan(wrong)
    for goals in ({'A':1.5},{'A':-1},{'!':1},{'A':True}):
        with pytest.raises(ValueError):u.normalize_goals(goals)
    from auto_annotation_tool.training.character_class_distribution import plan_character_train_augmentation
    native=plan_character_train_augmentation(source,target_count=0,extra_count_by_symbol={'A':10,'Q':2},max_planned_images=1)
    assert native.planned_images==1 and native.predicted_deficit_after['A']==9 and native.predicted_deficit_after['Q']==2


@pytest.mark.parametrize('composition',['mixed','synthetic_only'])
def test_combined_preserves_holdouts_and_real_parent(tmp_path,monkeypatch,composition):
    source=real_fixture(tmp_path/'base');before=digests(source)
    from auto_annotation_tool.training import dataset_augmentation as a
    monkeypatch.setattr(a,'augment_yolo_dataset_train_split',controlled_real_engine)
    plan=make_plan(source,{'A':1,'W':1,'Q':1},composition=composition)
    result=p.execute_plan(source,plan,tmp_path/'parts',tmp_path/'datasets'/'final',workspace=tmp_path/'workspace')
    dest=Path(result['dataset_path']);record=b.read(dest/'pz1_train_composition.json');counts=record['counts']
    assert counts['real_augmentation_in_train']==1 and counts['procedural_in_train']==2
    assert counts['originals_in_train']==int(composition=='mixed')
    assert record['remaining_after_real']=={'Q':1,'W':1}
    assert record['procedural']['targets']=={'Q':1,'W':1}
    assert record['unmet_goals']=={'Q':1}
    assert record['goal_status']=='TARGET_NOT_REACHED' and record['val_test_unchanged']
    assert record['accepted_additional_characters']['A']>=1 and record['train_after']['Q']==0
    assert b.verify_dataset(dest)['total']==counts['train']+2
    assert digests(source)==before
    for split in ('val','test'):
        for kind in ('images','labels'):assert digests(source/kind/split)==digests(dest/kind/split)
    if composition=='synthetic_only':
        assert not (dest/'images/train/real_0.png').exists()
        assert b.sha(dest/'augmentation_sources/images/train/real_0.png')==b.sha(source/'images/train/real_0.png')
    assert b.read(dest/'train_composition.json')['counts']==counts
    inventory=b.read(dest/'training_source_hashes.json')
    assert inventory['sample_count']==counts['train']+2 and inventory['status']=='complete'
    assert (dest/'_pz1_source_reports/real_augmentation_manifest.json').is_file()
    assert (dest/'_pz1_source_reports/procedural_generation_journal.jsonl').is_file()


def test_goal_reached_real_only_skips_procedural(tmp_path,monkeypatch):
    source=real_fixture(tmp_path/'base');before=digests(source)
    from auto_annotation_tool.training import dataset_augmentation as a
    monkeypatch.setattr(a,'augment_yolo_dataset_train_split',controlled_real_engine)
    def forbidden(*args,**kwargs):pytest.fail('Do not spend unused procedural budget after reaching shared goal')
    monkeypatch.setattr(b,'generate_batch',forbidden)
    result=p.execute_plan(source,make_plan(source,{'A':1}),tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    record=result['unified_pz1'];assert record['procedural']['state']=='goals_already_reached'
    assert record['counts']['train']==2 and not record['unmet_goals']
    assert digests(source)==before


def test_failed_real_stage_is_not_admitted(tmp_path,monkeypatch):
    source=real_fixture(tmp_path/'base');before=digests(source)
    from auto_annotation_tool.training import dataset_augmentation as a
    monkeypatch.setattr(a,'augment_yolo_dataset_train_split',lambda *args,**kwargs:(False,'controlled failure',{'generated':0}))
    monkeypatch.setattr(b,'generate_batch',lambda *args,**kwargs:pytest.fail('Failed native stage cannot be hidden'))
    with pytest.raises(ValueError,match='nieukończona'):p.execute_plan(source,make_plan(source,{'A':1}),tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    assert not (tmp_path/'out').exists() and digests(source)==before


def test_real_native_renderer_one_image(tmp_path):
    source=real_fixture(tmp_path/'base');before=digests(source)
    # Real-source augmentation with no procedural batch, same shared contract.
    result=p.execute_plan(source,make_plan(source,{'A':1},proc=False),tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    record=result['unified_pz1']
    assert record['real']['accepted']==1 and record['procedural']['state']=='disabled'
    assert record['train_after']['A']==2 and record['counts']['train']==2 and not record['unmet_goals']
    assert digests(source)==before
