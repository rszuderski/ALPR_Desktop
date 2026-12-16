"""Procedural qualification configuration and accounting. Only tmp_path datasets."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import tempfile
import threading

import cv2
import numpy as np
import pytest
from auto_annotation_tool.synthetic_plates import render as r, batch as b
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.training import dataset_augmentation as a
from auto_annotation_tool.training.procedural_preview_snapshot import sample_snapshot, _entries

PROFILE=a.AugmentationProfile(task_target='char',randomness_mode='fixed',dark_relief_strength=0,night_light_strength=0)


def test_policy_roundtrip_and_reject_unknown_modes():
    p=r.QualificationPolicy(min_width=3,min_median_contrast=23.5,min_contrasting_fraction=.8)
    record=r.qualification_policy_record(p)
    assert r.qualification_policy_from_record(json.loads(json.dumps(record)))==p
    assert r.qualification_policy_sha256(p)!=r.qualification_policy_sha256()
    assert r.qualification_policy_from_record(None)==r.DEFAULT_QUALIFICATION_POLICY
    for key,value in [('enforcement','report_only'),('scope','all_real_crops'),('version','unknown')]:
        with pytest.raises(ValueError):r.qualification_policy_from_record(dict(record,**{key:value}))
    bad=copy.deepcopy(record);bad['thresholds']['core_mask_threshold']=1
    with pytest.raises(ValueError):r.qualification_policy_from_record(bad)
    bad=copy.deepcopy(record);bad['thresholds']['min_width']=0
    with pytest.raises(ValueError):r.qualification_policy_from_record(bad)


def test_strict_policy_preview_does_not_bypass_training_writer(tmp_path):
    policy=r.QualificationPolicy(min_width=10000)
    base=r.render_clean('CNA39','historic',seed=55)
    assert r.evaluate_quality(base,policy)['status']=='rejected'
    with pytest.raises(r.QualityRejected):b._write_sample(tmp_path,'blocked',base,policy=policy)
    assert not list(tmp_path.rglob('*.png'))
    with pytest.raises(ValueError):b._write_preview_sample(tmp_path,base,policy=policy)
    with tempfile.TemporaryDirectory(prefix='alpr-procedural-preview-',dir=tmp_path) as folder:
        row=b._write_preview_sample(Path(folder),base,policy=policy)
        assert (Path(folder)/row['image_path']).exists()
        assert base.reference['quality']['status']=='rejected'
    assert not list(tmp_path.rglob('*.png'))


def test_custom_policy_reaches_sealed_editor_without_changing_base(tmp_path):
    backend=create_backend('cpu')
    try:
        policy=r.QualificationPolicy(min_width=10000)
        base=r.render_clean('CNA39','historic',seed=55,backend=backend)
        with tempfile.TemporaryDirectory(prefix='alpr-procedural-preview-',dir=tmp_path) as folder:
            root=Path(folder);row=b._write_preview_sample(root,base,policy=policy)
            (root/'data.yaml').write_text('names: '+json.dumps(list(r.ALPHABET)),encoding='utf-8')
            original=copy.deepcopy(base.reference)
            with sample_snapshot(base,root,row) as desc:
                manifest=dict(items=[dict(row,plate_layout_gt=base.reference['plate_layout_gt'],procedural_preview=desc)])
                (root/'metadata_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
                ok,msg,payload=a.preview_augmentation_image(root/row['image_path'],PROFILE,procedural_backend=backend,procedural_quality_policy=policy)
                assert ok,msg
                assert payload['render_valid'] and not payload['train_qualified'] and not payload['variant_valid']
                for field in ('procedural_quality','procedural_base_quality'):
                    assert payload[field]['thresholds']['min_width']==10000
                    assert payload[field]['qualification_policy_sha256']==r.qualification_policy_sha256(policy)
                assert base.reference==original
    finally:backend.close()
    assert not _entries


def _one_known_plate(monkeypatch):
    # Fix only the planned plate for stable, small qualification fixtures. The
    # production planner is independently exercised by the existing regressions.
    number=SimpleNamespace(text='CNA39',category='historic',geometry='car_single')
    plan=dict(requested_entries=[dict(geometry='car_single',category='historic',count=1,prefixes=[])])
    monkeypatch.setattr(b,'plan_numbers',lambda *args,**kwargs:([number],copy.deepcopy(plan)))


def test_all_rejected_base_keeps_complete_accounting_without_dataset(tmp_path,monkeypatch):
    _one_known_plate(monkeypatch)
    policy=r.QualificationPolicy(min_width=10000)
    config=dict(counts={'historic':1},seed=55,clean_percent=0,variants=2,
        qualification_policy=r.qualification_policy_record(policy))
    def forbidden(*args,**kwargs):raise AssertionError('Do not render effect after base rejection')
    monkeypatch.setattr(b,'with_effects',forbidden)
    with pytest.raises(ValueError,match='żadna kwalifikowana próbka'):
        b.generate_batch(tmp_path,'Rejected',config)
    roots=list(tmp_path.glob('.Rejected_*.pending'));assert len(roots)==1
    root=roots[0];receipt=b.read(root/'qualification_summary.json');summary=receipt['summary']
    assert receipt['state']=='no_qualified_output'
    q=summary['qualification_accounting']
    assert (q['planned_requests'],q['processed_requests'],q['rendered_outputs'],q['accepted_outputs'],q['rejected_requests'],q['unprocessed_requests'])==(2,2,0,0,2,0)
    assert q['rejected_by_reason']=={'QUALITY_REJECTED_BASE':2}
    for char in 'CNA39':
        assert q['lost_requested_characters'][char]==2
        assert q['quality_failure_glyphs_by_request'][char]==2
        assert q['accepted_characters'][char]==0
    rows=list(b._journal(root));assert len(rows)==2
    assert all(row['qualification_stage']=='base' and not row['rendered_output'] for row in rows)
    assert all(len(row['qualification']['checks'])==5 for row in rows)
    assert not (root/'data.yaml').exists() and not list(root.rglob('*.png'))


def test_mixed_output_quality_rejection_is_counted_and_not_written(tmp_path,monkeypatch):
    _one_known_plate(monkeypatch)
    calls=[];original=r.with_effects
    def effects(base,profile,seed,**kwargs):
        result=original(base,PROFILE,55,backend=kwargs.get('backend'),sample_variation=False)
        calls.append(seed)
        if len(calls)==1:result.image[:]=0
        return result
    monkeypatch.setattr(b,'with_effects',effects)
    cfg=dict(counts={'historic':1},seed=55,clean_percent=0,variants=2,
        qualification_policy=r.qualification_policy_record())
    ready=b.generate_batch(tmp_path,'Mixed',cfg);root=Path(ready['path'])
    assert ready['state']=='complete';assert b.verify_dataset(root)['train']==1
    q=ready['summary']['qualification_accounting']
    assert (q['planned_requests'],q['processed_requests'],q['rendered_outputs'],q['accepted_outputs'],q['rejected_requests'])==(2,2,2,1,1)
    assert q['rejected_by_reason']=={'QUALITY_REJECTED_OUTPUT':1}
    assert all(q['lost_requested_characters'][c]==q['accepted_characters'][c]==q['quality_failure_glyphs_by_request'][c]==1 for c in 'CNA39')
    rows=list(b._journal(root));assert rows[0]['status']=='rejected' and rows[1]['status']=='accepted'
    assert len(rows[0]['qualification']['checks'])==5
    assert len(list((root/'images/train').glob('*.png')))==1
    manifest=b.read(root/'procedural_manifest.json')
    assert manifest['config']['qualification_policy']==r.qualification_policy_record()
    assert manifest['qualification_summary_sha256']==b.sha(root/'qualification_summary.json')
    assert manifest['batch_id']==b.canonical_hash(manifest['config'])


def test_policy_identity_resume_and_summary_tampering(tmp_path,monkeypatch):
    _one_known_plate(monkeypatch)
    cfg=dict(counts={'historic':1},seed=55,clean_percent=100,qualification_policy=r.qualification_policy_record())
    first=b.generate_batch(tmp_path,'Policy',cfg);root=Path(first['path'])
    old_hashes={p.relative_to(root):b.sha(p) for p in root.rglob('*') if p.is_file()}
    assert b.generate_batch(tmp_path,'Policy',cfg)['reused']
    changed=dict(cfg,qualification_policy=r.qualification_policy_record(r.QualificationPolicy(min_width=1)))
    second=b.generate_batch(tmp_path,'Policy',changed)
    assert Path(second['path'])!=root
    assert old_hashes=={p.relative_to(root):b.sha(p) for p in root.rglob('*') if p.is_file()}
    manifest=b.read(root/'procedural_manifest.json');assert manifest['config']['qualification_policy']==cfg['qualification_policy']
    summary=root/'qualification_summary.json';summary.write_bytes(summary.read_bytes()+b' ')
    with pytest.raises(ValueError,match='rozliczenie kwalifikacji'):b.verify_dataset(root)


def test_integrity_failure_stops_instead_of_counting_as_quality_rejection(tmp_path,monkeypatch):
    _one_known_plate(monkeypatch)
    original=b.render_clean
    def invalid(*args,**kwargs):
        sample=original(*args,**kwargs);sample.reference['glyphs'][0]['class_id']=99;return sample
    monkeypatch.setattr(b,'render_clean',invalid)
    with pytest.raises(r.SampleIntegrityError):
        b.generate_batch(tmp_path,'Broken',dict(counts={'historic':1},seed=55,clean_percent=100))
    root=next(tmp_path.glob('.Broken_*.pending'))
    failure=b.read(root/'last_generation_failure.json');assert failure['reason_code']=='INTEGRITY_ERROR'
    q=b.read(root/'qualification_summary.json')['summary']['qualification_accounting']
    assert q['rejected_requests']==q['processed_requests']==0 and q['unprocessed_requests']==1
    assert not (root/'data.yaml').exists()
