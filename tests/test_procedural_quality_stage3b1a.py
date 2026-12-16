"""PZ1 3B1A: real MZ samples, no production data."""
from contextlib import contextmanager
from dataclasses import replace
import copy
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from auto_annotation_tool.synthetic_plates import render as r
from auto_annotation_tool.synthetic_plates.batch import _write_sample
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.training import dataset_augmentation as a
from auto_annotation_tool.training.procedural_preview_snapshot import sample_snapshot, _entries

PROFILE=a.AugmentationProfile(task_target='char',randomness_mode='fixed',dark_relief_strength=0,night_light_strength=0)

@pytest.mark.parametrize('geometry,text,category', [('car_single','CNA39','historic'),('motorcycle','BLM74','historic')])
def test_all_glyphs_measured_and_production_rejects(tmp_path,geometry,text,category):
    base=r.qualify(r.render_clean(text,category,seed=55,geometry=geometry))
    p=base.reference['quality'];assert p['status']=='qualified'
    assert p['thresholds']['min_median_contrast']==18 and p['thresholds']['min_contrasting_fraction']==.65
    assert len(p['checks'])==len(text)
    image=base.image.copy();ref=copy.deepcopy(base.reference)
    black=replace(base,image=np.zeros_like(base.image),reference=copy.deepcopy(ref))
    evaluated=r.evaluate_quality(black)
    assert black.reference==ref
    assert evaluated['status']=='rejected' and len(evaluated['checks'])==len(text)
    assert all(c['contrast_median']==0 and c['contrasting_fraction']==0 for c in evaluated['checks'])
    assert all({'MEDIAN_CONTRAST','CONTRAST_FRACTION'}<=set(f['code'] for f in c['failures']) for c in evaluated['checks'])
    json.dumps(evaluated,allow_nan=False)
    with pytest.raises(r.QualityRejected):r.qualify(black)
    assert black.reference['quality']==evaluated
    with pytest.raises(r.QualityRejected):_write_sample(tmp_path,'rejected',black)
    assert not list(tmp_path.rglob('*.png')) and not list(tmp_path.rglob('*.txt'))
    assert np.array_equal(base.image,image)


def test_legacy_threshold_parity_and_unmeasurable_is_not_zero():
    sample=r.render_clean('CNA39','historic',seed=55)
    report=r.evaluate_quality(sample)
    gray=cv2.cvtColor(sample.image,cv2.COLOR_BGR2GRAY)
    all_ink=np.maximum.reduce(sample.masks)
    for mask,row in zip(sample.masks,report['checks']):
        core=mask>=160
        ring=(cv2.dilate((mask>=64).astype('uint8'),np.ones((5,5),np.uint8))>0)&(all_ink<32)
        contrast=float(np.median(gray[ring]))-gray[core].astype(float)
        assert row['ink_pixels']==int(core.sum()) and row['ring_pixels']==int(ring.sum())
        assert row['contrast_median']==float(np.median(contrast))
        assert row['contrasting_fraction']==float(np.mean(contrast>=12))
    import hashlib
    weak=copy.deepcopy(sample)
    mask=weak.masks[0];mask[:]=np.minimum(mask,100)
    weak.reference['glyphs'][0]['mask_sha256']=hashlib.sha256(mask.tobytes()).hexdigest()
    row=r.evaluate_quality(weak)['checks'][0]
    assert row['measurement_status']=='NOT_MEASURABLE'
    assert row['contrast_median'] is None and row['contrasting_fraction'] is None
    assert any(f['code']=='CORE_PIXELS' for f in row['failures'])


def test_structural_errors_are_never_preview_admitted():
    base=r.qualify(r.render_clean('CNA39','historic',seed=55))
    broken=copy.deepcopy(base);broken.reference['glyphs'][0]['class_id']=99
    with pytest.raises(r.SampleIntegrityError):r.inspect_quality(broken)
    assert broken.reference['quality']['status']=='integrity_error'
    assert len(broken.reference['quality']['checks'])==len(base.masks)
    broken=copy.deepcopy(base);broken.masks[0][0,0]=255
    with pytest.raises(r.SampleIntegrityError):r.inspect_quality(broken)
    assert any(f['code']=='MASK_REFERENCE_MISMATCH' for f in broken.reference['quality']['failures'])


def test_quality_thresholds_explicit_and_validated():
    base=r.render_clean('CNA39','historic',seed=55)
    policy=r.QualificationPolicy(min_median_contrast=255)
    report=r.evaluate_quality(base,policy)
    assert report['thresholds']['min_median_contrast']==255
    assert report['status']=='rejected'
    for kwargs in ({'min_core_pixels':0},{'min_contrasting_fraction':1.01},{'pixel_contrast':float('nan')}):
        with pytest.raises(ValueError):r.QualificationPolicy(**kwargs)

@pytest.mark.parametrize('kind',['cpu','gpu'])
def test_snapshot_preview_shows_actual_rejected_variant(tmp_path,monkeypatch,kind):
    backend=create_backend(kind)
    try:
        base=r.qualify(r.render_clean('CNA39','historic',seed=55,backend=backend))
        row=_write_sample(tmp_path,'preview',base)
        (tmp_path/'data.yaml').write_text('names: '+json.dumps(list(r.ALPHABET)),encoding='utf-8')
        with sample_snapshot(base,tmp_path,row) as desc:
            manifest=dict(items=[dict(row,plate_layout_gt=base.reference['plate_layout_gt'],procedural_preview=desc)])
            (tmp_path/'metadata_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            original=r.with_effects
            captured=[]
            def dark(*args,**kwargs):
                result=original(*args,**kwargs)
                result.image[:]=0;captured.append(result.image.copy());return result
            monkeypatch.setattr(r,'with_effects',dark)
            ok,msg,payload=a.preview_augmentation_image(tmp_path/row['image_path'],PROFILE,procedural_backend=backend)
            assert ok,msg
            assert payload['render_valid'] and not payload['train_qualified'] and not payload['variant_valid']
            assert payload['preview_state']=='quality_rejected'
            assert payload['procedural_quality']['status']=='rejected'
            assert len(payload['procedural_quality']['checks'])==5
            assert np.array_equal(payload['augmented_rgb'],cv2.cvtColor(captured[0],cv2.COLOR_BGR2RGB))
            assert not np.array_equal(payload['original_rgb'],payload['augmented_rgb'])
            assert 'Odrzucony do TRAIN' in msg
            assert len(payload['augmented_annotations'])==5
    finally:backend.close()
    assert not _entries
