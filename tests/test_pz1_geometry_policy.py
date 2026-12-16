"""Visibility is a measurement in new MZ plans. Physical masks remain authoritative."""
from dataclasses import replace
import copy
import hashlib

import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import render
from auto_annotation_tool.training.plate_scene_profile import current_scene
from auto_annotation_tool.gui.z4_effects_ui import verdict_text
from auto_annotation_tool.gui.z4_quality_measurements import measure, result


@pytest.fixture(scope="module")
def plate():
    return render.render_clean("TPI309UU","ordinary",quality={"supersampling":2})


def test_separate_record_roundtrip_and_closed_world_enforcement():
    old = render.qualification_policy_record()
    new = render.qualification_policy_record(render.GEOMETRY_POLICY)
    assert old['version']==render.QC_VERSION and old['enforcement']=='reject'
    assert new['version']==render.GEOMETRY_VERSION and new['enforcement']=='geometry'
    assert render.qualification_policy_from_record(None)==render.DEFAULT_QUALIFICATION_POLICY
    assert render.qualification_policy_from_record(new)==render.GEOMETRY_POLICY
    assert render.qualification_policy_from_record(old)==render.DEFAULT_QUALIFICATION_POLICY
    assert render.qualification_policy_sha256()!=render.qualification_policy_sha256(render.GEOMETRY_POLICY)
    for broken in (dict(new,enforcement='reject'),dict(old,enforcement='geometry'),dict(new,version='unknown')):
        with pytest.raises(ValueError):
            render.qualification_policy_from_record(broken)


def test_lost_contrast_is_measured_but_does_not_change_annotation(plate):
    sample=replace(plate,image=np.zeros_like(plate.image))
    before = copy.deepcopy(plate.reference)
    saved = render.evaluate_quality(sample)
    report,pixels=measure(sample,render.GEOMETRY_POLICY)
    assert report['status']=='qualified' and saved['status']=='rejected'
    assert not report['failures'] and {x['code'] for x in report['observations']}=={'MEDIAN_CONTRAST','CONTRAST_FRACTION'}
    assert result(report['checks'][0],render.GEOMETRY_POLICY,pixels[0],'min_median_contrast')==(0.,18.,False)
    assert verdict_text(report,True)=='Geometria poprawna'
    assert plate.reference==before
    high=replace(render.GEOMETRY_POLICY,min_width=999,min_height=999,min_core_pixels=1000000)
    assert render.evaluate_quality(plate,high)['status']=='qualified'


def test_full_cover_and_refraction_are_observations_but_falsified_visibility_is_blocked(plate):
    sample=render.with_effects(plate,current_scene(night_strength=.4),77)
    for key in ('opaque','refraction'):
        layer=sample.visibility[key]
        layer[:]=1.
        sample.reference['scene']['layers'][key]=hashlib.sha256(layer.tobytes()).hexdigest()
    report=render.inspect_quality(sample,render.GEOMETRY_POLICY)
    assert all(r['visible_pixels']==0 and r['refracted_pixels']==r['physical_pixels'] for r in report['checks'])
    assert report['status']=='qualified'
    assert {'OCCLUSION_UNVERIFIED','REFRACTION_UNVERIFIED'} <= {o['code'] for o in report['observations']}
    assert render.evaluate_quality(sample)['status']=='rejected'
    sample.visibility['opaque'][0,0]=0
    assert render.evaluate_quality(sample,render.GEOMETRY_POLICY)['status']=='integrity_error'


@pytest.mark.parametrize('damage',['plate','rim','mask','bbox','class','image','border'])
def test_clipping_and_corrupt_labels_still_block_output(plate,damage):
    sample=copy.deepcopy(plate)
    glyph=sample.reference['glyphs'][0]
    if damage=='plate':
        sample.reference['plate_quad'][0][0]=-3
    elif damage=='rim':
        sample.plate_extent=((-1.,0.),(255.,63.))
    elif damage=='mask':
        sample.masks[0][:]=0
    elif damage=='bbox':
        glyph['bbox']=[1,1,3,7]
    elif damage=='class':
        glyph['class_id']=-1
    elif damage=='image':
        sample.image=sample.image.astype('f')
    else:
        sample.masks[0][:,0]=255
        render._mask_references(sample.reference,sample.masks)
    report=render.evaluate_quality(sample,render.GEOMETRY_POLICY)
    assert report['status']!='qualified' and report['failures']
    if damage in ('plate','rim','border'):
        assert report['geometric_clipping'] and report['status']=='rejected'
    else:
        assert report['status']=='integrity_error'


def test_shutter_extent_counts_even_if_midpoint_fits(plate):
    sample=render.with_effects(plate,current_scene(motion_kmh=40.,motion_ms=1.),91,sample_variation=False)
    assert sample.reference['scene']['exposure']['delta_pixels'][0]>1.
    report=render.evaluate_quality(sample,render.GEOMETRY_POLICY)
    assert 'PLATE_CLIPPING' in {row['code'] for row in report['failures']}
