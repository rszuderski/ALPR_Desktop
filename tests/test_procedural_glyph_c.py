"""The dimension arrow must not become a missing upper terminal of C."""
import json
from pathlib import Path
import cv2
import numpy as np
import pytest
from auto_annotation_tool.synthetic_plates import render as r
from auto_annotation_tool.synthetic_plates.grammar import ASSETS,catalog
from auto_annotation_tool.synthetic_plates.batch import _write_sample
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile


def test_c_contains_both_source_terminals_and_only_c_changed():
    old=json.loads((ASSETS/'glyphs_pl_v2.json').read_text('utf-8'))
    current=r.assets()
    assert catalog()['glyph_asset']=='glyphs_pl_v3.json'
    assert current['version']=='pl_official_digitisation_v3'
    assert all(current['glyphs'][ch]==old['glyphs'][ch] for ch in old['glyphs'] if ch!='C')
    assert current['historic_car']==old['historic_car']
    c=current['glyphs']['C'];points=np.concatenate(c['contours'])
    assert (c['ink_width_mm'],c['height_mm'],c['stroke_reference_mm'])==(47,80,9)
    # Both radial ends have the same outer reach in the official drawing.
    # The former upper end stopped at x=38.2267 instead of x=47 mm.
    assert points[points[:,1]<25,0].max()==pytest.approx(47,abs=.1)
    assert points[points[:,1]>55,0].max()==pytest.approx(47,abs=.1)


@pytest.mark.parametrize('scale',[1,2,4,8])
def test_cna39_survives_rasterization_and_its_label_contains_the_complete_c(scale,tmp_path):
    sample=r.qualify(r.render_clean('CNA39','historic',quality={'supersampling':scale}))
    mask=sample.masks[0];g=sample.reference['glyphs'][0]
    assert g['character']=='C' and g['class_id']==12
    x1,y1,x2,y2=g['bbox'];local=mask[y1:y2,x1:x2]
    upper=np.nonzero(local[:local.shape[0]//3]>127)[1]
    lower=np.nonzero(local[-local.shape[0]//3:]>127)[1]
    assert abs(int(upper.max())-int(lower.max()))<=1
    assert mask[y1:y2,x1:x2].sum()==mask.sum()
    row=_write_sample(tmp_path,'CNA39',sample)
    saved=cv2.imdecode(np.frombuffer((tmp_path/row['image_path']).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    assert np.array_equal(saved,sample.image)
    label=(tmp_path/row['label_path']).read_text('utf-8').splitlines()[0].split()
    assert int(label[0])==12
    assert np.allclose(list(map(float,label[1:])),r.yolo_box(g['bbox'],(256,64)),atol=1e-6)
    assert sample.reference['source_recipe']['glyph_version']=='pl_official_digitisation_v3'


@pytest.mark.parametrize('category,text',[('ordinary','CNA39AC'),('historic','CNA39'),('individual','C0LAS')])
def test_complete_c_uses_same_effect_and_mask_geometry_for_all_types(category,text):
    sample=r.render_clean(text,category,quality={'supersampling':4})
    profile=AugmentationProfile(task_target='char',randomness_mode='fixed',rotation_limit=2.3,perspective_horizontal=.045)
    effect=r.qualify(r.with_effects(sample,profile,19))
    assert effect.reference['glyphs'][0]['character']=='C'
    assert effect.reference['glyphs'][0]['class_id']==12
    for g,mask in zip(effect.reference['glyphs'],effect.masks):
        assert g['bbox']==r.tight_box(mask)
