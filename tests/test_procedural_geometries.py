"""P1 oracles from annex 12/13; no real corpus or model execution."""
import copy,json,random,threading
from dataclasses import asdict
from pathlib import Path
import cv2,numpy as np,pytest
from auto_annotation_tool.synthetic_plates import grammar as g
from auto_annotation_tool.synthetic_plates import render as r
from auto_annotation_tool.synthetic_plates.profiles import combinations,geometry_spec,small_assets
from auto_annotation_tool.synthetic_plates.batch import generate_batch,verify_dataset,_write_sample
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile,preview_augmentation_image
from auto_annotation_tool.character_recognition.reading_order import sort_records_reading_order
from auto_annotation_tool.rectification.plate_rectifier import PlateRectifier

@pytest.mark.parametrize('geometry,category,text',[
 ('car_double','ordinary','WI12345'),('car_double','historic','CNA39'),('car_double','individual','W0RADIO'),
 ('car_reduced','ordinary','W123'),('car_reduced','historic','C1A1'),
 ('motorcycle','ordinary','WI1234'),('motorcycle','ordinary','CNA1AC2'),
 ('moped','ordinary','CNA1AC2'),('moped','historic','CNA39'),('motorcycle','individual','W0RADIO')])
def test_official_p1_number_examples(geometry,category,text):
    n=g.validate(text,category,geometry=geometry)
    assert n.geometry==geometry and n.text==text

@pytest.mark.parametrize('geometry,category,text',[
 ('car_reduced','individual','W0LAS'),('moped','individual','W0LAS'),
 ('car_reduced','ordinary','W000'),('car_reduced','ordinary','WI123'),('car_reduced','ordinary','W1B1'),
 ('motorcycle','ordinary','WI12345'),('moped','ordinary','CNA1234'),
 ('moped','ordinary','1WI123'),('motorcycle','ordinary','WI00A0'),('moped','historic','CNA00'),
 ('motorcycle','ordinary','CNA1AB2'),('moped','ordinary','CNA1AB2')])
def test_illegal_combinations_and_position_rules(geometry,category,text):
    with pytest.raises(ValueError):g.validate(text,category,geometry=geometry)

def test_each_family_generates_valid_numbers_with_geometric_layout():
    for geometry,category in combinations():
        rng=random.Random(921)
        for f in g.families(category,geometry):
            n=g.generate_number(category,rng,geometry=geometry,family=f['id'])
            assert g.validate(n.text,category,geometry=geometry).family==f['id']
            s=r.qualify(r.render_clean(n.text,category,geometry=geometry,quality={'supersampling':2}))
            assert ''.join(x['character'] for x in s.reference['glyphs'])==n.text
            width,height=geometry_spec(geometry)['size_mm']
            for char in s.reference['glyphs']:
                # All complete raw masks stay inside the physical substrate.
                x1,y1,x2,y2=char['raw_bbox']
                assert 0<x1<x2<width*4 and 0<y1<y2<height*4

@pytest.mark.parametrize('geometry,category',combinations())
def test_common_renderer_rows_masks_and_native_real_crop_contract(geometry,category):
    n=g.generate_number(category,random.Random(27),geometry=geometry)
    sample=r.qualify(r.render_clean(n.text,category,geometry=geometry))
    ref=sample.reference;spec=geometry_spec(geometry);h,w=sample.image.shape[:2]
    assert [w,h]==[256,128 if spec['rows']==2 else 64]
    p=PlateRectifier.mz_geometry(ref['raw_quad_tl_tr_br_bl'],ref['raw_size'],layout_gt=ref['plate_layout_gt'])
    assert p['output_size']==[w,h]
    assert np.allclose(p['source_to_crop'],ref['image_preparation']['source_to_crop'])
    assert ref['physical_size_mm']==spec['size_mm']
    expected=[(i,x['character']) for i,x in enumerate(ref['glyphs'])]
    detections=[dict(bbox=x['bbox'],character=x['character'],confidence=.9) for x in ref['glyphs']]
    random.Random(5).shuffle(detections)
    # Prediction-side reconstruction gets boxes only, no row GT or known text.
    assert ''.join(x['character'] for x in sort_records_reading_order(detections))==n.text
    assert [x['index'] for x in ref['glyphs']]==list(range(len(n.text)))
    assert {x['reading_row'] for x in ref['glyphs']}==set(range(1,spec['rows']+1))
    assert ref['row_count']==spec['rows']
    assert len(sample.masks)==len(n.text)
    assert all(x['class_id']==g.ALPHABET.index(x['character']) for x in ref['glyphs'])

@pytest.mark.parametrize('geometry',['car_double','motorcycle','moped'])
@pytest.mark.parametrize('scale',[1,2,4,8])
def test_two_row_supersampling_and_complete_strokes(geometry,scale):
    s=r.qualify(r.render_clean('CNA39','historic',geometry=geometry,quality={'supersampling':scale}))
    assert s.image.shape==(128,256,3)
    assert s.reference['rasterization']['working_size']==[256*scale,128*scale]
    assert all(x['bbox']==r.tight_box(m) for x,m in zip(s.reference['glyphs'],s.masks))

def test_independent_glyph_dimensions_not_scaled_car_bitmap():
    for name,height,lw,dw,stroke in [('motorcycle',45,28,28,7),('moped',30,20,16,5)]:
        glyphs=small_assets()['glyph_sets'][name]
        assert glyphs['C']['height_mm']==height
        assert glyphs['C']['ink_width_mm']==lw and glyphs['0']['ink_width_mm']==dw
        assert glyphs['C']['stroke_reference_mm']==stroke
        assert abs(glyphs['C']['fitted_medial_stroke_mm']-stroke)<.4
        assert glyphs['3']['source_diagram'].startswith('p59_')

@pytest.mark.parametrize('geometry',['car_double','motorcycle','moped'])
def test_two_row_effects_editor_and_files_agree_without_gt_leak(tmp_path,geometry):
    sample=r.render_clean('CNA39','historic',geometry=geometry)
    row=_write_sample(tmp_path,'sample',sample)
    (tmp_path/'data.yaml').write_text('names: '+json.dumps(list(g.ALPHABET))+'\n','utf-8')
    preview=dict(text='CNA39',category='historic',seed=0,quality={'supersampling':4},geometry=geometry)
    (tmp_path/'metadata_manifest.json').write_text(json.dumps(dict(items=[dict(row,
        plate_layout_gt='two_row',procedural_preview=preview)])),'utf-8')
    profile=AugmentationProfile(task_target='char',randomness_mode='fixed',rotation_limit=2,
        perspective_horizontal=.04,plate_reflect_curve_strength=.3,dark_relief_strength=.1,
        traffic_headlight_count=2,traffic_headlight_strength=.04,traffic_headlight_2_strength=.03,detail_scale=.85)
    result=r.qualify(r.with_effects(sample,profile,19))
    ok,message,payload=preview_augmentation_image(tmp_path/row['image_path'],profile,sample_seed=19,include_contours=True)
    assert ok,message
    assert np.array_equal(payload['augmented_rgb'],cv2.cvtColor(result.image,cv2.COLOR_BGR2RGB))
    assert result.reference['text']==sample.reference['text']
    assert [(x['reading_row'],x['reading_col']) for x in result.reference['glyphs']]==[(x['reading_row'],x['reading_col']) for x in sample.reference['glyphs']]
    outside=payload['surface_coverage']<=0
    assert not payload['augmented_rgb'][outside].any()

def test_mixed_targeted_plan_and_resume(tmp_path):
    entries=[dict(geometry=geo,category=cat,count=1) for geo,cat in combinations()]
    numbers,receipt=g.plan_numbers({},29,entries=entries,mode='targeted',targets={'C':8,'Q':2})
    assert len(numbers)==13 and receipt['unreachable']=={'Q':2}
    assert {(n.geometry,n.category) for n in numbers}==set(combinations())
    cancel=threading.Event()
    cfg=dict(entries=entries,seed=29,mode='targeted',targets={'C':8,'Q':2},clean_percent=100,render_quality={'supersampling':2})
    paused=generate_batch(tmp_path,'Mixed',cfg,cancel=cancel,progress=lambda row:cancel.set())
    assert paused['state']=='paused'
    cancel.clear();done=generate_batch(tmp_path,'Mixed',cfg,cancel=cancel)
    assert done['summary']['images']==13
    assert len(done['summary']['combination_counts'])==13
    assert verify_dataset(done['path'])['train']==13
    assert generate_batch(tmp_path,'Mixed',cfg)['reused']
