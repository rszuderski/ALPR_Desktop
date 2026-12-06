import copy
import json

import cv2
import numpy as np
import pytest

from auto_annotation_tool.character_recognition.plate_generator import PlateGenerator
from auto_annotation_tool.data_models import Detection, ImageAnnotation
from auto_annotation_tool.rectification.plate_rectifier import PlateRectifier


def technical_source(tmp_path):
    image = np.full((300, 600, 3), 180, np.uint8)
    image[:, ::11] = (20, 100, 230)
    path = tmp_path / 'technical.png'
    assert cv2.imwrite(str(path), image)
    return path


def detection(layout, compact=False):
    quad = [(200., 70.), (390., 76.), (380., 240.), (210., 230.)] if compact else [
        (60., 80.), (520., 60.), (530., 150.), (55., 170.)]
    return Detection('plate', 1., (min(p[0] for p in quad), min(p[1] for p in quad),
        max(p[0] for p in quad), max(p[1] for p in quad)), polygon=quad,
        attributes={'plate_layout_gt':layout, 'plate_annotation_id':'technical-fixture'})


@pytest.mark.parametrize('layout,height', [('single_row',64), ('two_row',128)])
@pytest.mark.parametrize('compact', [False, True])
def test_explicit_gt_controls_both_layouts_even_when_aspect_disagrees(tmp_path, layout, height, compact):
    source = technical_source(tmp_path); original = source.read_bytes()
    plate = detection(layout, compact); before = copy.deepcopy(plate)
    generator = PlateGenerator(tmp_path/'result')
    result = generator.generate_from_annotations(source,ImageAnnotation(source.name,600,300,[plate]))
    assert len(result)==1 and not generator.failures
    assert cv2.imread(str(result[0][0])).shape==(height,256,3)
    data=next(iter(generator.metadata.values()));prep=data['image_preparation']
    assert prep['profile']=='mz_rectified_v2' and prep['model_input_size'] is None
    assert prep['plate_layout_gt']==data['plate_layout_gt']==layout
    assert prep['layout_source']=='z2_ground_truth' and not prep['bbox_fallback']
    assert prep['final_resize_from'] is None
    assert plate==before and source.read_bytes()==original


@pytest.mark.parametrize('width,height',[(249,128),(250,64),(251,64)])
def test_unknown_layout_uses_existing_android_threshold(width,height):
    plan=PlateRectifier.mz_geometry([(0,0),(width,0),(width,100),(0,100)],(300,200))
    assert plan['output_size']==[256,height]
    assert plan['layout_source']=='plate_aspect' and plan['plate_layout_gt'] is None


def test_invalid_geometry_is_recorded_without_hiding_other_plates(tmp_path):
    source=technical_source(tmp_path);bad=detection('single_row');good=detection('two_row',True)
    bad.polygon=[(50,50),(140,140),(140,50),(50,140)]
    generator=PlateGenerator(tmp_path/'result')
    assert len(generator.generate_from_annotations(source,ImageAnnotation(source.name,600,300,[bad,good])))==1
    assert generator.failures[0]['plate_index']==0 and generator.failures[0]['rectification_status']=='REJECTED'
    generator.save_metadata()
    assert json.loads((generator.output_dir/'generation_failures.json').read_text('utf-8'))[0]['source_quad']==[list(p) for p in bad.polygon]


def test_tensor_size_comes_only_from_explicit_model_contract(tmp_path):
    source=technical_source(tmp_path); hashes=[]
    for size in (None,320,640):
        generator=PlateGenerator(tmp_path/str(size));plate=detection('two_row',True)
        contract=None if size is None else dict(input_size=[size,size],source='technical-model-manifest')
        result=generator.generate_from_annotations(source,ImageAnnotation(source.name,600,300,[plate]),model_input_contract=contract)
        hashes.append(result[0][0].read_bytes());prep=next(iter(generator.metadata.values()))['image_preparation']
        assert prep['model_input_size']==size
        if size:assert prep['model_letterbox_expected']['padding_xy']==[0,size/4]
    assert hashes[0]==hashes[1]==hashes[2]


@pytest.mark.parametrize('layout,height',[('single_row',64),('two_row',128)])
def test_source_first_augmentation_preserves_both_layouts(tmp_path,layout,height):
    from auto_annotation_tool.training import dataset_augmentation as aug
    source=technical_source(tmp_path);generator=PlateGenerator(tmp_path/'crops')
    output=generator.generate_from_annotations(source,ImageAnnotation(source.name,600,300,[detection(layout,True)]))
    image=cv2.imread(str(output[0][0]));prep=next(iter(generator.metadata.values()))['image_preparation']
    objects=[aug.YoloObject(0,[.3,.3,.1,.2],[]),aug.YoloObject(1,[.65,.7,.1,.2],[])]
    profile=aug.AugmentationProfile(enabled=True,task_target='char',geometry_scale=.9,perspective_horizontal=.04).normalized()
    result=aug._apply_annotated_geometry(image,objects,profile,3,source_item={'image_preparation':prep})
    assert result['image'].shape==(height,256,3) and len(result['objects'])==2
    assert result['geometry']['output_size']==[256,height]


@pytest.mark.parametrize('history',['same_geometry','unknown_geometry','changed_geometry'])
def test_reextraction_does_not_inherit_spatial_gt_without_geometry_proof(tmp_path,history):
    from types import SimpleNamespace
    from auto_annotation_tool.gui import z3_preview_records as records
    source=technical_source(tmp_path);generator=PlateGenerator(tmp_path/'crops')
    generator.generate_from_annotations(source,ImageAnnotation(source.name,600,300,[detection('single_row')]))
    generator.save_metadata();pid,current=next(iter(generator.metadata.items()))
    old=copy.deepcopy(current);old['characters']=[{'char':'A','bbox':[10,10,20,40]}]
    old['status']='perfect';old['gold_state']={'approved':True}
    if history=='unknown_geometry':old.pop('image_preparation')
    if history=='changed_geometry':old['image_preparation']['source_to_crop'][0][2]+=5
    before=copy.deepcopy(old)
    owner=SimpleNamespace(_load_json_file_safely=lambda p:json.loads(p.read_text('utf-8')),
        _atomic_write_json=lambda p,v:p.write_text(json.dumps(v),encoding='utf-8'),
        _recalculate_preview_statuses_in_metadata=lambda d:d,
        _ensure_plate_source_metadata=lambda *a,**k:None,
        _get_preview_plate_image_size=lambda *a:(256,64))
    summary=records.merge_reextract_seed_metadata_into_preview(owner,generator.output_dir,
        {key:old for key in records.build_preview_plate_reextract_match_keys(current)})
    new=json.loads(generator.metadata_file.read_text('utf-8'))[pid]
    if history=='same_geometry':
        assert summary['matched']==1 and new['characters']==old['characters']
    else:
        assert summary['pending_geometry_review']==1 and not new.get('characters')
        assert new['reextract_prior_annotations']['previous']['characters']==old['characters']
        assert not new.get('gold_state',{}).get('approved')
    assert old==before
