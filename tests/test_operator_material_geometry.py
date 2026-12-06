"""Scoped acceptance of the operator's crop-only geometry decision (2026-12-03)."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
import yaml
from auto_annotation_tool.training import dataset_augmentation as aug
from auto_annotation_tool.cvat_tools.source_resolver import resolve_xml_images
from auto_annotation_tool.gui.z2_preview_state import annotation_has_processing_problem
from auto_annotation_tool.data_models import ImageAnnotation,AnnotationStatus


def crop(height):
    image=np.full((height,256,3),235,np.uint8)
    objects=[]
    for row in range(height//64):
        for col in range(5):
            x=40+col*36;y=15+row*64
            cv2.rectangle(image,(x,y),(x+18,y+28),(20,20,20),-1)
            objects.append(aug.YoloObject(row*5+col,[(x+9)/256,(y+14)/height,18/256,28/height],[]))
    return image,objects


@pytest.mark.parametrize('height',[64,128])
@pytest.mark.parametrize('params',[{},dict(geometry_scale=.8),dict(geometry_scale=1.02),
    dict(geometry_translate_x=.02,geometry_translate_y=-.02),dict(rotation_limit=2),
    dict(perspective_horizontal=.03),dict(perspective_vertical=-.03),
    dict(geometry_scale=.85,rotation_limit=2,perspective_horizontal=.05),dict(detail_scale=.4)])
def test_crop_geometry_preserves_every_character_and_layout(height,params):
    image,objects=crop(height);before=image.copy()
    p=aug.AugmentationProfile(task_target='char',randomness_mode='fixed',**params)
    out=aug._apply_annotated_geometry(image,objects,p,91,source_item={'layout':{'plate_layout_gt':'two_row' if height==128 else 'single_row'}})
    assert out['image'].shape==image.shape and np.array_equal(image,before)
    assert out['class_labels']==list(range(len(objects))) and len(out['bboxes'])==len(objects)
    assert out['geometry']['plate_layout']==('two_row' if height==128 else 'single_row')
    assert out['geometry']['border_fill']=='constant_black'
    matrix=np.asarray(out['geometry']['matrix'])
    for obj,box in zip(objects,out['bboxes']):
        x,y,w,h=np.asarray(obj.bbox)*[256,height,256,height]
        q=np.array([[x-w/2,y-h/2],[x+w/2,y-h/2],[x+w/2,y+h/2],[x-w/2,y+h/2]],np.float64)
        q=cv2.perspectiveTransform(q[None],matrix)[0];lo,hi=q.min(0),q.max(0)
        assert np.allclose(np.array(box)*[256,height,256,height],[*((lo+hi)/2),*(hi-lo)])


def test_old_mt_preset_cannot_change_full_scene():
    image,objects=crop(64)
    p=aug.AugmentationProfile(task_target='plate',geometry_scale=.5,rotation_limit=10,
        perspective_horizontal=.2,perspective_vertical=.2,geometry_translate_x=.2,translate_limit=.03,scale_limit=.08,detail_scale=.3)
    out=aug._apply_annotated_geometry(image,objects,p,17)
    assert np.array_equal(image,out['image']) and out['bboxes']==[o.bbox for o in objects]
    assert out['geometry']['stage']=='unchanged_mt_scene'


@pytest.mark.parametrize('height',[64,128])
def test_invalid_crop_is_rejected_without_output(height):
    image,objects=crop(height)
    with pytest.raises(ValueError,match='poza obraz'):
        aug._apply_annotated_geometry(image,objects,aug.AugmentationProfile(task_target='char',geometry_scale=2,geometry_translate_x=.3),1)
    for matrix in (np.zeros((3,3)),np.diag([-1.,1.,1.])):
        with pytest.raises(ValueError):aug._project_geometry_points([[0,0],[1,0],[1,1],[0,1]],matrix)


@pytest.mark.parametrize('height',[64,128])
def test_native_preview_equals_saved_train_image_and_labels(tmp_path,monkeypatch,height):
    monkeypatch.setattr(aug,'is_cuda_available',lambda:False)
    root=tmp_path/'data';root.mkdir();image,objects=crop(height)
    (root/'data.yaml').write_text(yaml.safe_dump(dict(path=str(root),train='images/train',val='images/val',test='images/test',nc=36,names=list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'))),'utf-8')
    for split in ('train','val','test'):
        (root/'images'/split).mkdir(parents=True);(root/'labels'/split).mkdir(parents=True)
        cv2.imwrite(str(root/'images'/split/'fixture.png'),image)
        (root/'labels'/split/'fixture.txt').write_text('\n'.join(str(o.class_id)+' '+' '.join(map(str,o.bbox)) for o in objects)+'\n')
    hashes={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    profile=aug.AugmentationProfile(enabled=True,extra_count=1,sample_size=1,task_target='char',geometry_scale=.85,
        perspective_horizontal=.03,geometry_translate_x=.02,rotation_limit=2,randomness_mode='fixed')
    ok,message,stats=aug.augment_yolo_dataset_train_split(root,profile);assert ok,message
    manifest=json.loads((root/'augmentation_manifest.json').read_bytes());row=manifest['generated_files'][0]
    ok,message,preview=aug.preview_augmentation_image(root/'images/train/fixture.png',profile,sample_seed=row['augmentation_seed'])
    assert ok,message
    assert np.array_equal(cv2.cvtColor(cv2.imread(str(root/row['image'])),cv2.COLOR_BGR2RGB),preview['augmented_rgb'])
    labels=aug._parse_yolo_label(root/row['label'],kpt_count=0,kpt_dim=0)
    assert np.allclose([o.bbox for o in labels],[o['bbox'] for o in preview['augmented_annotations']],atol=1e-6)
    assert row['geometry']==preview['geometry']
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==s for p,s in hashes.items())
    assert len(list((root/'images/val').iterdir()))==len(list((root/'images/test').iterdir()))==1
    assert row['introduced_properties']['scope']=='augmentation_only_not_source_scene_tags'


def test_package_relative_images_sha_and_incomplete(tmp_path):
    images=tmp_path/'images/sub';images.mkdir(parents=True);photo=images/'test.png'
    cv2.imwrite(str(photo),crop(64)[0]);sha=hashlib.sha256(photo.read_bytes()).hexdigest()
    xml=tmp_path/'annotations.xml'
    xml.write_text(f'<annotations><image name="sub/test.png" width="256" height="64"><attribute name="source_file_sha256">{sha}</attribute></image></annotations>')
    result=resolve_xml_images(xml);assert result['images_dir']==images.parent and result['matched']==1
    photo.write_bytes(b'changed')
    with pytest.raises(ValueError,match='SHA'):resolve_xml_images(xml)
    xml.write_text('<annotations><image name="../escape.png" /></annotations>')
    with pytest.raises(ValueError,match='ścieżka'):resolve_xml_images(xml)


def test_unprocessed_input_is_not_processing_failure():
    assert not annotation_has_processing_problem(ImageAnnotation('pending.png',10,10))
    assert annotation_has_processing_problem(ImageAnnotation('failed.png',10,10,status=AnnotationStatus.ERROR))


def test_sorter_handoff_checks_current_selection_and_copy_sha(tmp_path):
    from auto_annotation_tool.ranking.sorter_bridge import training_material_for_z2
    images=tmp_path/'fotografie';images.mkdir();photo=images/'example.png';cv2.imwrite(str(photo),crop(64)[0])
    sha=hashlib.sha256(photo.read_bytes()).hexdigest()
    state={'session_id':'fixture','records':[{'candidate_sha256':sha}]}
    raw=json.dumps(state).encode();(tmp_path/'sorting_session.json').write_bytes(raw)
    draft={'session_id':'fixture','session_sha256':hashlib.sha256(raw).hexdigest(),'copy_status':'completed',
        'labels':{'0':'fotografie'},'exports':{'0':{'bucket':'fotografie','relative':'fotografie/example.png'}},'tags':{'0':['scena nocna']}}
    (tmp_path/'sorting_draft.json').write_text(json.dumps(draft),'utf-8')
    data=dict(schema='alpr.eval_sorting_manifest.v2',session_id='fixture',material_purpose='training',copy_status='completed',
        selected_image_sha256=[sha],tag_scope='photograph',tag_catalog=['scena nocna'],tags_by_sha256={sha:['scena nocna']},
        classification_by_sha256={sha:'REVIEWED'},records=[{'candidate_sha256':sha,'output_path':str(photo)}])
    path=tmp_path/'sorting_manifest.json';path.write_text(json.dumps(data),'utf-8')
    assert training_material_for_z2(path)['classification']['tags_by_sha256'][sha]==['scena nocna']
    draft['tags']['0']=[];(tmp_path/'sorting_draft.json').write_text(json.dumps(draft),'utf-8')
    with pytest.raises(ValueError,match='zmieniły'):training_material_for_z2(path)
    draft['tags']['0']=['scena nocna'];(tmp_path/'sorting_draft.json').write_text(json.dumps(draft),'utf-8')
    photo.write_bytes(b'changed')
    with pytest.raises(ValueError,match='zmieniła'):training_material_for_z2(path)
