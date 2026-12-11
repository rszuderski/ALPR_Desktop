"""External-reference adapters and publication boundaries, without training."""
import json,hashlib
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from auto_annotation_tool.training.external_annotations import (
    ALPHABET,ReferenceError,wasilewski_class,parse_wasilewski,parse_uc3m,prepare_mz,
    precise_detect_label,pose_labels,render_mz,qualify_records,import_records)


@pytest.mark.parametrize('source',range(38))
def test_all_38_supplier_classes(source):
    role,target=wasilewski_class(source)
    if source<2:assert target is None and role in ('vehicle','plate')
    else:
        expected=chr(ord('A')+source-2) if source<=27 else str(source-27) if source<=36 else '0'
        assert role=='character' and ALPHABET[target]==expected


def test_synthetic_supplier_unsorted_rows():
    # Artificial coordinates/text, no supplier GT is distributed.
    text='''0 .5 .5 .9 .8
28 .5 .6 .03 .08
1 .5 .6 .7 .12
4 .4 .6 .03 .08
0 .1 .1 .1 .1
35 .6 .6 .03 .08
2 .2 .6 .03 .08
34 .7 .6 .03 .08
3 .3 .6 .03 .08
36 .8 .6 .03 .08'''
    result=parse_wasilewski(text,(1920,1080))
    assert len(result['vehicles'])==2 and len(result['plates'])==1
    plate=result['plates'][0];assert plate['x_ordered_labels']=='ABC1879' and len(plate['characters'])==7
    assert not result['issues'] and plate['quad'] is None
    geometry,characters=prepare_mz(plate,(1920,1080))
    assert geometry['profile']=='bbox_crop' and geometry['scale']==[1,1]
    assert len(characters)==7
    with pytest.raises(ReferenceError,match='SCENE_POSE_INCOMPLETE'):pose_labels(result,(1920,1080))


def test_parent_assignment_is_unique_not_nearest_center():
    text='1 .25 .5 .4 .8\n1 .75 .5 .4 .8\n2 .2 .5 .05 .2\n3 .8 .5 .05 .2'
    result=parse_wasilewski(text,(100,100));assert [len(p['characters']) for p in result['plates']]==[1,1]
    result=parse_wasilewski(text+'\n1 .5 .5 .9 .9',(100,100))
    assert len(result['issues'])==2 and all(r['code']=='CHARACTER_PARENT_AMBIGUOUS' for r in result['issues'])


@pytest.mark.parametrize('text',['38 .5 .5 .1 .1','-1 .5 .5 .1 .1','1 .5 .5 -1 1','1 nan .5 .1 .1',''])
def test_malformed_reference_fails(text):
    with pytest.raises((ReferenceError,ValueError)):parse_wasilewski(text,(100,100))


def test_quantization_is_bounded_and_raw_retained():
    result=parse_wasilewski('1 0.999999 0.5 0.000003 0.1',(1000,1000))
    change=result['adjustments'][0];assert change['reason']=='source_decimal_quantization'
    assert change['tolerance']==pytest.approx(.75e-6)
    with pytest.raises(ReferenceError):parse_wasilewski('1 0.9999 0.5 0.001 0.1',(1000,1000))


def uc(quad=None,code='AD-1*'):
    return dict(imagePath='wrong.jpg',imageWidth=300,imageHeight=150,lps=[dict(lp_id=code,
        poly_coord=quad or [[20,20],[280,20],[280,130],[20,130]],
        characters=[dict(char_id='1',bbox_coord=[[80,40],[100,100]])])])


@pytest.mark.parametrize('shift',range(4))
@pytest.mark.parametrize('reverse',[False,True])
def test_uc3m_cyclic_order_raw_reference_and_native_pose(shift,reverse):
    points=uc()['lps'][0]['poly_coord'];points=points[shift:]+points[:shift]
    if reverse:points=points[::-1]
    data=uc(points);scene=parse_uc3m(data,(300,150),image_name='actual.jpg')
    assert scene['image_path_mismatch'] and not scene['mt_issues']
    line=pose_labels(scene,(300,150))[0];assert len(line.split())==13
    assert scene['plates'][0]['masked_positions']==[1]
    assert scene['plates'][0]['raw_quad']==points


@pytest.mark.parametrize('code,shape',[('AD-1*',(64,256)),('BD-1*',(128,256))])
def test_mz_native_projection_independent_from_raster(code,shape):
    scene=parse_uc3m(uc(code=code),(300,150),image_name='actual.jpg')
    trace,boxes=prepare_mz(scene['plates'][0],(300,150))
    assert trace['profile']=='mz_rectified_v2' and trace['layout_source']=='UC3M_plate_type'
    image=np.zeros((150,300,3),np.uint8);image[40:100,80:100]=255
    raster=render_mz(image,trace);assert raster.shape[:2]==shape
    # Independent planar-rectangle calculation, not reuse of the recorded H.
    expected=[(80-20)*255/260,(40-20)*(shape[0]-1)/110,(100-20)*255/260,(100-20)*(shape[0]-1)/110]
    assert boxes[0]['bbox']==pytest.approx(expected)
    ys,xs=np.where(raster[:,:,0]>200)
    assert abs(xs.min()-expected[0])<2 and abs(ys.min()-expected[1])<2


def test_uc3m_bad_plate_defers_whole_pose_scene_but_valid_crop_survives():
    data=uc();data['lps'].append(dict(lp_id='AD-12',poly_coord=[[0,0],[10,10]],characters=[]))
    scene=parse_uc3m(data,(300,150),image_name='x.jpg')
    with pytest.raises(ReferenceError):pose_labels(scene,(300,150))
    assert prepare_mz(scene['plates'][0],(300,150))[1]


def test_bbox_outside_crop_is_not_silently_clipped():
    data=uc();data['lps'][0]['characters'][0]['bbox_coord']=[[10,40],[80,100]]
    scene=parse_uc3m(data,(300,150),image_name='x.jpg')
    trace,boxes=prepare_mz(scene['plates'][0],(300,150))
    assert trace['profile']=='bbox_crop'
    assert trace['fallback_reason']=='rectified_character_envelope_outside_crop'
    assert boxes[0]['source_bbox']==[10,40,80,100]


@pytest.mark.parametrize('box',[[0,0,100,100],[99.99,99.99,100,100],[0,20,1e-7,25]])
def test_new_labels_remain_valid_after_serialization(box):
    from auto_annotation_tool.training.dataset_augmentation import YoloObject,_transform_annotation_objects
    line=precise_detect_label(35,box,(100,100));values=list(map(float,line.split()[1:]))
    _transform_annotation_objects([YoloObject(35,values,[])],np.eye(3),width=100,height=100)
    with pytest.raises(ReferenceError):precise_detect_label(1,[-.01,0,100,100],(100,100))


def test_subprecision_glyph_is_deferred_without_relaxing_native_validator():
    with pytest.raises(ReferenceError,match='BELOW_NATIVE_GEOMETRY_PRECISION'):
        precise_detect_label(35,[99.999999,99.999999,100,100],(100,100))


def source_fixture(tmp_path):
    records=[]
    for index in range(8):
        image=tmp_path/f'{index}.png';label=image.with_suffix('.json')
        Image.new('RGB',(300,150),(30+index,50,80)).save(image)
        data=uc();data['imagePath']=image.name;label.write_text(json.dumps(data),'utf-8')
        records.append(dict(provider='uc3m',id=str(index),image=str(image),label=str(label),
            image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),label_sha256=hashlib.sha256(label.read_bytes()).hexdigest(),
            image_mtime_ns=image.stat().st_mtime_ns,label_mtime_ns=label.stat().st_mtime_ns,image_bytes=image.stat().st_size,
            annotation=data,size=[300,150],exif_orientation=1,source_split='test' if index>=6 else 'train'))
    return records


def test_frozen_official_split_alias_exclusion_and_publication_repeat(tmp_path):
    records=source_fixture(tmp_path);indexes={'protected_alias':[records[0]['image_sha256']]}
    qualified,rejected,_=qualify_records(records,indexes)
    assert any(r['reason']=='PROTECTED_SOURCE_GROUP' for r in rejected)
    assert all(r['split']=='test' for r in qualified if r['source_split']=='test')
    out=tmp_path/'new_products';first=import_records(records,out,indexes)
    assert first['status']=='complete' and len(first['datasets'])==2
    from auto_annotation_tool.training.model_provenance import build_dataset_training_provenance
    for product in first['datasets']:
        summary=build_dataset_training_provenance(product['path'],target=product['target'])
        assert summary['source_objects']==product['objects']
        assert summary['source_external_reference']['human_verified'] is False
    second=import_records(records,out,indexes);assert second['reused_existing']
    assert second['outputs']==first['outputs']
    Path(records[2]['label']).write_text('{}','utf-8')
    with pytest.raises(ReferenceError,match='SOURCE_CHANGED'):import_records(records,out,indexes)
    assert json.loads((out/'import_receipt.json').read_text('utf-8'))['status']=='complete'


def test_path_entry_keeps_typing_and_paste_out_of_committed_state():
    import tkinter as tk
    from tkinter import ttk
    from auto_annotation_tool.gui.path_entry import bind_path_entry
    root=tk.Tk();root.withdraw();committed=tk.StringVar(root,value='old');calls=[]
    committed.trace_add('write',lambda *_:calls.append(committed.get()))
    entry=bind_path_entry(ttk.Entry(root),committed)
    try:
        entry._path_draft.set('D:/folder/data.yaml');assert not calls
        entry._path_commit();assert calls==['D:/folder/data.yaml']
        entry._path_commit();assert len(calls)==1
        committed.set('chosen_by_browser');assert entry._path_draft.get()=='chosen_by_browser'
        assert [entry._path_menu.entrycget(i,'label') for i in range(4)]==['Wytnij','Kopiuj','Wklej','Zaznacz wszystko']
    finally:root.destroy()


def test_native_splitter_preserves_prepared_bases(tmp_path):
    import yaml
    from auto_annotation_tool.training.dataset_splitter import DatasetSplitter
    source=tmp_path/'prepared'
    for split in ('train','val','test'):
        (source/'images'/split).mkdir(parents=True);(source/'labels'/split).mkdir(parents=True)
        Image.new('RGB',(32,32)).save(source/'images'/split/'image.png')
        (source/'labels'/split/'image.txt').write_text('0 .5 .5 .2 .2','utf-8')
    (source/'data.yaml').write_text(yaml.safe_dump(dict(train='images/train',val='images/val',test='images/test',names=['plate'])),'utf-8')
    ok,message,_=DatasetSplitter().split_dataset(source,tmp_path/'should_not_exist',dict(train=.8,val=.1,test=.1))
    assert not ok and 'zapisany podział' in message and not (tmp_path/'should_not_exist').exists()


def test_native_mt_resolver_keeps_selected_synthetic_variant_with_missing_parent(tmp_path):
    import tkinter as tk,yaml
    from types import SimpleNamespace
    from auto_annotation_tool.gui.z4_dataset_builder import _resolve_ready_plate_dataset_source
    source=tmp_path/'already_augmented';source.mkdir()
    (source/'data.yaml').write_text(yaml.safe_dump(dict(kpt_shape=[4,2],names=['plate'])),'utf-8')
    (source/'augmentation_manifest.json').write_text(json.dumps(dict(generated_files=[{'image':'images/train/synthetic.png'}])),'utf-8')
    root=tk.Tk();root.withdraw()
    try:
        host=SimpleNamespace(creator_ready_dataset_var=tk.StringVar(root,value=str(source/'data.yaml')),
            _get_dataset_split_image_counts=lambda _:dict(train=113,val=2,test=2,total=117))
        result=_resolve_ready_plate_dataset_source(host)
        assert result['ok'] and result['dataset_path']==source and result['counts']['train']==113
    finally:root.destroy()


def test_new_source_scan_is_directly_available_without_inventory(tmp_path):
    from auto_annotation_tool.training.external_annotations import source_pairs,scan_source_records
    images=tmp_path/'Wasilewski/prawdziwe/images';labels=images.parent/'labels'
    images.mkdir(parents=True);labels.mkdir()
    Image.new('RGB',(64,32),(60,90,120)).save(images/'one.png')
    (labels/'one.txt').write_text('1 .5 .5 .8 .8\n2 .5 .5 .1 .2','utf-8')
    assert len(source_pairs(tmp_path))==1
    records=scan_source_records(tmp_path)
    assert len(records)==1 and records[0]['size']==[64,32] and records[0]['annotation_text'].startswith('1 ')
    assert len(records[0]['thumbnail'])==1024 and 'error' not in records[0]


def test_import_resource_failures_never_publish_yaml(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace
    from auto_annotation_tool.training import resource_monitor
    records=source_fixture(tmp_path)
    actual_usage=shutil.disk_usage
    monkeypatch.setattr(shutil,'disk_usage',lambda _:SimpleNamespace(free=1))
    disk=tmp_path/'disk_blocked'
    with pytest.raises(ReferenceError,match='INSUFFICIENT_DISK_SPACE'):import_records(records,disk,{})
    assert not list(disk.rglob('data.yaml')) and not (disk/'.import.lock').exists()
    monkeypatch.setattr(shutil,'disk_usage',actual_usage)
    monkeypatch.setattr(resource_monitor,'sample_system_memory',lambda:dict(ram_available_mib=0))
    memory=tmp_path/'memory_blocked'
    with pytest.raises(ReferenceError,match='INSUFFICIENT_MEMORY'):import_records(records,memory,{})
    assert not list(memory.rglob('data.yaml')) and not (memory/'.import.lock').exists()
    assert json.loads((memory/'import_receipt.json').read_text('utf-8'))['status']=='incomplete'


def test_native_pz2_composition_distinguishes_external_base_from_derived_variant(tmp_path):
    from types import SimpleNamespace
    from auto_annotation_tool.gui.z4_training_metrics import dataset_composition_summary
    root=tmp_path/'external';root.mkdir();host=SimpleNamespace()
    (root/'metadata_manifest.json').write_text(json.dumps(dict(augmentation_mode='source_only',generated_images=0,
        external_reference=dict(annotation_acceptance='accepted_external_reference',counts_by_split={'train':17}))), 'utf-8')
    assert '17 obrazów train, bez syntetyków' in dataset_composition_summary(host,root)
    (root/'augmentation_manifest.json').write_text(json.dumps(dict(stats=dict(train_before=17,generated=3))),'utf-8')
    assert 'oryginały 17, syntetyki 3' in dataset_composition_summary(host,root)


@pytest.mark.parametrize('target',['plate','char'])
def test_native_builder_refuses_new_augmentation_of_derivatives_with_known_or_missing_parent(tmp_path,target):
    from types import SimpleNamespace
    from auto_annotation_tool.gui.z4_dataset_builder import _create_step4_augmented_dataset_variant
    from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile
    source=tmp_path/'source';source.mkdir();(source/'data.yaml').write_text('names: [plate]','utf-8')
    image=source/'original.png';Image.new('RGB',(32,32),(30,70,100)).save(image)
    label=source/'original.txt';label.write_text('0 .5 .5 .4 .4','utf-8')
    variant=tmp_path/'derived';variant.mkdir()
    (variant/'augmentation_manifest.json').write_text(json.dumps(dict(generated_files=[dict(image='synthetic.png',
        source_image=str(image),source_image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
        source_label=str(label),source_label_sha256=hashlib.sha256(label.read_bytes()).hexdigest())])),'utf-8')
    scope=variant/'augmentation_scope.json';scope.write_text(json.dumps(dict(source_dataset_dir=str(source))),'utf-8')
    args=dict(source_dataset_path=variant,target=target,profile=AugmentationProfile(enabled=True,extra_count=1,task_target=target),progress_var_name='',status_attr_name='')
    result=_create_step4_augmented_dataset_variant(SimpleNamespace(),**args)
    assert not result['ok'] and str(source) in result['message']
    scope.write_text(json.dumps(dict(source_dataset_dir=str(tmp_path/'missing'))),'utf-8')
    result=_create_step4_augmented_dataset_variant(SimpleNamespace(),**args)
    assert not result['ok'] and 'niedostępne' in result['message']
    assert sorted(p.name for p in variant.iterdir())==['augmentation_manifest.json','augmentation_scope.json']
