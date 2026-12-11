"""Scoped geometry acceptance on authored fixtures, never historical GT."""
import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from auto_annotation_tool.training import dataset_augmentation as aug
from auto_annotation_tool.training.augmentation_ranges import RangeDraft, SPEC_BY_KEY


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scene():
    image=np.zeros((400,600,3),np.uint8)
    yy,xx=np.indices(image.shape[:2]);image[:,:,0]=(xx//5+yy//9)%180+30
    quads=[[(210,170),(270,170),(270,195),(210,195)],[(330,210),(390,210),(390,235),(330,235)]]
    objects=[]
    for i,q in enumerate(quads):
        x1,y1=q[0];x2,y2=q[2]
        cv2.rectangle(image,(x1,y1),(x2,y2),(210,240,255),-1)
        cv2.putText(image,'A1' if i==0 else 'B2',(x1+8,y1+19),cv2.FONT_HERSHEY_SIMPLEX,.45,(10,10,10),1)
        objects.append(aug.YoloObject(i,[(x1+x2)/1200,(y1+y2)/800,(x2-x1)/600,(y2-y1)/400],[(x/600,y/400,2.) for x,y in q]))
    return image,objects


def make_dataset(path,*,pose=True,image=None,objects=None):
    if image is None:image,objects=scene()
    if not pose:
        objects=[aug.YoloObject(obj.class_id,list(obj.bbox),[]) for obj in objects]
    path.mkdir(parents=True,exist_ok=True)
    cfg={'path':str(path),'train':'images/train','val':'images/val','test':'images/test','nc':36,
         'names':list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ')}
    if pose:cfg['kpt_shape']=[4,3]
    (path/'data.yaml').write_text(yaml.safe_dump(cfg),'utf-8')
    h,w=image.shape[:2]
    boxes,classes,points,visibility=aug._objects_to_albumentations_payload(objects,width=w,height=h)
    labels=aug._format_augmented_labels(bboxes=boxes,class_labels=classes,keypoints=points,visibility_groups=visibility,
        width=w,height=h,kpt_count=4 if pose else 0,kpt_dim=3 if pose else 0)
    for split in ('train','val','test'):
        (path/'images'/split).mkdir(parents=True);(path/'labels'/split).mkdir(parents=True)
        cv2.imwrite(str(path/'images'/split/'fixture.png'),image)
        (path/'labels'/split/'fixture.txt').write_text('\n'.join(labels)+'\n','utf-8')
    return path/'images/train/fixture.png'


@pytest.fixture(autouse=True)
def cpu_backend(monkeypatch):
    monkeypatch.setattr(aug,'is_cuda_available',lambda:False)


@pytest.mark.parametrize('scale,px,py',[(1,0,0),(.35,0,0),(1.8,0,0),(1,.3,0),(1,0,-.25),(.6,.3,-.25)])
def test_one_matrix_preserves_two_pose_objects_and_raster(scale,px,py):
    image,objects=scene()
    profile=aug.AugmentationProfile(task_target='plate',geometry_scale=scale,perspective_horizontal=px,perspective_vertical=py,randomness_mode='fixed').normalized()
    result=aug._apply_annotated_geometry(image,objects,profile,19,has_keypoints=True)
    assert result['class_labels']==[0,1] and len(result['keypoints'])==8
    matrix=np.asarray(result['geometry']['matrix'])
    source=np.array([[x*600,y*400] for obj in objects for x,y,_ in obj.keypoints],np.float64)
    expected=cv2.perspectiveTransform(source.reshape(1,-1,2),matrix)[0]
    assert np.allclose(result['keypoints'],expected)
    for i in range(2):
        quad=expected[i*4:(i+1)*4];lo,hi=quad.min(0),quad.max(0)
        box=np.asarray(result['bboxes'][i])*[600,400,600,400]
        assert np.allclose(box,[*(lo+hi)/2,*(hi-lo)])
        # A source point inside the bright plate lands on the actual warped
        # raster, not on independently transformed annotations.
        interior=source[i*4]+[4,4]
        x,y=np.rint(cv2.perspectiveTransform(interior.reshape(1,1,2),matrix)[0,0]).astype(int)
        assert result['image'][y,x].mean()>150
    if (scale,px,py)==(1,0,0):assert np.array_equal(image,result['image'])
    assert not result['geometry']['validation']['clipped']


def test_all_character_boxes_and_detail_loss_are_separate():
    image=np.tile(((np.arange(256)%2)*255).astype('uint8'),(64,1))
    image=np.repeat(image[:,:,None],3,axis=2)
    objects=[aug.YoloObject(i,[.2+i*.085,.5,.05,.35],[]) for i in range(7)]
    profile=aug.AugmentationProfile(task_target='char',geometry_scale=.7,perspective_horizontal=.2,perspective_vertical=-.15,mz_geometry_on_crop=True).normalized()
    result=aug._apply_annotated_geometry(image,objects,profile,3)
    assert result['class_labels']==list(range(7))
    for i,row in enumerate(result['geometry']['objects']):
        assert row['source_object_index']==i
        assert len(row['transformed_corners_px'])==4
    detail=aug._apply_annotated_geometry(image,objects,aug.AugmentationProfile(task_target='char',detail_scale=.25).normalized(),3)
    assert np.allclose(detail['bboxes'],[o.bbox for o in objects])
    assert detail['geometry']['raster_detail']['intermediate_size']==[64,16]
    assert detail['image'].std()<image.std()*.1


@pytest.mark.parametrize('bad',[np.diag([-1.,1.,1.]),np.zeros((3,3)),np.array([[1,0,0],[0,1,0],[1,0,-5.]])])
def test_reflection_singularity_and_horizon_are_rejected(bad):
    with pytest.raises(ValueError):aug._project_geometry_points([[0,0],[10,0],[10,10],[0,10]],bad)


def test_clipping_and_invalid_source_are_rejected_without_coordinate_repair(tmp_path):
    image,objects=scene();objects[0].keypoints[0]=(-.02,.1,2.)
    with pytest.raises(ValueError,match='poza obraz'):
        aug._transform_annotation_objects(objects,np.eye(3),width=600,height=400)
    path=tmp_path/'invalid.txt';path.write_text('0 1.2 .5 .3 .2\n','utf-8')
    parsed=aug._parse_yolo_label(path,kpt_count=0,kpt_dim=0)
    assert parsed[0].bbox[0]==1.2
    with pytest.raises(ValueError):aug._apply_annotated_geometry(image,parsed,aug.AugmentationProfile(),1)
    with pytest.raises(ValueError):aug.AugmentationProfile(geometry_scale=-1).normalized()
    with pytest.raises(ValueError):aug.AugmentationProfile(perspective_horizontal=float('nan')).normalized()
    # One invalid row must never silently disappear while remaining rows export.
    path.write_text('0 .5 .5 .2 .2\nbroken row\n','utf-8')
    with pytest.raises(ValueError):aug._parse_yolo_label(path,kpt_count=0,kpt_dim=0)
    path.write_text('1.5 .5 .5 .2 .2\n','utf-8')
    with pytest.raises(ValueError):aug._parse_yolo_label(path,kpt_count=0,kpt_dim=0)
    image,objects=scene();x,y,_=objects[0].keypoints[0];objects[0].keypoints[0]=(x,y,0.)
    with pytest.raises(ValueError,match='widocznych narożników'):
        aug._transform_annotation_objects(objects,np.eye(3),width=600,height=400)
    with pytest.raises(ValueError,match='Zapisana ramka'):
        aug._format_augmented_labels(bboxes=[[.5,.5,.0000002,.8]],class_labels=[0],keypoints=[],
            visibility_groups=[[]],width=600,height=400,kpt_count=0,kpt_dim=0)


def test_preview_export_same_annotations_pixels_and_train_only(tmp_path):
    source=make_dataset(tmp_path/'data');root=source.parents[2]
    original_hashes={p:sha(p) for p in root.rglob('*') if p.is_file()}
    profile=aug.AugmentationProfile(enabled=True,extra_count=1,sample_size=1,task_target='plate',geometry_scale=.6,
        perspective_horizontal=.25,perspective_vertical=-.2,randomness_mode='fixed')
    ok,message,stats=aug.augment_yolo_dataset_train_split(root,profile)
    assert ok,message
    manifest=json.loads((root/'augmentation_manifest.json').read_text('utf-8'))
    row=manifest['generated_files'][0]
    ok,message,preview=aug.preview_augmentation_image(source,profile,sample_seed=row['augmentation_seed'])
    assert ok,message
    generated=cv2.cvtColor(cv2.imread(str(root/row['image'])),cv2.COLOR_BGR2RGB)
    assert np.array_equal(generated,preview['augmented_rgb'])
    assert preview['geometry']==row['geometry']
    labels=aug._parse_yolo_label(root/row['label'],kpt_count=4,kpt_dim=3)
    for label,overlay in zip(labels,preview['augmented_annotations']):
        assert np.allclose(label.bbox,overlay['bbox'],atol=1e-6)
        assert np.allclose([p[:2] for p in label.keypoints],overlay['keypoints'],atol=1e-6)
    ok,_,small=aug.preview_augmentation_image(source,profile,sample_seed=row['augmentation_seed'],max_pixels=16000)
    assert ok and small['preview_size']!=small['full_raster_size']
    assert small['augmented_annotations']==preview['augmented_annotations']
    assert small['geometry']['matrix']==row['geometry']['matrix']
    assert all(sha(p)==digest for p,digest in original_hashes.items())
    assert row['source_image_sha256']==sha(source)
    assert row['source_photo_sha256'] is None # do not confuse unknown scene with a crop/artifact
    assert row['introduced_properties']['scope']=='augmentation_only_not_source_scene_tags'
    # A second batch preserves the first child's lineage instead of replacing it.
    assert aug.augment_yolo_dataset_train_split(root,profile)[0]
    again=json.loads((root/'augmentation_manifest.json').read_text('utf-8'))
    assert len(again['generated_files'])==2 and again['generated_files'][0]==row


def test_saved_native_crop_no_longer_requires_its_historical_photo(tmp_path):
    from auto_annotation_tool.character_recognition.plate_generator import PlateGenerator
    from auto_annotation_tool.data_models import Detection,ImageAnnotation
    image=np.full((220,480,3),60,np.uint8)
    quad=[(110,85),(350,75),(350,135),(110,145)]
    cv2.fillConvexPoly(image,np.array(quad),(240,240,240));cv2.putText(image,'AB123',(135,120),0,.8,(0,0,0),2)
    photo=tmp_path/'photo.png';cv2.imwrite(str(photo),image)
    gt=Detection('plate',1.,(110,75,350,145),polygon=quad,attributes={'plate_annotation_id':'fixture'})
    generator=PlateGenerator(tmp_path/'crops')
    assert generator.generate_from_annotations(photo,ImageAnnotation(photo.name,480,220,[gt]),do_deskew=False,
        enhance_contrast=False,interpolation='linear',model_input_contract={'input_size':[320,320],'source':'technical-model-manifest'})
    prep=next(iter(generator.metadata.values()))['image_preparation']
    crop=cv2.imread(str(next(generator.images_dir.glob('*.jpg'))))
    objects=[aug.YoloObject(i,[.2+i*.12,.5,.07,.45],[]) for i in range(5)]
    profile=aug.AugmentationProfile(task_target='char',geometry_scale=.5,perspective_horizontal=.22,perspective_vertical=.14).normalized()
    before=sha(photo)
    out=aug._apply_annotated_geometry(crop,objects,profile,5,source_item={'provenance':{'image_preparation':prep}})
    assert out['image'].shape==crop.shape
    assert out['geometry']['stage']=='mz_crop'
    assert not np.allclose(out['geometry']['matrix'],np.eye(3))
    assert before==sha(photo)
    without_reference=aug._apply_annotated_geometry(crop,objects,profile,5)
    assert np.array_equal(out['image'],without_reference['image'])
    photo.write_bytes(b'changed test fixture')
    # The current crop path must not read or regenerate its historical source.
    again=aug._apply_annotated_geometry(crop,objects,profile,5,source_item={'provenance':{'image_preparation':prep}})
    assert np.array_equal(out['image'],again['image'])


def test_invalid_variant_no_output_and_reason_is_persisted(tmp_path):
    image,objects=scene()
    obj=aug.YoloObject(0,[.1,.1,.1,.05],[(.05,.075,2.),(.15,.075,2.),(.15,.125,2.),(.05,.125,2.)])
    source=make_dataset(tmp_path/'data',image=image,objects=[obj]);root=source.parents[2]
    profile=aug.AugmentationProfile(mz_work_area_mode='original',enabled=True,extra_count=1,task_target='char',geometry_scale=2,randomness_mode='fixed')
    ok,_,stats=aug.augment_yolo_dataset_train_split(root,profile)
    assert not ok and stats['generated']==0 and stats['rejection_reasons']
    assert len(list((root/'images/train').iterdir()))==1


def test_ranges_and_historical_defaults():
    base=aug.augmentation_profile_from_mapping({'task_target':'char','rotation_limit':5,'scale_limit':.08})
    assert base.geometry_scale==base.detail_scale==1 and base.perspective_horizontal==base.perspective_vertical==0
    assert base.rotation_limit==5 and base.scale_limit==.08 and base.mz_geometry_on_crop
    draft=RangeDraft(base);draft.set(SPEC_BY_KEY['geometry_scale'],True,.2)
    draft.set(SPEC_BY_KEY['perspective_horizontal'],True,.1)
    randomized=replace(base,randomness_mode='manual',manual_randomness=draft.export())
    samples=[aug._jitter_augmentation_profile(randomized,random.Random(i)) for i in range(10)]
    assert all(.8<=p.geometry_scale<=1.2 and -.1<=p.perspective_horizontal<=.1 for p in samples)
    assert len({p.geometry_scale for p in samples})==10
    assert samples[3]==aug._jitter_augmentation_profile(randomized,random.Random(3))


def test_geometry_with_existing_weather_light_relief(tmp_path):
    # Rectified material effects and final crop geometry share preview/export.
    image=np.full((64,256,3),210,np.uint8);cv2.putText(image,'ABC123',(20,45),0,1,(15,15,15),2)
    objects=[aug.YoloObject(i,[.15+i*.13,.5,.09,.65],[]) for i in range(6)]
    source=make_dataset(tmp_path/'data',pose=False,image=image,objects=objects);root=source.parents[2]
    profile=aug.AugmentationProfile(mz_work_area_mode='original',enabled=True,extra_count=1,task_target='char',randomness_mode='fixed',
        geometry_scale=.8,perspective_horizontal=.12,mz_geometry_on_crop=True,detail_scale=.8,
        rain_strength=.08,night_strength=.15,night_light_strength=.6,dark_relief_strength=.1,
        plate_reflect_glare_strength=.1,traffic_headlight_count=1,traffic_headlight_strength=.2)
    ok,message,_=aug.augment_yolo_dataset_train_split(root,profile);assert ok,message
    row=json.loads((root/'augmentation_manifest.json').read_text('utf-8'))['generated_files'][0]
    ok,message,preview=aug.preview_augmentation_image(source,profile,sample_seed=row['augmentation_seed']);assert ok,message
    actual=cv2.cvtColor(cv2.imread(str(root/row['image'])),cv2.COLOR_BGR2RGB)
    assert np.array_equal(actual,preview['augmented_rgb'])
    assert len(preview['augmented_annotations'])==6


def test_existing_tk_editor_geometry_controls_overlay_and_roundtrip(tmp_path):
    import time
    import tkinter as tk
    from PIL import ImageGrab
    from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal
    source=make_dataset(tmp_path/'data',pose=False)
    root=tk.Tk();root.withdraw();errors=[]
    root.report_callback_exception=lambda *args:errors.append(str(args[1]))
    dialog=Step4AugmentationModal(root,target='char',profile=aug.AugmentationProfile(task_target='char',randomness_mode='fixed'),sample_images=[source])
    try:
        dialog.window.geometry('1180x800+30+40')
        dialog._select_toolbox('geometry')
        dialog.geometry_scale_var.set(.65);dialog.perspective_horizontal_var.set(.2)
        def wait(predicate):
            deadline=time.monotonic()+25
            ready=[]
            def poll():
                if predicate():ready.append(True);root.quit()
                elif time.monotonic()>=deadline:root.quit()
                else:root.after(25,poll)
            root.after(25,poll);root.mainloop()
            assert ready,'Existing Tk preview did not finish: '+str(dialog.preview_status_lbl.cget('text'))
        wait(lambda:getattr(dialog,'_last_preview_payload',{}).get('sample_profile',{}).get('geometry_scale')==.65)
        root.update_idletasks()
        payload=dialog._last_preview_payload
        assert len(payload['augmented_annotations'])==2
        canvas=dialog.augmented_canvas
        drawn=canvas.find_withtag('annotation_overlay')
        assert len(drawn)==2
        mapping=dialog._preview_canvas_mappings[id(canvas)]
        box=payload['augmented_annotations'][0]['bbox'];q=[box[0]-box[2]/2,box[1]-box[3]/2]
        expected=[mapping['display_left']-mapping['crop_left']+q[0]*mapping['resized_w'],
                  mapping['display_top']-mapping['crop_top']+q[1]*mapping['resized_h']]
        assert np.allclose(canvas.coords(drawn[0])[:2],expected)
        profile=dialog._profile_from_vars()
        assert profile.geometry_scale==.65 and profile.perspective_horizontal==.2 and profile.enabled
        dialog._apply_profile_to_vars(replace(profile,perspective_vertical=-.15))
        assert dialog.perspective_vertical_var.get()==-.15
        dialog.geometry_annotations_var.set(False)
        dialog._draw_preview_images(payload)
        assert not canvas.find_withtag('annotation_overlay')
        dialog.geometry_annotations_var.set(True);dialog._draw_preview_images(payload)
        # A capture of the real native test window, not a rendered mockup.
        root.update()
        x,y=dialog.window.winfo_rootx(),dialog.window.winfo_rooty()
        capture_error=None
        try:ImageGrab.grab(bbox=(x,y,x+dialog.window.winfo_width(),y+dialog.window.winfo_height())).save(tmp_path/'editor_windows.png')
        except OSError as exc:capture_error=str(exc)
        (tmp_path/'gui_receipt.json').write_text(json.dumps(dict(native_tk_controls=True,
            annotations=2,profile_roundtrip=True,overlay_coordinate_check=True,
            window_size=[dialog.window.winfo_width(),dialog.window.winfo_height()],capture_error=capture_error),indent=2),'utf-8')
        wait(lambda:getattr(dialog,'_last_preview_payload',{}).get('sample_profile',{}).get('perspective_vertical')==-.15
             and not dialog._effect_preview_worker_running)
        dialog._finish_effect_preview_worker(dialog._effect_preview_request_id,source,False,'Wariant odrzucony — próba kontrolna',{})
        assert not hasattr(dialog,'_last_preview_payload')
        assert not canvas.find_withtag('annotation_overlay')
        assert not errors,errors
    finally:
        dialog._cancel();root.update();root.destroy()
