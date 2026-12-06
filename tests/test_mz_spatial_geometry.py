"""MZ surface effects and the final crop must share one coordinate contract."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np
import pytest
import yaml
from auto_annotation_tool.training import dataset_augmentation as a


def fixture(folder, height):
    image=np.full((height,256,3),230,np.uint8)
    objects=[]
    for row in range(height//64):
        for col in range(4):
            x=58+col*34;y=20+row*64
            cv2.rectangle(image,(x,y),(x+18,y+28),(20,20,20),-1)
            objects.append(a.YoloObject(col,[((x+x+19)/2)/256,((y+y+29)/2)/height,19/256,29/height],[]))
    cfg=dict(path=str(folder),train='images/train',val='images/val',test='images/test',nc=4,names=['A','B','1','2'])
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'data.yaml').write_text(yaml.safe_dump(cfg),'utf-8')
    rows=[]
    for split in ('train','val','test'):
        (folder/f'images/{split}').mkdir(parents=True);(folder/f'labels/{split}').mkdir(parents=True)
        path=folder/f'images/{split}/fixture.png';cv2.imwrite(str(path),image)
        (folder/f'labels/{split}/fixture.txt').write_text('\n'.join(str(o.class_id)+' '+' '.join(map(str,o.bbox)) for o in objects)+'\n')
        rows.append(dict(image_path=f'images/{split}/fixture.png',layout={'plate_layout_gt':'two_row' if height==128 else 'single_row'}))
    # Native manifest uses the image-relative key; no historical data is edited.
    (folder/'metadata_manifest.json').write_text(json.dumps({'items':rows}),'utf-8')
    return folder/'images/train/fixture.png',image,objects


EFFECTS=[
    dict(dark_relief_strength=.8,night_light_strength=.7,traffic_headlight_count=2,traffic_headlight_strength=.4,traffic_headlight_2_strength=.3),
    dict(dark_relief_strength=.5,plate_reflect_curve_strength=.7,plate_reflect_glare_strength=.3,water_film_strength=.3,water_film_lens_strength=.15,wet_reflection_strength=.2),
    dict(rain_strength=.12,rain_lens_strength=.15,dirt_flow_strength=.2,dirt_flow_points=3,wet_mud_gloss_strength=.4,night_strength=.15,night_light_strength=.7),
    dict(brightness_limit=.15,contrast_limit=.1,blur_strength=.15,overexposure_strength=.1,detail_scale=.65),
]


@pytest.mark.parametrize('height',[64,128])
@pytest.mark.parametrize('effects',EFFECTS)
def test_generated_preview_surface_and_labels_agree(tmp_path,height,effects):
    source,image,objects=fixture(tmp_path/'data',height);folder=source.parents[2]
    originals={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*') if p.is_file()}
    profile=a.AugmentationProfile(mz_work_area_mode='original',task_target='char',randomness_mode='fixed',enabled=True,extra_count=1,
        geometry_scale=.72,geometry_translate_x=.025,rotation_limit=2,perspective_horizontal=.09,perspective_vertical=-.03,**effects)
    ok,message,stats=a.augment_yolo_dataset_train_split(folder,profile)
    assert ok,message
    entry=json.loads((folder/'augmentation_manifest.json').read_text('utf-8'))['generated_files'][0]
    ok,message,preview=a.preview_augmentation_image(source,profile,sample_seed=entry['augmentation_seed'],include_contours=True)
    assert ok,message
    saved=cv2.cvtColor(cv2.imread(str(folder/entry['image'])),cv2.COLOR_BGR2RGB)
    assert np.array_equal(saved,preview['augmented_rgb'])
    assert entry['geometry']==preview['geometry']
    assert entry['geometry']['pipeline']['version']=='mz_surface_then_crop_v1'
    assert entry['geometry']['plate_layout']==('two_row' if height==128 else 'single_row')
    outside=preview['surface_coverage']<=0
    assert outside.sum()>100
    assert not np.any(saved[outside])
    assert not np.any(preview['rain_edge_debug_mask'][outside])
    labels=a._parse_yolo_label(folder/entry['label'],kpt_count=0,kpt_dim=0)
    assert len(labels)==len(objects)
    for label,overlay in zip(labels,preview['augmented_annotations']):
        assert label.class_id==overlay['class_id']
        assert np.allclose(label.bbox,overlay['bbox'],atol=1e-6)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in originals.items())


@pytest.mark.parametrize('height',[64,128])
def test_geometry_does_not_change_rectified_surface(tmp_path,height):
    source,image,objects=fixture(tmp_path/'data',height)
    p=a.AugmentationProfile(mz_work_area_mode='original',task_target='char',randomness_mode='fixed',dark_relief_strength=.7,traffic_headlight_strength=.5)
    plain=a._render_mz_sample(image,objects,p,91)
    warped=a._render_mz_sample(image,objects,replace(p,geometry_scale=.65,perspective_horizontal=.15),91)
    assert np.array_equal(plain['debug']['contour_source_image'],warped['debug']['contour_source_image'])
    expected=cv2.warpPerspective(plain['image'],np.asarray(warped['geometry']['matrix']),(256,height),flags=cv2.INTER_LINEAR)
    assert np.array_equal(expected,warped['image'])
    # Default fixed-crop transforms cannot feed their new black margin into relief.
    assert np.array_equal(warped['debug']['contour_source_image'],image)


@pytest.mark.parametrize('height',[64,128])
def test_material_bend_labels_contain_the_same_raster_characters(tmp_path,height):
    _,image,objects=fixture(tmp_path/'data',height)
    p=a.AugmentationProfile(mz_work_area_mode='original',task_target='char',plate_reflect_curve_strength=1.5)
    bent=a._apply_plate_horizontal_curve_effect(image,p)
    labels=a._curve_annotation_objects(objects,p,256,height)
    # Inspect each isolated ink component; curvature is spatial, not just shading.
    count,components,stats,_=cv2.connectedComponentsWithStats((bent[:,:,0]<60).astype('uint8'),8)
    assert count-1==len(objects)
    for x,y,w,h,area in stats[1:]:
        assert any((cx-bw/2)*256<=x+.6 and (cy-bh/2)*height<=y+.6 and
                   (cx+bw/2)*256>=x+w-.6 and (cy+bh/2)*height>=y+h-.6
                   for cx,cy,bw,bh in [o.bbox for o in labels])
