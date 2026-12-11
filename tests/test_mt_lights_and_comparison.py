import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from auto_annotation_tool.training import dataset_augmentation as a
from auto_annotation_tool.training.augmentation_ranges import SPEC_BY_KEY
from auto_annotation_tool.gui.z4_dataset_preview import (
    _AugmentationSources, _collect_dataset_items, _read_image, save_dataset_comparison,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root):
    for kind in ('images', 'labels'):
        (root/kind/'train').mkdir(parents=True)
    (root/'data.yaml').write_text('names: [plate]\nnc: 1\nkpt_shape: [4, 3]\ntrain: images/train\n', encoding='utf-8')
    path=root/'images/train/source.png'
    im=np.full((120,160,3),90,np.uint8)
    cv2.rectangle(im,(30,50),(125,75),(210,210,210),-1)
    cv2.putText(im,'ABC123',(34,68),cv2.FONT_HERSHEY_SIMPLEX,.45,(10,10,10),1)
    cv2.imwrite(str(path),im)
    label=root/'labels/train/source.txt'
    label.write_text('0 .5 .5 .6 .3 .2 .35 2 .8 .35 2 .8 .65 2 .2 .65 2\n')
    return path,im


@pytest.mark.parametrize('index',[1,2,3])
def test_each_mt_reflector_affects_pixels_without_reconstructing_character_relief(index):
    im=np.full((120,160,3),80,np.uint8)
    base=a.AugmentationProfile(task_target='plate',night_strength=.6,night_light_strength=.3)
    key='traffic_headlight_strength' if index==1 else f'traffic_headlight_{index}_strength'
    profile=replace(base,**{key:.8})
    with patch.object(a,'_build_symbol_contour_height_map',side_effect=AssertionError('MT relief forbidden')):
        baseline=a._apply_image_postprocess(im,base,random.Random(42))
        changed=a._apply_image_postprocess(im,profile,random.Random(42))
    assert np.count_nonzero(changed!=baseline)>500
    assert 'plate' in SPEC_BY_KEY[key].targets
    assert not a._mt_scene_cuda_fastpath_eligible(profile)
    actual,backend=a._apply_mt_scene_postprocess_cuda(im,profile,seed=42)
    assert backend=='CPU/OpenCV/NumPy' and np.array_equal(actual,changed)


@pytest.mark.parametrize('size',[(240,120),(120,240),(160,120)])
def test_light_world_field_preserves_aspect_and_normalized_position_across_resolution(size):
    w,h=size
    profile=a.AugmentationProfile(task_target='plate',traffic_headlight_strength=.8,
        traffic_headlight_source_world_x=.1,traffic_headlight_source_world_y=-.1,traffic_headlight_source_world_z=.7,
        traffic_headlight_target_world_x=.1,traffic_headlight_target_world_y=-.1)
    assert a._scene_plate_dimensions(profile,h,w)==(1.,h/w)
    small=a._scene_headlight_field(profile,1,h,w)
    big=a._scene_headlight_field(profile,1,h*2,w*2)
    # Endpoint-inclusive grid: compare the actual scalar irradiance, not only parameters.
    field=next(k for k in ('field','light','diffuse') if k in small)
    reduced=cv2.resize(big[field],(w,h),interpolation=cv2.INTER_AREA)
    assert np.mean(np.abs(small[field]-reduced)) < .015


def test_generated_pixels_preset_sampled_parameters_and_source_hashes(tmp_path):
    root=tmp_path/'dataset';source,im=fixture(root)
    before={p:sha(p) for p in root.rglob('*') if p.is_file()}
    profile=a.AugmentationProfile(enabled=True,extra_count=1,sample_size=1,task_target='plate',randomness_mode='fixed',
        night_strength=.6,night_light_strength=.3,traffic_headlight_strength=.8,traffic_headlight_2_strength=.6,
        traffic_headlight_3_strength=.4,rain_strength=.06,scene_plate_texture_enabled=False)
    path=a.save_augmentation_preset(profile,'lights',target='plate',destination=tmp_path/'lights.json')
    loaded=a.load_augmentation_preset(path,target='plate')
    assert loaded==profile.normalized()
    ok,message,stats=a.augment_yolo_dataset_train_split(root,loaded)
    assert ok,message
    record=json.loads((root/'augmentation_manifest.json').read_text('utf-8'))['generated_files'][0]
    assert record['applied_profile']['traffic_headlight_3_strength']==.4
    assert record['execution_backend']=='CPU/OpenCV/NumPy'
    ok,message,payload=a.preview_augmentation_image(source,loaded,sample_seed=record['augmentation_seed'])
    assert ok,message
    saved=cv2.cvtColor(cv2.imread(str(root/record['image'])),cv2.COLOR_BGR2RGB)
    assert np.array_equal(saved,payload['augmented_rgb'])
    assert record['geometry']['stage']=='unchanged_mt_scene'
    assert all(sha(p)==digest for p,digest in before.items())


def pair_fixture(tmp_path):
    root=tmp_path/'dataset';source,im=fixture(root)
    effect=root/'images/train/effect.png';cv2.imwrite(str(effect),im//2)
    label=root/'labels/train/effect.txt';label.write_text('0 .25 .5 .2 .1\n')
    source_label=root/'labels/train/source.txt'
    record=dict(image=str(effect.relative_to(root)),label=str(label.relative_to(root)),
        source_image=str(source.relative_to(root)),source_label=str(source_label.relative_to(root)),
        source_image_sha256=sha(source),source_label_sha256=sha(source_label),
        output_image_sha256=sha(effect),output_label_sha256=sha(label))
    (root/'augmentation_manifest.json').write_text(json.dumps({'generated_files':[record]}))
    return root,source,effect,label


def test_manifest_pair_survives_unrelated_file_names(tmp_path):
    root,source,effect,label=pair_fixture(tmp_path)
    new_source=source.with_name('renamed_reference.png');source.rename(new_source)
    new_effect=effect.with_name('totally_unrelated.png');effect.rename(new_effect)
    item=next(i for i in _collect_dataset_items(root) if i['image']==new_effect)
    pair=_AugmentationSources(root).resolve(item)
    assert pair['synthetic'] and pair['source']==new_source
    assert pair['source_label'].name=='source.txt'
    assert pair['effect_label']==label


def test_missing_or_changed_reference_never_substitutes_similar_name(tmp_path):
    root,source,effect,label=pair_fixture(tmp_path)
    Image.new('RGB',(160,120),'red').save(source)
    pair=_AugmentationSources(root).resolve(dict(image=effect,label=label))
    assert pair['synthetic'] and pair['source'] is None
    assert pair['reason']=='Nie odnaleziono obrazu źródłowego'


def test_modified_effect_is_not_a_verified_pair(tmp_path):
    root,source,effect,label=pair_fixture(tmp_path)
    Image.new('RGB',(160,120),'red').save(effect)
    pair=_AugmentationSources(root).resolve(dict(image=effect,label=label))
    assert pair['synthetic'] and pair['source'] is None


def test_original_is_single_and_boards_keep_native_pixels_and_separate_labels(tmp_path):
    root,source,effect,label=pair_fixture(tmp_path)
    resolver=_AugmentationSources(root)
    assert not resolver.resolve(dict(image=source,label=root/'labels/train/source.txt'))['synthetic']
    item=dict(image=effect,label=label)
    plain=save_dataset_comparison(root,item,tmp_path/'plain.png')
    marked=save_dataset_comparison(root,item,tmp_path/'marked.png',annotations=True)
    a1=np.asarray(_read_image(plain));a2=np.asarray(_read_image(marked))
    assert not np.array_equal(a1,a2)
    # For 160px originals the layout retains pixels, centered in a 320px cell.
    assert np.array_equal(a1[64:184,96:256],np.asarray(_read_image(source)))
    assert np.array_equal(a1[64:184,432:592],np.asarray(_read_image(effect)))
    with pytest.raises(ValueError):
        save_dataset_comparison(root,item,source)


def test_export_rechecks_changed_source_and_rejects_wrong_original_labels(tmp_path):
    root,source,effect,label=pair_fixture(tmp_path);resolver=_AugmentationSources(root);item=dict(image=effect,label=label)
    assert resolver.resolve(item)['source']==source
    (root/'labels/train/source.txt').write_text('0 .9 .9 .1 .1\n')
    with pytest.raises(ValueError,match='anotacji oryginału'):
        save_dataset_comparison(root,item,tmp_path/'wrong.png',annotations=True,sources=resolver)
    Image.new('RGB',(160,120),'blue').save(source)
    with pytest.raises(ValueError,match='obrazu źródłowego'):
        save_dataset_comparison(root,item,tmp_path/'wrong.png',sources=resolver)


def test_original_does_not_become_effect_when_neutral_variant_has_identical_bytes(tmp_path):
    root,source,effect,label=pair_fixture(tmp_path)
    effect.write_bytes(source.read_bytes())
    manifest=root/'augmentation_manifest.json';data=json.loads(manifest.read_text())
    data['generated_files'][0]['output_image_sha256']=sha(effect)
    manifest.write_text(json.dumps(data))
    reader=_AugmentationSources(root)
    assert not reader.resolve(dict(image=source,label=root/'labels/train/source.txt'))['synthetic']
    assert reader.resolve(dict(image=effect,label=label))['synthetic']


def test_duplicate_manifest_sources_are_not_silently_disambiguated(tmp_path):
    root,source,effect,label=pair_fixture(tmp_path)
    manifest=root/'augmentation_manifest.json';data=json.loads(manifest.read_text())
    data['generated_files'].append(dict(data['generated_files'][0],source_image_sha256='0'*64))
    manifest.write_text(json.dumps(data))
    pair=_AugmentationSources(root).resolve(dict(image=effect,label=label))
    assert pair['synthetic'] and pair['source'] is None
    assert 'Niejednoznaczne' in pair['reason']
