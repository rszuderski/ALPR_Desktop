import json
from contextlib import contextmanager
import cv2,numpy as np,pytest
from auto_annotation_tool.synthetic_plates import render as r
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.batch import _write_sample
from auto_annotation_tool.training import dataset_augmentation as a
from auto_annotation_tool.training.procedural_preview_snapshot import sample_snapshot,checked_snapshot,_entries

PROFILE=a.AugmentationProfile(task_target='char',randomness_mode='fixed',dark_relief_strength=0,night_light_strength=0)


@contextmanager
def fixture(root,backend='cpu'):
    device=create_backend(backend)
    try:base=r.render_clean('CNA39','historic',seed=55,backend=device)
    finally:device.close()
    row=_write_sample(root,'preview',base)
    (root/'data.yaml').write_text('names: '+json.dumps(list(r.ALPHABET)),encoding='utf-8')
    with sample_snapshot(base,root,row) as descriptor:
        manifest=dict(items=[dict(row,plate_layout_gt=base.reference['plate_layout_gt'],procedural_preview=descriptor)])
        (root/'metadata_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        yield base,root/row['image_path'],root/row['label_path'],descriptor,manifest


@pytest.mark.parametrize('backend',['cpu','gpu'])
def test_original_snapshot_accepted_without_rerender(tmp_path,backend,monkeypatch):
    with fixture(tmp_path,backend) as (base,path,label,descriptor,manifest):
        expected=r.with_effects(base,PROFILE,55,sample_variation=False,include_debug=True)
        def forbidden(*args,**kwargs):raise AssertionError('Do not rerender the base with another backend')
        monkeypatch.setattr(r,'render_clean',forbidden)
        ok,message,payload=a.preview_augmentation_image(path,PROFILE,sample_seed=55,include_contours=True)
        assert ok,message
        assert np.array_equal(payload['augmented_rgb'],cv2.cvtColor(expected.image,cv2.COLOR_BGR2RGB))
        assert descriptor['backend']['kind']==backend
        for g,annotation in zip(expected.reference['glyphs'],payload['augmented_annotations']):
            assert g['class_id']==annotation['class_id']
            assert np.allclose(r.yolo_box(g['bbox'],expected.image.shape[1::-1]),annotation['bbox'])
        with checked_snapshot(descriptor,base.image,path) as frozen:
            assert np.shares_memory(frozen.working_image,base.working_image)
            assert not frozen.image.flags.writeable
    assert not _entries


@pytest.mark.parametrize('mutation',['png','label','recipe','remove_descriptor','working','mask'])
def test_actual_corruption_rejected(tmp_path,mutation):
    with fixture(tmp_path) as (base,path,label,descriptor,manifest):
        if mutation=='png':
            image=cv2.imread(str(path));image[10,10]^=255;cv2.imwrite(str(path),image)
        elif mutation=='label':label.write_text('0 0.5 0.5 0.2 0.2\n')
        elif mutation=='recipe':
            manifest['items'][0]['procedural_preview']['seed']+=1
            (tmp_path/'metadata_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        elif mutation=='remove_descriptor':
            manifest['items'][0].pop('procedural_preview')
            (tmp_path/'metadata_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        elif mutation=='working':base.working_image[10,10]^=255
        elif mutation=='mask':base.working_masks[0][10,10]^=255
        ok,message,payload=a.preview_augmentation_image(path,PROFILE,sample_seed=55)
        assert not ok,message
        assert payload['variant_valid'] is False
        assert any(word in message.lower() for word in ('zmieniono','usunięto')),message
    assert not _entries


def test_closed_snapshot_does_not_fall_back_to_cpu(tmp_path):
    with fixture(tmp_path) as (base,path,label,descriptor,manifest):pass
    ok,message,payload=a.preview_augmentation_image(path,PROFILE,sample_seed=55)
    assert not ok and 'wygasła' in message
    assert not _entries


def test_post_render_mutation_rejected(tmp_path,monkeypatch):
    with fixture(tmp_path) as (base,path,label,descriptor,manifest):
        original=r.with_effects
        def mutate(*args,**kwargs):
            result=original(*args,**kwargs);base.image[10,10]^=255;return result
        monkeypatch.setattr(r,'with_effects',mutate)
        ok,message,payload=a.preview_augmentation_image(path,PROFILE,sample_seed=55)
        assert not ok and 'Zmieniono bufor' in message
