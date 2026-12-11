"""Actual installed data pipeline, no model optimization or research photographs."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch
import yaml
from PIL import Image, ImageDraw

from auto_annotation_tool.training import online_augmentation as online


def technical_dataset(root, target):
    """Independent drawn technical fixtures; not EVAL396/FINAL500 imagery."""
    root=Path(root);names={0:'plate'} if target=='plate' else dict(enumerate('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
    data=dict(path=str(root.resolve()),train='images/train',val='images/val',test='images/test',names=names,nc=len(names))
    if target=='plate':data.update(kpt_shape=[4,3],flip_idx=[1,0,3,2])
    for split,count in [('train',4),('val',2),('test',2)]:
        (root/'images'/split).mkdir(parents=True,exist_ok=True);(root/'labels'/split).mkdir(parents=True,exist_ok=True)
        for i in range(count):
            w,h=(384,256) if target=='plate' else (256,64)
            im=Image.new('RGB',(w,h),(55+i*9,70+len(split)*4,95));draw=ImageDraw.Draw(im)
            if target=='plate':
                draw.rectangle((64,96,320,160),fill=(215,220,210),outline=(20,20,20),width=2)
                draw.text((90,118),'A1203',fill=(25,25,25))
                boxes='0 .5 .5 .6666666667 .25 '+ ' '.join(map(str,[64/w,96/h,2,320/w,96/h,2,320/w,160/h,2,64/w,160/h,2]))
            else:
                draw.rectangle((0,0,w-1,h-1),fill=(205,210,195))
                boxes=[]
                for j,char in enumerate('A120'):
                    x=30+j*48;y=15
                    draw.text((x,y),char,fill=(20,30,40),font_size=30)
                    a,b,c,d=draw.textbbox((x,y),char,font_size=30)
                    boxes.append(f'{list(names.values()).index(char)} {(a+c)/2/w} {(b+d)/2/h} {(c-a)/w} {(d-b)/h}')
                boxes='\n'.join(boxes)
            draw.rectangle((2+i,2,9+i,7),fill=(105,120,130+len(split)))
            im.save(root/'images'/split/f'technical_{target}_{split}_{i}.png')
            (root/'labels'/split/f'technical_{target}_{split}_{i}.txt').write_text(boxes+'\n','utf-8')
    (root/'data.yaml').write_text(yaml.safe_dump(data,sort_keys=False),'utf-8')
    return data


def dataset_for(root,target,recipe,split='train'):
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    data=yaml.safe_load((Path(root)/'data.yaml').read_text('utf-8'))
    hyp=get_cfg(overrides={k:recipe[k] for k in online.ARG_FIELDS})
    dataset=YOLODataset(img_path=str(Path(root)/'images'/split),data=data,task='pose' if target=='plate' else 'detect',
        imgsz=320 if target=='char' else 256,augment=split=='train',hyp=hyp,rect=False,cache=False,batch_size=1)
    dataset._acceptance_hyp=hyp  # The same object passed into the native constructor.
    return dataset


@pytest.mark.parametrize('target',['plate','char'])
def test_neutral_actual_pipeline_matches_deterministic_preprocess(tmp_path,target):
    from ultralytics.data.augment import Compose,LetterBox,Format
    technical_dataset(tmp_path,target);recipe=online.make_recipe(target=target)
    ds=dataset_for(tmp_path,target,recipe)
    pipeline=online.pipeline_snapshot(ds)
    assert all(n['random_active'] is False for n in pipeline['transforms'])
    ref=Compose([LetterBox(new_shape=(ds.imgsz,ds.imgsz)),Format(bbox_format='xywh',normalize=True,
        return_keypoint=target=='plate',batch_idx=True,bgr=0.)])(deepcopy(ds.get_image_and_label(0)))
    for _ in range(8):
        sample=ds[0]
        assert torch.equal(sample['img'],ref['img'])
        for key in ('cls','bboxes',*(['keypoints'] if target=='plate' else [])):
            assert torch.allclose(sample[key],ref[key],atol=1e-6),key
    for split in ('val','test'):
        ds=dataset_for(tmp_path,target,online.make_recipe(online.LIBRARY,target=target),split)
        assert all(n['random_active'] is False for n in online.pipeline_snapshot(ds)['transforms'])


@pytest.mark.parametrize('target',['plate','char'])
def test_custom_brightness_reaches_transform_and_changes_raster(tmp_path,target):
    technical_dataset(tmp_path,target)
    neutral=dataset_for(tmp_path,target,online.make_recipe(target=target))[0]
    ds=dataset_for(tmp_path,target,online.make_recipe(online.CUSTOM,target=target,values={'hsv_v':.5}))
    hsv=next(n for n in online.pipeline_snapshot(ds)['transforms'] if n['name']=='RandomHSV')
    assert hsv['parameters']['vgain']==.5 and hsv['random_active']
    assert any(not torch.equal(ds[0]['img'],neutral['img']) for _ in range(8))


def test_library_values_and_additional_transforms_are_real(tmp_path):
    technical_dataset(tmp_path,'char');recipe=online.make_recipe(online.LIBRARY,target='char')
    defaults=online.library_contract()['defaults']
    assert recipe['hsv_s']==defaults['hsv_s'] and recipe['translate']==defaults['translate']
    assert recipe['fliplr']==recipe['flipud']==0
    tree=online.pipeline_snapshot(dataset_for(tmp_path,'char',recipe))
    albu=next(n for n in tree['transforms'] if n['name']=='Albumentations')
    assert albu['random_active']
    assert {'Blur','MedianBlur','ToGray','CLAHE'} <= {n['name'] for n in tree['transforms'] if n['random_active']}
    actual=[dict(name=n['name'],p=n['parameters']['p']) for n in tree['transforms'] if n['path'].startswith(albu['path']+'/')]
    assert recipe['online_augmentation']['additional_transforms']==actual


@pytest.mark.parametrize('field,value',[('mosaic',-1),('translate',1.1),('hsv_v',float('nan')),('close_mosaic',.5),('degrees',-1),('copy_paste',.2)])
def test_invalid_values_not_silently_clamped(field,value):
    with pytest.raises(ValueError):online.make_recipe(online.CUSTOM,values={field:value})


@pytest.mark.parametrize('target',['plate','char'])
@pytest.mark.parametrize('field',['fliplr','flipud'])
def test_flips_cannot_be_injected(target,field):
    with pytest.raises(ValueError,match='fliplr=0'):online.make_recipe(online.CUSTOM,target=target,values={field:.5})


def test_legacy_frozen_protocol_is_readable_but_not_silently_upgraded():
    old={'fliplr':0.,'flipud':0.,'augmentation_policy':'source_only'};before=deepcopy(old)
    with pytest.raises(ValueError,match='pełnej augmentacji'):
        online.resolve_new_protocol(old,target='char',strict=True)
    assert old==before


def test_qualified_resume_retains_saved_recipe_and_unknown_resume_is_blocked(tmp_path):
    recipe=online.make_recipe(online.CUSTOM,target='char',values={'hsv_v':.3})
    args={k:recipe[k] for k in online.ARG_FIELDS}
    path=tmp_path/'last.pt';torch.save(dict(train_args=args,version=online.library_contract()['ultralytics']),path)
    before=path.read_bytes();run=SimpleNamespace(training_protocol_requested=recipe)
    assert online.inspect_resume_recipe(run,path)['arguments']==args
    assert path.read_bytes()==before
    with pytest.raises(ValueError,match='Brak zgodnego zapisu'):
        online.inspect_resume_recipe(SimpleNamespace(training_protocol_requested={}),path)
    assert path.read_bytes()==before


def test_new_checkpoint_semantics_are_not_taken_from_parent():
    resolved=online.resolve_new_protocol({},target='char')
    assert resolved['online_augmentation']['profile']==online.NEUTRAL
    assert all(resolved[k]==0 for k in online.FIELDS)
    assert resolved['augmentations']==[]


@pytest.mark.parametrize('key',['erasing','auto_augment','made_up'])
def test_unsupported_online_field_is_rejected(key):
    with pytest.raises(ValueError,match='Nieobsługiwane'):
        online.make_recipe(online.CUSTOM,values={key:.3})


def test_multi_scale_reaches_native_batch_preprocessing():
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from unittest.mock import patch
    runtime=SimpleNamespace(args=SimpleNamespace(imgsz=320,multi_scale=.5),device=torch.device('cpu'),stride=32)
    sample=dict(img=torch.ones((1,3,320,320),dtype=torch.uint8)*128,bboxes=torch.tensor([[.5,.5,.5,.2]]))
    with patch('ultralytics.models.yolo.detect.train.random.randrange',return_value=448):
        output=DetectionTrainer.preprocess_batch(runtime,sample)
    assert output['img'].shape==(1,3,448,448)
    assert torch.allclose(output['bboxes'],torch.tensor([[.5,.5,.5,.2]]))


def test_close_mosaic_records_changed_actual_pipeline(tmp_path):
    technical_dataset(tmp_path,'char')
    recipe=online.make_recipe(online.CUSTOM,target='char',values={'mosaic':1.,'close_mosaic':1})
    ds=dataset_for(tmp_path,'char',recipe)
    runtime=SimpleNamespace(args=ds._acceptance_hyp,epoch=0,train_loader=SimpleNamespace(dataset=ds))
    run=SimpleNamespace(training_protocol_requested=recipe)
    first=online.capture_runtime(run,runtime,stage='initialized')
    ds.close_mosaic(hyp=deepcopy(ds._acceptance_hyp));runtime.epoch=1
    last=online.capture_runtime(run,runtime,stage='first_batch')
    get=lambda event:next(n for n in event['pipelines']['train']['transforms'] if n['name']=='Mosaic')
    assert get(first)['parameters']['p']==1. and get(first)['random_active']
    assert get(last)['parameters']['p']==0. and not get(last)['random_active']


def test_worker_progress_delivers_actual_recipe_without_writing_history():
    from unittest.mock import Mock
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    trainer=YOLOPoseTrainer.__new__(YOLOPoseTrainer)
    trainer.current_run=SimpleNamespace(training_protocol_snapshot={});trainer.history=Mock();trainer.on_progress=Mock()
    actual={'augmentation_runtime':{'profile':'Neutralny ALPR'},'actual':{'mosaic':0}}
    trainer._emit_worker_event({'type':'progress','percent':0.,'message':'observed','training_protocol_snapshot':actual})
    assert trainer.current_run.training_protocol_snapshot==actual
    trainer.history.update_run.assert_not_called()
