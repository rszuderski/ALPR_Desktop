from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import json,shutil,hashlib,random
import numpy as np
import cv2
import pytest
from auto_annotation_tool.training import dataset_augmentation as a
from auto_annotation_tool.training.train_composition import split_inventory, finalize_train_composition, resolve_base_dataset
from auto_annotation_tool.gui.z4_dataset_preview import _AugmentationSources,_collect_dataset_items

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('bloom',[0.,.6])
def test_cuda_night_keeps_camera_glare_and_cpu_noise(bloom):
    import torch
    if not torch.cuda.is_available():pytest.skip('Real CUDA required')
    image=np.random.default_rng(42).integers(0,256,(257,263,3),dtype=np.uint8)
    p=a.AugmentationProfile(task_target='plate',night_strength=.63,night_light_strength=.3,
        light_normal_strength=.7,night_bloom_strength=bloom,seed=42)
    cpu,_=a._apply_mt_scene_postprocess_cuda(image,p,seed=42,backend='cpu')
    gpu,used=a._apply_mt_scene_postprocess_cuda(image,p,seed=42,backend='cuda')
    assert 'CUDA' in used
    delta=np.abs(cpu.astype(float)-gpu.astype(float))
    assert delta.max()<=1 and delta.mean()<.01
    assert np.array_equal(gpu,a._apply_mt_scene_postprocess_cuda(image,p,seed=42,backend='cuda')[0])

def fixture(root,role='plate'):
    import yaml
    cfg=dict(path=str(root),train='images/train',val='images/val',test='images/test',names=['A','B'],nc=2)
    if role=='plate':cfg.update(kpt_shape=[4,3])
    root.mkdir();(root/'data.yaml').write_text(yaml.safe_dump(cfg),'utf-8')
    metadata=[]
    for i,split in enumerate(('train','val','test')):
        for kind in ('images','labels'):(root/kind/split).mkdir(parents=True)
        im=np.full((64,256,3),100+i*30,np.uint8);cv2.putText(im,'AB123',(20,45),cv2.FONT_HERSHEY_SIMPLEX,1,(20,20,20),2)
        cv2.imwrite(str(root/f'images/{split}/x{i}.png'),im)
        row='0 .5 .5 .6 .5'+(' .2 .25 2 .8 .25 2 .8 .75 2 .2 .75 2' if role=='plate' else '')
        (root/f'labels/{split}/x{i}.txt').write_text(row+'\n','utf-8')
        if role=='char':
            (root/'source_photos').mkdir(exist_ok=True)
            photo=root/f'source_photos/scene{i}.png'
            cv2.imwrite(str(photo),cv2.copyMakeBorder(im,20,20,20,20,cv2.BORDER_CONSTANT,value=(i,30,70)))
            metadata.append(dict(image_path=f'images/{split}/x{i}.png',source_image_id='img-sha256-'+sha(photo)))
    if metadata:(root/'metadata_manifest.json').write_text(json.dumps({'items':metadata}))
    return root

@pytest.mark.parametrize('role',['plate','char'])
@pytest.mark.parametrize('policy',['mixed','synthetic_only'])
def test_native_variant_population_and_external_reference(tmp_path,role,policy):
    source=fixture(tmp_path/'base',role);inventory=split_inventory(source)
    hashes={p:sha(p) for p in source.rglob('*') if p.is_file()}
    dst=tmp_path/policy;shutil.copytree(source,dst)
    profile=a.AugmentationProfile(enabled=True,extra_count=2,task_target=role,randomness_mode='fixed',
        train_composition=policy,night_strength=.2,traffic_headlight_strength=.4)
    ok,message,stats=a.augment_yolo_dataset_train_split(dst,profile);assert ok,message
    result=finalize_train_composition(dst,source,profile,inventory)
    manifest=json.loads((dst/'augmentation_manifest.json').read_text('utf-8'))
    assert json.loads((dst/'augmentation_profile.json').read_text('utf-8'))==manifest
    assert f"- train po: {result['counts']['train']}" in (dst/'augmentation_report.txt').read_text('utf-8')
    assert result['counts']['train']==(3 if policy=='mixed' else 2)
    assert len(list((dst/'images/train').glob('*.png')))==result['counts']['train']
    assert all(sha(p)==digest for p,digest in hashes.items())
    for split in ('val','test'):
        for kind in ('images','labels'):
            for p in (source/kind/split).iterdir():assert sha(p)==sha(dst/p.relative_to(source))
    resolver=_AugmentationSources(dst)
    syn=next(i for i in _collect_dataset_items(dst) if resolver.resolve(i)['synthetic'])
    pair=resolver.resolve(syn);assert pair['source'] is not None and pair['source'].is_relative_to(source)
    assert pair['source_label'] is not None
    from auto_annotation_tool.training.scene_split import dataset_scene_hashes
    resolved=dataset_scene_hashes(dst,[syn['image']],role='plate' if role=='plate' else 'character')
    assert resolved[syn['image'].resolve()]

def test_new_variant_rejects_empty_synthetic_train_before_copy(tmp_path):
    from auto_annotation_tool.gui import z4_dataset_builder as b
    source=fixture(tmp_path/'base')
    result=b._create_step4_augmented_dataset_variant(SimpleNamespace(),source_dataset_path=source,target='plate',
        profile=a.AugmentationProfile(train_composition='synthetic_only',extra_count=0),progress_var_name='p',status_attr_name='s')
    assert not result['ok'] and 'zera' in result['message']
    assert list(tmp_path.iterdir())==[source]

def test_cross_split_same_scene_blocked(tmp_path):
    source=fixture(tmp_path/'base')
    (source/'images/val/x1.png').write_bytes((source/'images/train/x0.png').read_bytes())
    with pytest.raises(ValueError,match='różnych częściach'):split_inventory(source)

def test_changed_source_blocks_finalization_and_keeps_copies(tmp_path):
    source=fixture(tmp_path/'base');inventory=split_inventory(source);dst=tmp_path/'new';shutil.copytree(source,dst)
    p=a.AugmentationProfile(enabled=True,extra_count=1,task_target='plate',train_composition='synthetic_only')
    assert a.augment_yolo_dataset_train_split(dst,p)[0]
    (source/'labels/train/x0.txt').write_text('0 .5 .5 .4 .4\n')
    with pytest.raises(ValueError,match='zmienił'):finalize_train_composition(dst,source,p,inventory)
    assert (dst/'images/train/x0.png').is_file()

def test_resolve_parent_requires_recorded_identity(tmp_path):
    source=fixture(tmp_path/'base');child=tmp_path/'child';shutil.copytree(source,child)
    p=a.AugmentationProfile(enabled=True,extra_count=1,task_target='plate')
    assert a.augment_yolo_dataset_train_split(child,p)[0]
    with pytest.raises(ValueError,match='pierwotny'):resolve_base_dataset(child)
    (child/'augmentation_scope.json').write_text(json.dumps(dict(source_dataset_dir=str(source))))
    assert resolve_base_dataset(child)==source
    (source/'labels/train/x0.txt').write_text('0 .5 .5 .4 .4\n')
    with pytest.raises(ValueError,match='źródła'):resolve_base_dataset(child)

@pytest.mark.parametrize('shape',[(256,256),(320,180),(180,320)])
def test_shared_light_cpu_cuda_equations_and_seed(shape):
    import torch
    if not torch.cuda.is_available():pytest.skip('No CUDA')
    h,w=shape;im=np.random.default_rng(42).integers(20,220,(h,w,3),dtype=np.uint8)
    p=a._effective_image_profile(a.AugmentationProfile(task_target='plate',night_strength=.3,
        traffic_headlight_strength=.6,traffic_headlight_2_strength=.45,traffic_headlight_3_strength=.4))
    cpu,_=a._apply_mt_scene_postprocess_cuda(im,p,seed=59,backend='cpu')
    gpu,backend=a._apply_mt_scene_postprocess_cuda(im,p,seed=59,backend='cuda')
    assert 'CUDA/Torch lights' in backend
    delta=np.abs(cpu.astype(float)-gpu.astype(float))
    assert delta.mean()<.02 and delta.max()<=2
    again,_=a._apply_mt_scene_postprocess_cuda(im,p,seed=59,backend='cuda')
    assert np.array_equal(gpu,again)

def test_vram_budget_selects_cpu(monkeypatch):
    import torch
    if not torch.cuda.is_available():pytest.skip('No CUDA')
    from auto_annotation_tool.training.augmentation_compute import light_arrays
    from auto_annotation_tool.desktop_device import cuda_device
    requested = []
    def memory(device):
        requested.append(device)
        return 64*1024**2, 4*1024**3
    monkeypatch.setattr(torch.cuda, 'mem_get_info', memory)
    with light_arrays(1024,1024,backend='cuda') as xp:assert not xp.cuda
    assert requested == [cuda_device()]

def test_cuda_failure_does_not_drop_lights(monkeypatch):
    import torch
    if not torch.cuda.is_available():pytest.skip('No CUDA')
    p=a.AugmentationProfile(task_target='plate',traffic_headlight_strength=.6)
    im=np.full((256,256,3),80,np.uint8);expected,_=a._apply_mt_scene_postprocess_cuda(im,p,seed=7,backend='cpu')
    render=a._apply_flat_scene_headlights
    def fail(image,profile,*,arrays):
        if arrays.cuda:raise RuntimeError('controlled CUDA out of memory')
        return render(image,profile,arrays=arrays)
    monkeypatch.setattr(a,'_apply_flat_scene_headlights',fail)
    actual,backend=a._apply_mt_scene_postprocess_cuda(im,p,seed=7,backend='cuda')
    assert 'fallback' in backend and np.array_equal(actual,expected)

def test_mt_rain_has_no_image_edge_collisions_but_mz_keeps_them():
    mt=a._effective_image_profile(a.AugmentationProfile(task_target='plate',rain_edge_mist_strength=1))
    mz=a._effective_image_profile(a.AugmentationProfile(task_target='char',rain_edge_mist_strength=1))
    assert mt.rain_edge_mist_strength==0 and mz.rain_edge_mist_strength==1


@pytest.mark.parametrize('role',['plate','char'])
def test_native_ab_composition_gate_requires_equal_final_counts(tmp_path,role):
    from auto_annotation_tool.training.mz_experiment_runtime import validate_composition_pair
    source=fixture(tmp_path/'base',role);inventory=split_inventory(source)
    roots=[]
    for policy,extra in [('mixed',1),('synthetic_only',2),('synthetic_only',1)]:
        dst=tmp_path/(policy+str(extra));shutil.copytree(source,dst)
        p=a.AugmentationProfile(enabled=True,extra_count=extra,task_target=role,train_composition=policy,randomness_mode='fixed')
        assert a.augment_yolo_dataset_train_split(dst,p)[0]
        finalize_train_composition(dst,source,p,inventory);roots.append(dst)
    assert validate_composition_pair(roots[0],roots[1])['train_images']==2
    with pytest.raises(ValueError,match='samą końcową'):validate_composition_pair(roots[0],roots[2])


@pytest.mark.parametrize('role',['plate','char'])
def test_composition_protocol_preserves_parent_and_budget(tmp_path,monkeypatch,role):
    from auto_annotation_tool.training.mz_experiment_runtime import build_synthetic_pair_protocol,prepare_mz_experiment
    from auto_annotation_tool.training.experiment_protocol import source_only_recipe
    from auto_annotation_tool import validators
    source=fixture(tmp_path/'base',role);inventory=split_inventory(source);roots=[]
    for policy,extra in [('mixed',1),('synthetic_only',2)]:
        dst=tmp_path/policy;shutil.copytree(source,dst);a.ensure_yolo_dataset_yaml_points_to_root(dst)
        p=a.AugmentationProfile(enabled=True,extra_count=extra,task_target=role,train_composition=policy,randomness_mode='fixed')
        assert a.augment_yolo_dataset_train_split(dst,p)[0]
        finalize_train_composition(dst,source,p,inventory);roots.append(dst)
    checkpoint=tmp_path/'IDENTITY_ONLY_NOT_A_MODEL.pt';checkpoint.write_bytes(b'Identity test; never trained or loaded')
    monkeypatch.setattr(validators,'validate_model_file',lambda *args,**kw:(True,'identity only',{'task':'pose' if role=='plate' else 'detect'}))
    recipe=source_only_recipe(epochs=3,batch=1,imgsz=320,lr0=.001,device='cpu',step_budget=True)
    protocol=build_synthetic_pair_protocol(*roots,checkpoint,recipe,budget={'mode':'optimizer_steps','limit':3},
        experiment_id='IDENTITY_ONLY',comparison_kind='mixed_vs_synthetic',task_target=role)
    selection=prepare_mz_experiment(protocol,'B')
    assert selection.preflight['material_comparison']['train_images']==2
    assert selection.request['training_budget']=={'mode':'optimizer_steps','limit':3}
    assert selection.request['training_target']==role
    checkpoint.write_bytes(b'changed parent')
    with pytest.raises(ValueError,match='checkpoint'):prepare_mz_experiment(protocol,'B')
