"""Small authored fixtures, never historical GT or FINAL500. No inference."""
import copy
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from auto_annotation_tool.ranking.scene_classification import carry_z2,carry_training,read,bind_source_groups
from auto_annotation_tool.character_recognition.plate_generator import PlateGenerator
from auto_annotation_tool.rectification.plate_rectifier import PlateRectifier
from auto_annotation_tool.data_models import Detection,ImageAnnotation
from auto_annotation_tool.gui.z3_dataset_provenance import classify_plate_dataset_provenance
from auto_annotation_tool.training.dataset_splitter import DatasetSplitter
from auto_annotation_tool.training.model_provenance import build_training_dataset_snapshot,training_dataset_snapshots_match
from auto_annotation_tool.training.character_class_distribution import analyze_character_class_distribution,save_character_distribution_artifacts

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def test_native_sorter_z2_z3_z4_snapshot_chain(tmp_path,monkeypatch):
    import sys
    sorter=Path(__file__).resolve().parents[2]/'menadzer_obrazow'
    if not (sorter/'alpr_eval_sorter/session.py').is_file():pytest.skip('Integrated Sortownia checkout is not present')
    monkeypatch.syspath_prepend(str(sorter))
    from alpr_eval_sorter.session import SortingSession
    from auto_annotation_tool.gui import z3_goldpack_ui as gold
    from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile,augment_yolo_dataset_train_split
    sources=tmp_path/'source';sources.mkdir()
    authored_boxes={}
    # Primary technical fixtures simulate the declared origin categories. They
    # are not research photographs and no human review is claimed for them.
    for i in range(9):
        im=Image.new('RGB',(480,180),(20+i*9,40,70));d=ImageDraw.Draw(im)
        d.rectangle((30,55,440,135),fill=(255,255-i*7,255))
        boxes=[]
        for character,x in [('A',70),('1',90)]:
            box=d.textbbox((x,75),character);d.text((x,75),character,fill='black')
            boxes.append((character,box))
        p=sources/f'fixture_{i}.png';im.save(p);authored_boxes[sha(p)]=boxes
    s=SortingSession.scan(sources,tmp_path/'sorter',[],selection_mode='multilabel',material_purpose='training',
        material_origin='original',tags=['scena dzienna','rozmycie'])
    try:
        for i in range(9):
            s.go_to(i);s.toggle_selection()
            if i==0:s.toggle_tag('scena dzienna')
            if i in (0,1):s.set_group('technical-series')
        s.copy_labeled()
    finally:s.close()
    copied=sorted((tmp_path/'sorter/fotografie').glob('*.png'))
    z2=tmp_path/'z2';(z2/'images').mkdir(parents=True)
    for p in copied:shutil.copy2(p,z2/'images'/p.name)
    carry_z2(z2,list((z2/'images').glob('*.png')),[tmp_path/'sorter'])
    generator=PlateGenerator(tmp_path/'z3')
    for p in sorted((z2/'images').glob('*.png')):
        quad=[(30.,55.),(440.,55.),(440.,135.),(30.,135.)]
        det=Detection('plate',1.,(30,55,440,135),polygon=quad,attributes={
            'plate_annotation_id':'fixture-'+sha(p)[:12],
            'source_geometry_hash':hashlib.sha256(json.dumps(quad).encode()).hexdigest()})
        generated=generator.generate_from_annotations(p,ImageAnnotation(p.name,480,180,[det]),
            do_deskew=False,enhance_contrast=False,interpolation='linear',
            model_input_contract={'input_size':[320,320],'source':'technical-model-manifest'})
        assert len(generated)==1
    generator.save_metadata()
    from auto_annotation_tool.registry.az_registry import AZRegistry
    from auto_annotation_tool.registry.pz1_run_registry import register_pz1_preview_run
    from auto_annotation_tool.registry.az_package_export import export_pz2_az_package
    from auto_annotation_tool.registry.az_package_transport import load_az_package,append_az_package
    from auto_annotation_tool.registry.pz2_append_materializer import materialize_az_append_to_preview
    registry=AZRegistry.for_workspace(tmp_path/'az_workspace');registry.initialize()
    register_pz1_preview_run(registry,generator.output_dir,interpolation='linear')
    package_dir=tmp_path/'portable_az'
    export_pz2_az_package(registry,preview_dir=generator.output_dir,output_dir=package_dir)
    package=load_az_package(package_dir)
    assert len(package.crops)==9 and not package.invalid_items
    assert package.crops[0].sample_provenance['image_preparation']['profile']=='mz_rectified_v2'
    with registry.database.transaction() as con:
        con.execute('INSERT INTO projects(project_id,display_name) VALUES (?,?)',('TECHNICAL-TARGET','Technical fixture'))
    target=tmp_path/'portable_import';(target/'images').mkdir(parents=True);save(target/'metadata.json',{})
    appended=append_az_package(registry,package,target_project_id='TECHNICAL-TARGET',iteration_num=1,target_artifact_dir=target/'images')
    materialize_az_append_to_preview(registry,package,preview_dir=target,target_project_id='TECHNICAL-TARGET',iteration_num=1,append_result=appended)
    assert read(target/'scene_classification.json')['groups_by_sha256']
    target_rows=json.loads((target/'metadata.json').read_text('utf-8'))
    assert all(r['image_preparation']['profile']=='mz_rectified_v2' for r in target_rows.values())
    assert not any(r.get('gold_state',{}).get('approved') for r in target_rows.values())
    entries=[]
    for pid,data in generator.metadata.items():
        data=copy.deepcopy(data)
        data['characters']=[dict(character=c,bbox=[(box[0]-30)*255/410,(box[1]-55)*63/80,
                            (box[2]-30)*255/410,(box[3]-55)*63/80],confidence=1,method='authored_fixture')
                            for c,box in authored_boxes[data['source_file_sha256']]]
        entries.append(dict(pid=pid,img_src=generator.images_dir/(pid+'.jpg'),data=data,
            strategy_bucket='manual',source_bucket='local_manual',
            provenance=classify_plate_dataset_provenance(None,data,source_bucket='local_manual')))
    calls=[]
    h=SimpleNamespace(_step3_linear_mode=False,export_console=None,app=SimpleNamespace(update_status=lambda *a:None))
    h._get_selected_gold_export_strategy_buckets=lambda:{'manual'}
    h._get_selected_gold_export_source_buckets=lambda:{'local_manual'}
    h._format_selected_gold_export_strategy_labels=h._format_selected_gold_export_source_labels=lambda:'technical fixture'
    h._get_step3_yolo_export_readiness_snapshot=lambda **kw:dict(ok=True,selected_plate_count=9,selected_char_count=18,min_exportable_plate_count=1)
    h._get_gold_export_split_percentages=lambda:(70,15,15)
    h._set_console_text=lambda _w,text:calls.append(text)
    h._get_step3_datasets_root_dir=lambda:tmp_path/'z4_source'
    h._collect_gold_export_plate_candidates=lambda *a:(entries,{}, {}, {}, {})
    h._confirm_export_with_uncertain_layouts=lambda *a,**kw:True
    h._build_plate_layout_export_metadata=lambda *a,**kw:dict(plate_layout='single_row',plate_layout_label='1R')
    h._get_character_source_tag=lambda *a,**kw:'authored_fixture'
    h._atomic_write_json=lambda p,v:save(p,v)
    h._format_perfect_strategy_counts=lambda *a,**kw:'fixture'
    h._build_step3_export_summary=lambda **kw:kw
    h._write_step3_export_summary=lambda value:save(tmp_path/'export_summary.json',value)
    for name in ('_log','_set_button_emphasis','_show_pz3_operation_summary_modal','_update_step3_finish_button_state'):
        setattr(h,name,lambda *a,**kw:None)
    monkeypatch.setattr(gold,'CAMPAIGN',SimpleNamespace(get_active_project_name=lambda:None))
    gold.run_yolo_gold_export(h,char_class_alphabet='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ',
        gold_source_buckets=('local_manual',),gold_source_labels={'local_manual':'fixture'})
    candidates=list((tmp_path/'z4_source').glob('*/metadata_manifest.json'))
    assert len(candidates)==1,calls
    original=candidates[0].parent
    assert read(original/'scene_classification.json')['groups_by_sha256']
    base=tmp_path/'variant_A'
    ok,message,stats=DatasetSplitter(42).split_dataset(original,base,dict(train=.6,val=.2,test=.2))
    assert ok,message
    b=tmp_path/'variant_B';shutil.copytree(base,b)
    from auto_annotation_tool.training.dataset_augmentation import ensure_yolo_dataset_yaml_points_to_root
    ensure_yolo_dataset_yaml_points_to_root(b)
    # Native augmentation, only one additional training sample; algorithm unchanged.
    profile=AugmentationProfile(enabled=True,extra_count=1,brightness_limit=.08)
    result=augment_yolo_dataset_train_split(b,profile)
    assert result[0],result[1]
    distribution=analyze_character_class_distribution(b)
    row=next(row for row in distribution.classes if row.symbol=='A')
    assert row.origin_breakdown['train']['synthetic']['samples']==1
    assert row.origin_breakdown['train']['original']['samples']>0
    assert row.origin_breakdown['val']['synthetic']['occurrences']==0
    assert row.origin_breakdown['test']['synthetic']['occurrences']==0
    assert row.origin_breakdown['train']['synthetic']['source_photographs']==1
    merged=tmp_path/'merged'
    assert DatasetSplitter().merge_datasets([b],merged)[0]
    merged_distribution=analyze_character_class_distribution(merged)
    merged_a=next(r for r in merged_distribution.classes if r.symbol=='A')
    assert merged_a.origin_breakdown==row.origin_breakdown
    blocked=DatasetSplitter().split_dataset(b,tmp_path/'unsafe_resplit',dict(train=.6,val=.2,test=.2))
    assert not blocked[0] and 'syntetyki' in blocked[1]
    from auto_annotation_tool.training.mz_experiment_runtime import build_synthetic_pair_protocol,prepare_mz_experiment
    from auto_annotation_tool.training.experiment_protocol import source_only_recipe
    checkpoint=tmp_path/'identity_fixture_NOT_A_MODEL.pt';checkpoint.write_bytes(b'checkpoint identity test, never loaded')
    recipe=source_only_recipe(epochs=3,batch=1,imgsz=320,lr0=.001,device='cpu',step_budget=True)
    with monkeypatch.context() as m:
        from auto_annotation_tool import validators
        m.setattr(validators,'validate_model_file',lambda _p,**kw:(True,'Identity-only unit fixture',{'task':'detect'}))
        protocol=build_synthetic_pair_protocol(base,b,checkpoint,recipe,budget=dict(mode='optimizer_steps',limit=3),experiment_id='TECHNICAL_IDENTITY_ONLY')
    selection=prepare_mz_experiment(protocol,'B')
    assert selection.request['lineage_mode']=='fine_tune'
    assert selection.request['base_model']==str(checkpoint.resolve())
    assert selection.request['training_budget']=={'mode':'optimizer_steps','limit':3}
    assert selection.preflight['original_train_samples']==stats['train']
    # A parent change or holdout modification cannot yield a valid protocol.
    checkpoint.write_bytes(b'changed identity fixture')
    with pytest.raises(ValueError,match='checkpoint'):prepare_mz_experiment(protocol,'A')
    frozen=build_training_dataset_snapshot(b,target='char')
    original_frozen=copy.deepcopy(frozen)
    assert frozen['scene_classification']['groups_by_sha256']
    scene=next(iter(frozen['scene_classification']['tags_by_sha256']))
    altered=read(b/'scene_classification.json');altered['tag_catalog'].append('changed')
    altered['tags_by_sha256'][scene]=['changed'];altered['classification_by_sha256'][scene]='REVIEWED'
    save(b/'scene_classification.json',altered)
    assert not training_dataset_snapshots_match(frozen,build_training_dataset_snapshot(b,target='char'))[0]
    assert frozen==original_frozen
    save(b/'scene_classification.json',frozen['scene_classification'])
    from auto_annotation_tool.training.model_provenance import build_model_training_provenance
    from auto_annotation_tool.training.training_history import TrainingRun
    run=TrainingRun('technical-documentation','No training performed','2026-12-02',training_target='char',base_model='',
        dataset_path=str(b),training_dataset_snapshot=frozen)
    documentation=build_model_training_provenance(run,target='char')
    assert documentation['dataset']['scene_classification']==frozen['scene_classification']
    from auto_annotation_tool.training.source_inventory import inventory_for_export,strip_embedded_inventory,write_inventory,validate_archive_inventory
    import zipfile
    metadata_only=tmp_path/'model_metadata_only';metadata_only.mkdir()
    inventory=inventory_for_export({'training':documentation},role='character')
    compact=strip_embedded_inventory({'training':documentation})
    manifest={'role':'character',**compact,'training_source_inventory':write_inventory(metadata_only,inventory)}
    reference=manifest['training']['dataset']['scene_classification_reference']
    assert inventory['scene_classifications'][reference['key']]==frozen['scene_classification']
    save(metadata_only/'metadata_fragment_NOT_A_MODEL.json',manifest)
    with zipfile.ZipFile(metadata_only/'metadata_only.zip','w') as archive:
        archive.write(metadata_only/'training_source_hashes.json','training_source_hashes.json')
    with zipfile.ZipFile(metadata_only/'metadata_only.zip') as archive:validate_archive_inventory(archive,manifest)
    legacy=build_model_training_provenance(dict(id='legacy',dataset_path=str(b),training_target='char'),target='char')
    assert 'scene_classification' not in legacy['dataset']
    assert legacy['dataset']['scene_classification_at_training']=='NOT_RECORDED'
    save(tmp_path/'model_documentation_preview_NOT_A_TRAINED_MODEL.json',dict(provenance=documentation,training_performed=False))
    save_character_distribution_artifacts(distribution,tmp_path/'class_report',prefix='representation')
    save(tmp_path/'acceptance_paths.json',dict(A=str(base),B=str(b),z2=str(z2),z3=str(generator.output_dir),
        scope='authored technical fixtures, no trained model or human research acceptance'))


def test_crop_actual_fallback_and_mobile_geometry(tmp_path):
    p=tmp_path/'source.png';im=np.zeros((160,450,3),np.uint8)
    im[30:130,20:430]=(80,160,240);cv2.imwrite(str(p),im)
    det=Detection('plate',1.,(20,30,430,130),attributes={'plate_annotation_id':'fixture','source_geometry_hash':'a'*64})
    g=PlateGenerator(tmp_path/'bbox')
    assert not g.generate_from_annotations(p,ImageAnnotation(p.name,450,160,[det]),do_deskew=False,enhance_contrast=False)
    assert not g.metadata and g.failures[0]['rectification_status']=='REJECTED'
    assert not g.failures[0]['bbox_fallback']
    mobile=PlateGenerator(tmp_path/'mobile')
    det.polygon=[(20,30),(430,30),(420,125),(25,130)]
    result=mobile.generate_from_annotations(p,ImageAnnotation(p.name,450,160,[det]),do_deskew=False,enhance_contrast=False,
        model_input_contract={'input_size':[320,320],'source':'technical-model-manifest'})
    assert result
    meta=next(iter(mobile.metadata.values()));trace=meta['image_preparation']
    q=PlateRectifier.android_order_quad_points(det.polygon)
    matrix=cv2.getPerspectiveTransform(q,np.float32([[0,0],[255,0],[255,63],[0,63]]))
    expected=cv2.warpPerspective(im,matrix,(256,64),flags=cv2.INTER_LINEAR)
    actual=cv2.imread(str(result[0][0]))
    assert actual.shape==expected.shape==(64,256,3)
    assert np.abs(actual.astype(float)-expected).mean()<3 # documented JPEG difference
    assert trace['rectification_applied'] and not trace['bbox_fallback']
    assert trace['model_letterbox_expected']['padding_xy']==[0,120]
    from ultralytics.data.augment import LetterBox
    tensor_image=LetterBox(new_shape=(320,320),auto=False,scaleup=True)(image=actual)
    tensor=cv2.cvtColor(tensor_image,cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    assert tensor.shape==(320,320,3)
    assert np.all(tensor_image[:120]==114) and np.all(tensor_image[200:]==114)
    assert np.max(np.abs(tensor[160,160]-np.array([240,160,80])/255.))<.02


def test_unknown_origin_is_not_counted_as_original_or_known_photo(tmp_path):
    (tmp_path/'labels/train').mkdir(parents=True)
    (tmp_path/'labels/train/untracked.txt').write_text('26 .5 .5 .1 .4\n')
    (tmp_path/'data.yaml').write_text('names: '+str(list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'))+'\n')
    distribution=analyze_character_class_distribution(tmp_path)
    row=next(r for r in distribution.classes if r.symbol=='Q')
    assert row.origin_breakdown['train']['original']['occurrences']==0
    assert row.origin_breakdown['train']['synthetic']['occurrences']==0
    assert row.origin_breakdown['train']['unknown']==dict(occurrences=1,samples=1,source_photographs=None,
        known_source_photographs=0,unknown_source_samples=1)


def test_connected_dataset_session_groups_and_split_conflict():
    from auto_annotation_tool.dataset_split_assignment import build_group_assignment
    items=[dict(pid=str(i),image_path=f'images/{i}.jpg',label_path=f'labels/{i}.txt',
        provenance=dict(source_image_id='img-sha256-'+str(i)*64)) for i in range(1,5)]
    items[0].update(dataset_group='vehicle-A',session_group='series')
    items[1].update(dataset_group='vehicle-B',session_group='series')
    manifest=dict(items=items)
    assignment=build_group_assignment(manifest,source_dataset_id='fixture',source_manifest_sha256='f'*64,
        ratios=dict(train=.5,val=.25,test=.25),seed=42)
    first={r['source_item_id']:r for r in assignment['items']}
    assert first['1']['group_id']==first['2']['group_id'] and first['1']['split']==first['2']['split']
    items[0]['split']='train';items[1]['split']='val'
    with pytest.raises(ValueError,match='sprzeczne'):
        build_group_assignment(manifest,source_dataset_id='fixture',source_manifest_sha256='f'*64,
            ratios=dict(train=.5,val=.25,test=.25),seed=42)


@pytest.mark.parametrize('batches_in_epoch',[2,3])
def test_safe_recipe_actual_parameters_and_native_step_hook(batches_in_epoch):
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    from auto_annotation_tool.training.training_history import TrainingRun
    from auto_annotation_tool.training.experiment_protocol import install_training_budget,finish_training_budget
    import torch
    run=TrainingRun('fixture','fixture','now',training_target='char')
    trainer=YOLOPoseTrainer.__new__(YOLOPoseTrainer)
    args=trainer._build_train_args(run,'data',2,1,320,'cpu',.001)
    assert args['fliplr']==args['flipud']==0 and args['imgsz']==320
    param=torch.nn.Parameter(torch.tensor([1.]));optimizer=torch.optim.SGD([param],lr=.1)
    callbacks={};runtime=SimpleNamespace(optimizer=optimizer,stop=False,epoch=0,train_loader=list(range(batches_in_epoch)),
        preprocess_batch=lambda b:b,add_callback=lambda name,fn:callbacks.setdefault(name,[]).append(fn))
    snapshot={};install_training_budget(runtime,dict(mode='optimizer_steps',limit=2),snapshot)
    for fn in callbacks['on_train_epoch_start']:fn(runtime)
    for _ in range(3):
        runtime.preprocess_batch({'img':torch.zeros(1,3,4,4)});param.grad=torch.ones_like(param);optimizer.step()
        for fn in callbacks['on_train_batch_end']:fn(runtime)
        if runtime.stop:break
    for fn in callbacks['on_fit_epoch_end']:fn(runtime)
    for fn in callbacks['on_fit_epoch_end']:fn(runtime) # native final_eval callback
    finish_training_budget(snapshot)
    assert snapshot['optimizer_steps']==2 and snapshot['image_presentations']==2
    assert snapshot['epochs_completed_full']==int(batches_in_epoch==2)
    assert snapshot['partial_final_epoch']==(batches_in_epoch==3) and snapshot['budget_reached']
