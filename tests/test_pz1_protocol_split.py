"""Tiny real-engine protocol runs, ancestry and evaluation admission."""
from dataclasses import replace
from pathlib import Path
import copy
import pytest

from test_pz1_procedural_stage3b2a import config,real_fixture,digests
from auto_annotation_tool.training import pz1_protocol as q,pz1_procedural_plan as p,pz1_unified_plan as u
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile
from auto_annotation_tool.synthetic_plates import batch as b
from auto_annotation_tool.training.source_inventory import build_source_inventory,validate_inventory
from auto_annotation_tool.registry.source_purpose import require_inventory_allowed


def synthetic_plan(*,evaluation=None,bound=None,count=2):
    cfg=config();cfg['entries'][0]['count']=count
    bound=bound or q.synthetic_binding(cfg['context'],'fixture-experiment')
    return u.create_plan(p.create_plan(cfg,bound),bound,
        AugmentationProfile(task_target='char',extra_count=0).normalized(),protocol=q.SYNTHETIC,
        evaluation=evaluation or dict(val=cfg,test=cfg))


def test_synthetic_complete_revision_and_tamper(tmp_path):
    plan=synthetic_plan();dest=tmp_path/'first';workspace=tmp_path/'workspace'
    result=p.execute_plan(None,plan,tmp_path/'parts',dest,workspace=workspace)
    assert result['counts']==dict(train=2,val=2,test=2,total=6)
    first=q.read_experiment(dest);before=digests(dest)
    changed_train=synthetic_plan(count=1,bound=plan['binding'],evaluation={r:plan['evaluation'][r] for r in ('val','test')})
    with pytest.raises(ValueError,match='zamrożona'):
        p.execute_plan(None,changed_train,tmp_path/'parts',tmp_path/'wrong_revision',workspace=workspace)
    inv=build_source_inventory(dest,role='char')
    validate_inventory(inv,role='character');require_inventory_allowed(inv,workspace=workspace)
    assert inv['schema'].endswith('.v2') and not inv['source_scene_hashes']
    assert {tuple(row['splits']) for row in inv['procedural_root_hashes']}=={('train',),('val',),('test',)}
    revision=synthetic_plan(evaluation={'reuse_from':str(dest)},count=1,bound=plan['binding'])
    newer=tmp_path/'revision'
    p.execute_plan(None,revision,tmp_path/'parts',newer,workspace=workspace)
    revised=q.read_experiment(newer)
    assert revised['counts']==dict(train=3,val=2,test=2)
    assert first['evaluation_files']==revised['evaluation_files'] and digests(dest)==before
    changed=copy.deepcopy(inv)
    next(row for row in changed['procedural_root_hashes'] if row['splits']==['val'])['splits']=['train']
    with pytest.raises(ValueError):validate_inventory(changed,role='character')
    eval_image=newer/revised['evaluation_files'][0]['image_path']
    eval_image.write_bytes(eval_image.read_bytes()+b'changed')
    with pytest.raises(ValueError):q.read_experiment(newer)


def test_b_procedural_only_without_real_train(tmp_path):
    source=real_fixture(tmp_path/'real')
    metadata=b.read(source/'metadata_manifest.json')
    for row in list(metadata['items']):
        if row['split']=='train':
            for key in ('image_path','label_path'):(source/row[key]).unlink()
            metadata['items'].remove(row)
    b.atomic(source/'metadata_manifest.json',b.json_bytes(metadata));before=digests(source)
    bound=p.binding(source,config()['context'])
    plan=u.create_plan(p.create_plan(config(),bound),bound,
        AugmentationProfile(task_target='char',extra_count=0).normalized(),protocol=q.SYNTHETIC_TRAIN)
    out=tmp_path/'out'
    result=p.execute_plan(source,plan,tmp_path/'parts',out,workspace=tmp_path/'workspace')
    assert result['counts']==dict(train=2,val=1,test=1,total=4)
    assert result['unified_pz1']['counts']['originals_in_train']==0 and digests(source)==before


def test_default_procedural_holdout_stays_blocked(tmp_path):
    result=b.generate_batch(tmp_path,'legacy',config());root=Path(result['path'])
    metadata=b.read(root/'metadata_manifest.json');metadata['items'][0]['split']='val'
    b.atomic(root/'metadata_manifest.json',b.json_bytes(metadata))
    with pytest.raises(ValueError):b.verify_dataset(root)


def test_c_campaign_and_shared_number_blocked(tmp_path):
    with pytest.raises(ValueError):q.synthetic_binding({'project':'campaign','iteration':1})
    plan=synthetic_plan();allocation=q.make_allocation(plan)
    changed=copy.deepcopy(allocation)
    changed['jobs'][2]['numbers'][0]=copy.deepcopy(changed['jobs'][0]['numbers'][0])
    job=changed['jobs'][2];job['job_id']=p.fingerprint({k:v for k,v in job.items() if k!='job_id'})
    changed=q.sealed({k:v for k,v in changed.items() if k!='sha256'})
    with pytest.raises(ValueError,match='Wspólny numer'):q.validate_allocation(changed)


def test_known_real_derivatives_remain_train_across_protocol_revisions(tmp_path):
    source=real_fixture(tmp_path/'base');workspace=tmp_path/'workspace'
    profile=AugmentationProfile(task_target='char',extra_count=1,enabled=True,brightness_limit=.1).normalized()
    def run(base,name,protocol,real_budget):
        bound=p.binding(base,config()['context'])
        cfg=config();cfg['seed']={'first':55,'second':56,'third':57}[name]
        plan=u.create_plan(p.create_plan(cfg,bound),bound,replace(profile,extra_count=real_budget),protocol=protocol)
        return p.execute_plan(base,plan,tmp_path/'parts',tmp_path/name,workspace=workspace)
    first=run(source,'first',q.REAL_MIXED,1)
    original=Path(first['dataset_path']);snapshot=digests(original)
    q.verify_real_evaluation(original,workspace=workspace)
    second=run(original,'second',q.REAL_MIXED,1)
    assert second['counts']['train']==7  # one original, two real augmentations, four procedural
    third=run(Path(second['dataset_path']),'third',q.SYNTHETIC_TRAIN,0)
    assert third['counts']['train']==8  # retain six synthetics, add two; exclude original
    assert third['unified_pz1']['counts']['originals_in_train']==0
    assert digests(original)==snapshot
    q.verify_real_evaluation(third['dataset_path'],workspace=workspace)


def test_unknown_derivative_and_real_eval_augmentation_blocked(tmp_path):
    source=real_fixture(tmp_path/'real');meta=b.read(source/'metadata_manifest.json')
    meta['items'][0]['material_origin']='synthetic'
    b.atomic(source/'metadata_manifest.json',b.json_bytes(meta))
    with pytest.raises(ValueError,match='rodowód'):q.verify_real_evaluation(source,workspace=tmp_path/'workspace')
    meta['items'][0]['material_origin']='original';meta['items'][1]['material_origin']='synthetic'
    b.atomic(source/'metadata_manifest.json',b.json_bytes(meta))
    with pytest.raises(ValueError,match='VAL/TEST'):q.verify_real_evaluation(source,workspace=tmp_path/'workspace')


def test_unsplit_known_derivatives_follow_original_groups(tmp_path,monkeypatch):
    import cv2,numpy as np,yaml,hashlib
    from auto_annotation_tool.config import CONFIG
    from auto_annotation_tool.synthetic_plates.grammar import ALPHABET
    from auto_annotation_tool.training.dataset_splitter import DatasetSplitter
    monkeypatch.setattr(CONFIG,'WORKSPACE_DIR',tmp_path/'workspace')
    source=tmp_path/'unsplit';rows=[];generated=[]
    (source/'images').mkdir(parents=True);(source/'labels').mkdir()
    for i in range(6):
        identity='img-sha256-'+hashlib.sha256(f'isolated source {i}'.encode()).hexdigest()
        original=None
        for variant in (0,1):
            stem=f'group_{i}_{variant}';image=source/'images'/(stem+'.png');label=source/'labels'/(stem+'.txt')
            raster=np.full((64,256,3),40+i*20,np.uint8);raster[5,5]=variant*100
            cv2.imwrite(str(image),raster);label.write_text('10 0.1 0.3 0.05 0.2\n',encoding='utf-8')
            row=dict(pid=stem,image_path=image.relative_to(source).as_posix(),label_path=label.relative_to(source).as_posix(),
                image_sha256=b.sha(image),label_sha256=b.sha(label),source_image_id=identity,
                provenance=dict(source_image_id=identity),material_origin='synthetic' if variant else 'original')
            rows.append(row)
            if not variant:original=row
            else:generated.append(dict(image=row['image_path'],label=row['label_path'],source_image=original['image_path'],
                source_label=original['label_path'],source_image_sha256=original['image_sha256'],source_label_sha256=original['label_sha256'],
                output_image_sha256=row['image_sha256'],output_label_sha256=row['label_sha256']))
    b.atomic(source/'metadata_manifest.json',b.json_bytes(dict(dataset_type='char_yolo_detect',items=rows)))
    b.atomic(source/'augmentation_manifest.json',b.json_bytes(dict(generated_files=generated)))
    (source/'data.yaml').write_text(yaml.safe_dump(dict(train='images',val='images',test='images',nc=36,names=list(ALPHABET))),encoding='utf-8')
    before=digests(source);out=tmp_path/'split'
    ok,message,stats=DatasetSplitter(42).split_dataset(source,out,dict(train=.6,val=.2,test=.2),allow_known_derivatives=True)
    assert ok,message
    assignment=b.read(out/'split_assignment_manifest.json')
    assert assignment['excluded_derivatives'] and assignment['derivative_policy']=='verified_original_groups_train_only_v1'
    assert all(r['split']=='train' for r in b.read(out/'metadata_manifest.json')['items'] if r['material_origin']=='synthetic')
    assert q.verify_real_evaluation(out,workspace=tmp_path/'workspace')['counts']['total']==stats['total']
    assert before==digests(source)


def test_c_resume_reuses_journal_without_repeating_accepted_bases(tmp_path,monkeypatch):
    plan=synthetic_plan();generate=b.generate_batch;render=b.render_clean;calls=[];interrupted=False
    def render_count(*args,**kwargs):
        calls.append(args[0]);return render(*args,**kwargs)
    def interrupt_train(parent,name,config,**kwargs):
        nonlocal interrupted
        progress=kwargs.get('progress')
        def step(row):
            nonlocal interrupted
            if name=='TRAIN' and not interrupted:
                interrupted=True;raise InterruptedError('isolated interruption after committed request')
            if progress:progress(row)
        return generate(parent,name,config,**dict(kwargs,progress=step))
    monkeypatch.setattr(b,'render_clean',render_count);monkeypatch.setattr(b,'generate_batch',interrupt_train)
    with pytest.raises(InterruptedError):p.execute_plan(None,plan,tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    assert not (tmp_path/'out').exists()
    result=p.execute_plan(None,plan,tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    assert result['counts']['total']==6 and len(calls)==6 and len(set(calls))==6
    assert q.read_experiment(tmp_path/'out')['state']=='complete'


def test_number_space_exhaustion_is_bounded(monkeypatch):
    from auto_annotation_tool.synthetic_plates import grammar as g
    fixed=g.validate('WI12345','ordinary');calls=[]
    def one(*args,**kwargs):calls.append(1);return fixed
    monkeypatch.setattr(g,'generate_number',one)
    with pytest.raises(ValueError,match='limit'):q.make_allocation(synthetic_plan(count=1))
    assert len(calls)==25  # VAL reserves the number, TEST exhausts the existing 24-candidate limit.


def test_context_change_blocks_atomic_publication(tmp_path):
    plan=synthetic_plan(count=1)
    def guard():
        if any(tmp_path.glob('.out.*.pending')):raise ValueError('context changed')
    with pytest.raises(ValueError,match='context changed'):
        p.execute_plan(None,plan,tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace',guard=guard)
    assert not (tmp_path/'out').exists()


def test_c_reserved_evaluation_cannot_be_replaced_and_q_stays_unreachable(tmp_path):
    plan=synthetic_plan(count=1)
    plan=u.create_plan(plan['procedural'],plan['binding'],plan['real_profile'],{'Q':1},protocol=q.SYNTHETIC,evaluation=plan['evaluation'])
    result=p.execute_plan(None,plan,tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    assert result['unified_pz1']['unmet_goals']=={'Q':1}
    assert result['unified_pz1']['goal_status']=='TARGET_NOT_REACHED'
    inv=build_source_inventory(tmp_path/'out',role='char')
    forged=copy.deepcopy(inv);forged['schema']='alpr.training_source_hashes.v1';forged.pop('synthetic_experiment')
    with pytest.raises(ValueError):validate_inventory(forged,role='character')
    evaluation=copy.deepcopy(plan['evaluation']);evaluation['val']['seed']+=1
    changed=u.create_plan(plan['procedural'],plan['binding'],plan['real_profile'],protocol=q.SYNTHETIC,evaluation=evaluation)
    with pytest.raises(ValueError,match='rezerwację'):
        p.execute_plan(None,changed,tmp_path/'parts',tmp_path/'wrong',workspace=tmp_path/'workspace')
    assert not (tmp_path/'wrong').exists()


def test_empty_qualified_evaluation_never_publishes(tmp_path):
    plan=synthetic_plan(count=1);evaluation=copy.deepcopy(plan['evaluation'])
    evaluation['val']['qualification_policy']['thresholds']['min_width']=1000
    plan=u.create_plan(plan['procedural'],plan['binding'],plan['real_profile'],protocol=q.SYNTHETIC,evaluation=evaluation)
    with pytest.raises(ValueError,match='kwalifikowana'):
        p.execute_plan(None,plan,tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    assert not (tmp_path/'out').exists()
    summaries=list((tmp_path/'parts').rglob('qualification_summary.json'))
    assert summaries
    account=b.read(summaries[0])['summary']['qualification_accounting']
    assert account['accepted_outputs']==0 and account['rejected_requests']==1 and account['unprocessed_requests']==0


def test_synthetic_train_histogram_excludes_originals_and_never_reads_evaluation(tmp_path,monkeypatch):
    from auto_annotation_tool.training.character_class_distribution import analyze_synthetic_train_population
    source=real_fixture(tmp_path/'base')
    read_text=Path.read_text
    def guarded(path,*args,**kwargs):
        if path.suffix=='.txt' and path.parent.name in ('val','test'):pytest.fail('Evaluation cannot feed TRAIN goals')
        return read_text(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',guarded)
    result=analyze_synthetic_train_population(source)
    assert sum(row.train_count for row in result.classes)==0
    assert result.summary['available_real_parent_histogram']['A']==1
    assert all(row['val_count'] is None and row['test_count'] is None for row in result.csv_rows())
    assert analyze_synthetic_train_population().summary['total_labels']==0


def test_c_effect_variants_keep_one_group_and_inventory_exports(tmp_path):
    import zipfile
    from auto_annotation_tool.training.source_inventory import write_inventory,validate_archive_inventory
    cfg=config();cfg['entries'][0]['count']=1;cfg.update(clean_percent=0,variants=2)
    cfg['effects']['brightness_limit']=.12;cfg['effects']['contrast_limit']=.1
    bound=q.synthetic_binding(cfg['context'],'variant-experiment')
    plan=u.create_plan(p.create_plan(cfg,bound),bound,AugmentationProfile(task_target='char',extra_count=0).normalized(),
        protocol=q.SYNTHETIC,evaluation={'val':cfg,'test':cfg})
    out=tmp_path/'out';p.execute_plan(None,plan,tmp_path/'parts',out,workspace=tmp_path/'workspace')
    receipt=q.read_experiment(out)
    assert receipt['counts']==dict(train=2,val=2,test=2)
    assert all(value['accepted_base_groups']==1 and value['effect_variants']==2 for value in receipt['population_stats'].values())
    inventory=build_source_inventory(out,role='char',dataset_id='test-dataset')
    ref=write_inventory(out,inventory)
    archive_path=tmp_path/'inventory.zip'
    with zipfile.ZipFile(archive_path,'w') as archive:archive.write(out/'training_source_hashes.json','training_source_hashes.json')
    with zipfile.ZipFile(archive_path) as archive:
        validate_archive_inventory(archive,{'role':'character','training_source_inventory':ref,'training':{'dataset_id':'test-dataset'}})
    aug=b.read(out/'augmentation_manifest.json');metadata=b.read(out/'metadata_manifest.json')
    parent=next(r for r in metadata['items'] if r.get('reference_only') and r['split']=='test')
    child=next(r for r in aug['generated_files'] if r['image'].startswith('images/train/'))
    child['source_image']=parent['image_path'];child['source_label']=parent['label_path']
    child['source_image_sha256']=parent['image_sha256'];child['source_label_sha256']=parent['label_sha256']
    b.atomic(out/'augmentation_manifest.json',b.json_bytes(aug))
    receipt['augmentation_sha256']=b.sha(out/'augmentation_manifest.json')
    receipt=q.sealed({k:v for k,v in receipt.items() if k!='sha256'})
    b.atomic(out/q.EXPERIMENT_FILE,b.json_bytes(receipt))
    with pytest.raises(ValueError,match='rodzica'):q.read_experiment(out)
