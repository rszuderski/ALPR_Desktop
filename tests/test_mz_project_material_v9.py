"""Synthetic project fixtures: no research/TEST images are read by these tests."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json, sqlite3

import pytest
from PIL import Image

from auto_annotation_tool.training import mz_project_material as m
from auto_annotation_tool.registry.az_revision_store import canonicalize_az_payload,compute_az_payload_sha256
from auto_annotation_tool.synthetic_plates.batch import sha
from auto_annotation_tool.synthetic_plates.grammar import canonical_hash,ALPHABET
from auto_annotation_tool.training.dynamic_mz_data import save,sealed


@pytest.fixture
def project_fixture(tmp_path,monkeypatch):
    workspace=tmp_path/'workspace';(workspace/'_registry').mkdir(parents=True)
    db=sqlite3.connect(workspace/'_registry/alpr_registry.sqlite3')
    db.executescript('''
        CREATE TABLE projects(project_id,campaign_key,folder_name);
        CREATE TABLE project_crop_members(project_id,crop_id);
        CREATE TABLE iteration_crop_members(project_id,crop_id,iteration_num);
        CREATE TABLE project_crop_az(project_id,crop_id,az_revision_id,effective_status);
        CREATE TABLE source_images(source_image_id,canonical_sha256);
        CREATE TABLE plate_crops(crop_id,source_image_id,source_annotation_id,identity_sha256);
        CREATE TABLE az_revisions(az_revision_id,payload_sha256,payload_json,source_kind,source_status,trust_state,origin_project_id,origin_iteration,created_at);
        CREATE TABLE crop_artifacts(crop_id,artifact_id,is_primary);
        CREATE TABLE image_artifacts(artifact_id,relative_path,external_path,sha256);
    ''')
    states={};contexts={};metas={};manifests={}
    for name in ('large','small'):
        identity='project-'+name;root=workspace/'9_projects'/name
        metadata=root/'3_cropped_characters/project_resources/metadata.json'
        save(metadata,{})
        state=dict(folder_name=name,current_iteration=1,current_step=3,step3_status='needs_rework',step3_substep=2)
        states[name]=state
        save(root/'_campaign_state/project.json',dict(name=name,project=dict(step3_preview_dir=str(metadata.parent))))
        manifest=dict(selected_images=[],source_assignment_committed=True)
        save(root/'_campaign_state/ingest/iter_001_manifest.json',manifest)
        db.execute('INSERT INTO projects VALUES(?,?,?)',(identity,name,name))
        contexts[name]=dict(workspace=str(workspace),root=str(root),project_id=identity,name=name,iteration=1)
        metas[name]={};manifests[name]=manifest
    save(workspace/'campaigns_registry.json',dict(active_project='small',projects=states))
    blocked=dict(train=set(),val=set())
    from auto_annotation_tool.registry.source_purpose import SourcePurposeStore
    monkeypatch.setattr(SourcePurposeStore,'blocked',lambda self:blocked)
    def add(key,*,name='large',source=None,object_id=None,role='train',group='group-train',status='approved',origin='original',complete='full',human=False):
        context=contexts[name];source=source or key;source_sha=canonical_hash(source)
        crop_identity=canonical_hash('crop-'+key);az='az-'+key
        chars=[dict(character='A',bbox=[10,4,30,16])]
        data=dict(crop_id=key,az_reuse=dict(az_revision_id=az),material_origin=origin,ground_truth_text='A',
            ground_truth_completeness=complete,ground_truth_source='manual_z3',plate_image_width=100,plate_image_height=20,
            characters=chars,source_annotation_id=object_id or key,gold_state=dict(approved=human),review_state=dict(human_edited=human))
        if complete=='partial':data['ground_truth_original_reference']='*A*'
        path=Path(context['root'])/'3_cropped_characters/project_resources/images'/f'{key}.png'
        path.parent.mkdir(parents=True,exist_ok=True)
        # Differing rasters avoid accidental hash collision in unrelated sources.
        Image.new('RGB',(100,20),(len(metas[name])+1,30,70)).save(path)
        payload=canonicalize_az_payload(dict(crop_identity_sha256=crop_identity,characters=[dict(character='A',bbox=[.1,.2,.3,.8],row=1)],layout=dict(kind='1R',confirmed=True)))
        db.execute('INSERT INTO source_images VALUES(?,?)',(source,source_sha)) if db.execute('SELECT 1 FROM source_images WHERE source_image_id=?',(source,)).fetchone() is None else None
        db.execute('INSERT INTO plate_crops VALUES(?,?,?,?)',(key,source,object_id or key,crop_identity))
        db.execute('INSERT INTO project_crop_members VALUES(?,?)',(context['project_id'],key))
        db.execute('INSERT INTO iteration_crop_members VALUES(?,?,1)',(context['project_id'],key))
        db.execute('INSERT INTO project_crop_az VALUES(?,?,?,?)',(context['project_id'],key,az,status))
        db.execute('INSERT INTO az_revisions VALUES(?,?,?,?,?,?,?,?,?)',(az,compute_az_payload_sha256(payload),json.dumps(payload),'manual','approved','trusted',context['project_id'],1,'fixture'))
        db.execute('INSERT INTO crop_artifacts VALUES(?,?,1)',(key,key))
        db.execute('INSERT INTO image_artifacts VALUES(?,?,?,?)',(key,str(path.relative_to(workspace)),None,sha(path)))
        metas[name][key]=data
        row=dict(content_sha256=source_sha,source_identity_sha256=source_sha,assigned_split=role,dataset_group=group)
        if not any(r['content_sha256']==source_sha for r in manifests[name]['selected_images']):manifests[name]['selected_images'].append(row)
        db.commit();save(Path(context['root'])/'3_cropped_characters/project_resources/metadata.json',metas[name])
        save(Path(context['root'])/'_campaign_state/ingest/iter_001_manifest.json',manifests[name])
        return path,source_sha
    yield SimpleNamespace(workspace=workspace,contexts=contexts,add=add,blocked=blocked,db=db)
    db.close()


def test_native_qualification_keeps_two_objects_and_prefers_reviewed_representation(project_fixture):
    f=project_fixture
    f.add('external',source='one-photo',object_id='plate1',status='accepted_external_reference')
    f.add('reviewed',source='one-photo',object_id='plate1',human=True)
    f.add('second-plate',source='one-photo',object_id='plate2')
    f.add('val',role='val',group='group-val')
    report,entries=m.qualify(m.project(f.workspace,name='large'))
    assert {e['record']['crop_id'] for e in entries}=={'reviewed','second-plate','val'}
    assert report['primary_reasons']==dict(qualified=3,duplicate_active_representation=1)
    assert len({e['record']['source_sha256'] for e in entries if e['record']['split']=='train'})==1


def test_project_rejection_reasons_and_test_block_before_raster_or_hash(project_fixture,monkeypatch):
    f=project_fixture
    forbidden,token=f.add('held-out',role='test',group='test')
    f.add('nogroup',group=None)
    f.add('partial',complete='partial')
    f.add('effect',origin='augmentation')
    f.add('cross-train',group='cross',role='train')
    f.add('cross-val',group='cross',role='val')
    f.add('allowed-val',group='allowed-val',role='val')
    f.blocked['train'].add(canonical_hash('allowed-val'))
    original=m.sha;open_image=Image.open
    def guarded_hash(path):
        assert Path(path)!=forbidden
        return original(path)
    def guarded_open(path,*args,**kwargs):
        assert Path(path)!=forbidden
        return open_image(path,*args,**kwargs)
    monkeypatch.setattr(m,'sha',guarded_hash);monkeypatch.setattr(Image,'open',guarded_open)
    report,entries=m.qualify(m.project(f.workspace,name='large'))
    assert report['primary_reasons']==dict(protected_test=1,unverified_source_group=1,partial_or_ambiguous_transcription=1,non_original=1,cross_split_relation=2,qualified=1)
    assert report['counts']==dict(train=0,val=1) and len(entries)==1
    assert sum(report['primary_reasons'].values())==7


def test_binding_is_project_and_revision_specific_and_corrupt_manifest_is_not_current(project_fixture,tmp_path):
    f=project_fixture;f.add('current')
    context=m.project(f.workspace,name='large');report,entries=m.qualify(context)
    root=Path(context['root'])/'4_training_datasets/current'
    save(root/'metadata_manifest.json',dict(mz_project_binding=report['binding'],plate_count=1))
    assert m.dataset_status(root,f.workspace,project_id=context['project_id'])['current']
    assert not m.dataset_status(root,f.workspace,project_id='project-small')['current']
    f.add('new-revision')
    assert not m.dataset_status(root,f.workspace,project_id=context['project_id'])['current']
    assert 'AZ: 2' in m.source_notice(f.workspace,'large')
    (root/'metadata_manifest.json').write_text('{broken')
    assert not m.dataset_status(root,f.workspace)['current']


def test_current_working_dataset_is_selectable_but_training_remains_blocked(project_fixture,monkeypatch):
    from auto_annotation_tool.gui.z4_dataset_readiness import get_training_dataset_readiness
    from auto_annotation_tool.config import CONFIG
    f=project_fixture;f.add('current');report,_=m.qualify(m.project(f.workspace,name='large'))
    root=Path(report['context']['root'])/'4_training_datasets/current'
    save(root/'metadata_manifest.json',dict(mz_project_binding=report['binding']))
    monkeypatch.setattr(CONFIG,'WORKSPACE_DIR',f.workspace)
    state=get_training_dataset_readiness(root,target='char')
    assert not state['ok'] and state['selectable_working_copy'] and 'roboczy' in state['message']


def test_current_iteration_excludes_old_membership(project_fixture):
    f=project_fixture;f.add('current');f.add('older')
    f.db.execute("UPDATE iteration_crop_members SET iteration_num=2 WHERE crop_id='older'");f.db.commit()
    context=m.project(f.workspace,name='large');report,entries=m.qualify(context)
    assert report['registered_crops']==1 and [e['record']['crop_id'] for e in entries]==['current']
    assert 'AZ: 1' in m.source_notice(f.workspace,'large')


def test_project_catalog_uses_identity_before_date_and_free_mode_survives(project_fixture,monkeypatch):
    from auto_annotation_tool.gui import z4_dataset_sources as gui
    f=project_fixture;f.add('current');f.add('foreign',name='small')
    ctx=m.project(f.workspace,name='large');report,_=m.qualify(ctx)
    current=Path(ctx['root'])/'4_training_datasets/current'
    save(current/'metadata_manifest.json',dict(mz_project_binding=report['binding']))
    other=m.project(f.workspace,name='small');foreign,_=m.qualify(other)
    newer=current.parent/'newer-foreign';save(newer/'metadata_manifest.json',dict(mz_project_binding=foreign['binding']))
    for p in (current,newer):(p/'images').mkdir()
    context=SimpleNamespace(project='large')
    monkeypatch.setattr(gui,'resolve_work_context',lambda host:context)
    monkeypatch.setattr(gui.CONFIG,'WORKSPACE_DIR',f.workspace)
    monkeypatch.setattr(gui.CAMPAIGN,'get_project_root_dir',lambda name:Path(ctx['root']))
    host=SimpleNamespace(_campaign_datasets_dir=str(newer),_get_selected_training_target=lambda:'char')
    host._get_datasets_base_dir=lambda:gui._get_datasets_base_dir(host)
    host._iter_dataset_search_roots=lambda base:gui._iter_dataset_search_roots(host,base)
    assert gui._get_datasets_base_dir(host)==current.parent
    assert gui._find_dataset_source_candidates(host)==[current]
    context.project=None
    assert gui._current_project_char_source(host,newer)


def test_control_windows_keep_missing_measurements_and_do_not_decide_plateau():
    from auto_annotation_tool.training.mz_series_report import control_windows
    measurements={str(i):dict(epoch=i,map50_95=.3 if i<18 else .4,exact_rate=.5,cer=.2,population_sha256='val',decoder_sha256='decoder') for i in range(15,21)}
    series=dict(nodes=dict(E0=dict(measurements=measurements)))
    rows=control_windows(series)
    assert rows[0]['change']==pytest.approx(.1) and all(r['status']=='measured' for r in rows)
    assert all('stable' not in row and 'plateau' not in row for row in rows)
    measurements['18']['cer']=None
    assert control_windows(series)[2]['status']=='missing_measurement'
    measurements['20']['population_sha256']='other'
    assert control_windows(series)[0]['status']=='incompatible_measurements'
    with pytest.raises(ValueError):control_windows(series,((15,18),(18,20)))


def test_native_split_yaml_preserves_digit_class_names(tmp_path):
    from auto_annotation_tool.training.dataset_splitter import DatasetSplitter
    from auto_annotation_tool.utils import safe_load_yaml
    splitter=DatasetSplitter()
    source=tmp_path/'source';source.mkdir();out=tmp_path/'split';out.mkdir()
    (source/'data.yaml').write_text('names: '+json.dumps(list(ALPHABET)),encoding='utf8')
    splitter._create_data_yaml(source,out,['train','val'])
    value=safe_load_yaml(out/'data.yaml')
    assert value['names']==dict(enumerate(ALPHABET))
