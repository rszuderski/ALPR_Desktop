import json
from pathlib import Path
import pytest
from PIL import Image

from auto_annotation_tool import config
from auto_annotation_tool.campaign_manager import CampaignManager
from auto_annotation_tool.project_resource_import import append_project_resources,resource_summary,project_character_boxes
from auto_annotation_tool.registry.source_purpose import SourcePurposeStore

def test_z3_registry_entry_receives_host_context(monkeypatch):
    from auto_annotation_tool.gui import z3_extraction_tab_ui as ui
    from auto_annotation_tool.gui import z3_character_extract_delegates as delegates
    host=object()
    monkeypatch.setattr(ui,'in_campaign_context',lambda actual: actual is host)
    class Campaign:
        def get_current_iteration_num(self):return 2
        def get_iteration_image_source_dir(self,iteration):return Path('photos')
        def get_iteration_artifact_bundle(self,**kwargs):return kwargs
    monkeypatch.setattr(ui,'CAMPAIGN',Campaign())
    result=delegates._get_campaign_iteration_artifact_bundle(host)
    assert result==dict(images_dir=Path('photos'),iteration_num=2)


def test_reconciliation_adds_hidden_extra_plate_photo_to_existing_z2_run(campaign,tmp_path,monkeypatch):
    import xml.etree.ElementTree as ET
    from auto_annotation_tool.project_resource_import import reconcile_reference_selection
    source=tmp_path/'UC3M-LP';(source/'train').mkdir(parents=True)
    (source/'train.txt').write_text('00001\n');(source/'test.txt').write_text('')
    Image.new('RGB',(100,60),'green').save(source/'train/00001.jpg')
    (source/'train/00001.json').write_text(json.dumps(dict(imageWidth=100,imageHeight=60,imagePath='00001.jpg',lps=[
        dict(lp_id='AD-A',poly_coord=[[10,10],[40,10],[40,25],[10,25]],characters=[dict(char_id='A',bbox_coord=[[12,12],[18,23]])]),
        dict(lp_id='AD-B',poly_coord=[[60,10],[90,10],[95,17],[90,25],[60,25]],characters=[dict(char_id='B',bbox_coord=[[65,12],[75,23]])])
    ])))
    summary=append_project_resources(campaign,source)
    assert summary['AT_ready_photographs']==0 and summary['AT_partial_photographs']==1
    assert summary['AT_ready_plates']==1
    root=campaign.get_project_root_dir(campaign.get_active_project_name());run=root/'_staging/auto_annotations/run_001_20261207_120000';run.mkdir()
    (run/'annotations.xml').write_text('<annotations><image id="0" name="other.jpg" width="100" height="60"/></annotations>')
    Image.new('RGB',(100,60),'red').save(campaign.get_iteration_raw_dir()/'other.jpg')
    (run/'run_manifest.json').write_text(json.dumps(dict(input_dir=str(campaign.get_iteration_raw_dir()),source_input_dir=str(campaign.get_iteration_raw_dir()),run_status='completed',annotation_run_type='auto_annotation',generated_at='2026-12-07T12:00:00',result_total_images=1)))
    campaign.set_step2_generated(str(run))
    # In T06 repair mode E2 is already approved; the native artifact bundle
    # resolves the saved queue even though step2_staging_run is empty.
    campaign.state['projects'][campaign.get_active_project_name()]['step2_staging_run']=''
    campaign.approve_step2()
    monkeypatch.setattr(campaign,'get_iteration_artifact_bundle',lambda **kwargs:dict(step2_active_run=dict(run_dir=str(run))))
    before=[dict(polygon=p['polygon'],attributes=p['attributes']) for p in campaign.list_plate_approved_entries()[0]['plates']]
    first=reconcile_reference_selection(campaign)
    assert first['reference_reconciliation']['Z2_added_photographs']==1
    image=next(i for i in ET.parse(run/'annotations.xml').findall('.//image') if i.get('name')!='other.jpg')
    assert len(image.findall('polygon'))+len(image.findall('box'))==2
    assert len(campaign.list_plate_approved_entries()[0]['plates'])==len(before)==1
    second=reconcile_reference_selection(campaign)
    assert not second['reference_reconciliation'].get('Z2_added_photographs')
    assert len(ET.parse(run/'annotations.xml').findall('.//image'))==2

def test_z2_imported_crop_does_not_hide_unapproved_pose(monkeypatch):
    from types import SimpleNamespace
    from auto_annotation_tool import campaign_manager as cm
    from auto_annotation_tool.gui import z2_session_runtime as runtime
    monkeypatch.setattr(runtime,'resolve_work_context',lambda host:SimpleNamespace(project='Native'))
    monkeypatch.setattr(cm,'CAMPAIGN',SimpleNamespace(get_iteration_target=lambda:'char',get_project_start_plate_source=lambda:dict(source_mode='project_resource_import'),list_plate_approved_entries=lambda:[dict(image_name='ready.jpg'),dict(image_name='negative.jpg')],photograph_identity_key=lambda *args,**kwargs:'known-sha'))
    host=SimpleNamespace(_is_free_mode_session_context=lambda:False)
    assert runtime._get_campaign_char_effective_source_hidden_filenames(host)=={'ready.jpg','negative.jpg'}

def test_sorter_reuses_existing_native_journal(campaign,tmp_path,monkeypatch):
    from auto_annotation_tool.project_resource_import import prepare_project_sorter
    from auto_annotation_tool.ranking import sorter_bridge
    photographs=tmp_path/'photos';photographs.mkdir()
    Image.new('RGB',(100,60),'purple').save(photographs/'photo.png')
    append_project_resources(campaign,photographs)
    sha=campaign.load_ingest_manifest()['selected_images'][0]['content_sha256']
    monkeypatch.syspath_prepend(str(sorter_bridge.default_checkout()))
    from alpr_eval_sorter.project import Project
    project=tmp_path/'material.sortownia.json'
    Project.create(project,lambda *args:None).close()
    monkeypatch.setattr(sorter_bridge,'latest_project',lambda:project)
    monkeypatch.setattr(sorter_bridge,'inspect_project',lambda path:dict(state=dict(material_purpose='classification',source_dir=str(campaign.get_iteration_raw_dir()),records=[dict(candidate_sha256=sha)])))
    assert prepare_project_sorter(campaign)==dict(project=str(project),resumed=True)
    monkeypatch.setattr(sorter_bridge,'latest_project',lambda:None)
    assert prepare_project_sorter(campaign)['resumed']
    assert campaign.load_ingest_manifest()['scene_sorter_project']==str(project)

@pytest.fixture
def campaign(tmp_path,monkeypatch):
    ws=tmp_path/'ws';monkeypatch.setattr(config.CONFIG,'WORKSPACE_DIR',ws)
    monkeypatch.setattr(config.CONFIG,'DIR_9_PROJECTS',ws/'9_projects')
    manager=CampaignManager();assert manager.create_project('Native')
    return manager

def test_native_append_deduplicates_bbox_is_not_pose_and_reopens(campaign,tmp_path):
    from auto_annotation_tool.input_collections import new_collection
    photographs=tmp_path/'source';photographs.mkdir()
    Image.new('RGB',(100,60),'purple').save(photographs/'photo.png')
    own=new_collection('Moje fotografie');external=new_collection('Zbiór operatora')
    first=append_project_resources(campaign,photographs,input_collection=own,format_key='photographs')
    assert first['photographs']==1 and first['AT_missing']==1
    campaign._iteration_image_count_cache[('Native',1)]=999
    assert campaign.get_iteration_image_count()==campaign.get_iteration_manifest_image_count()==1
    was=tmp_path/'was';(was/'images').mkdir(parents=True);(was/'labels').mkdir()
    (was/'images/other.png').write_bytes((photographs/'photo.png').read_bytes())
    (was/'labels/other.txt').write_text('1 .5 .5 .8 .6\n2 .4 .5 .1 .3\n')
    second=append_project_resources(campaign,was,input_collection=external,format_key='wasilewski')
    assert second['photographs']==1 and second['AT_ready_photographs']==0 and second['AT_requires_fix']==1
    assert second['AZ']['crop_count']==1 and second['AZ']['ready_count']==1
    assert second['AZ']['accepted_external_count']==1
    pending=campaign.get_manual_plate_stage_images_state()
    assert pending['source_scope']=='project_resource_pool' and pending['image_count']==1
    manifest=campaign.load_ingest_manifest();item=manifest['selected_images'][0]
    assert set(item['collection_ids'])=={own['id'],external['id']}
    SourcePurposeStore(Path(campaign.state_file).parent).reserve([item['content_sha256']])
    again=append_project_resources(campaign,was)
    assert again['photographs']==1 and again['AZ']['crop_count']==1 and again['protected_train']==1
    assert len(list(campaign.get_iteration_raw_dir().glob('*.png')))==1
    reopened=CampaignManager();reopened.set_active_project('Native')
    assert reopened.get_active_project_name()=='Native'
    assert resource_summary(reopened)['AZ']['crop_count']==1
    assert resource_summary(campaign)['AT_ready_photographs']==0

def test_bad_annotation_keeps_photograph_in_repair_queue(campaign,tmp_path):
    was=tmp_path/'was';(was/'images').mkdir(parents=True);(was/'labels').mkdir()
    Image.new('RGB',(40,40),'green').save(was/'images/photo.png')
    (was/'labels/photo.txt').write_text('garbled annotation')
    result=append_project_resources(campaign,was)
    assert result['photographs']==1 and result['AT_requires_fix']==1 and result['issues']

def test_character_geometry_projection_preserves_originals_and_requires_review():
    boxes=[dict(class_id=10,bbox=[20,10,30,30])]
    trace=dict(source_to_crop=[[2,0,-20],[0,2,0],[0,0,1]],output_size=[100,100])
    projected=project_character_boxes(boxes,trace)
    assert projected['characters'][0]['bbox']==[20,20,40,60]
    assert projected['source_character_annotations']==boxes and not projected['gold_state']['approved']
    trace['output_size']=[10,10]
    failed=project_character_boxes(boxes,trace)
    assert failed['source_character_annotations']==boxes and failed['character_geometry_transfer']['status']=='requires_geometry_fix'

def test_unfinished_at_edits_follow_sha_not_xml_filename(campaign,tmp_path):
    import xml.etree.ElementTree as ET
    was=tmp_path/'was';(was/'images').mkdir(parents=True);(was/'labels').mkdir()
    Image.new('RGB',(100,60),'purple').save(was/'images/photo.png')
    (was/'labels/photo.txt').write_text('1 .5 .5 .8 .6\n2 .4 .5 .1 .3\n')
    append_project_resources(campaign,was)
    row=campaign.load_ingest_manifest()['selected_images'][0]
    alias=campaign.get_iteration_raw_dir()/'renamed.png';alias.write_bytes(Path(row['target_path']).read_bytes())
    xml=Path(campaign.get_project_start_plate_source()['source_xml_path'])
    tree=ET.parse(xml);image=tree.find('.//image');image.set('name',alias.name)
    box=image.find('polygon')
    from auto_annotation_tool.gui.z2_gt_readiness import plate_geometry_valid
    attrs={a.get('name'):a.text for a in box.findall('attribute')}
    assert not plate_geometry_valid(dict(polygon=[[10,12],[90,12],[90,48],[10,48]],attributes=attrs))
    box.set('points','12,12;90,12;90,48;12,48');ET.SubElement(box,'attribute',name='manually_edited').text='true'
    tree.write(xml,encoding='utf-8')
    append_project_resources(campaign,was)
    restored=ET.parse(xml).find('.//image')
    assert restored.get('name')==row['name'] and float(restored.find('polygon').get('points').split(',')[0])==12

def test_at_identity_survives_rename_and_rejects_same_name_other_bytes(campaign,tmp_path):
    import hashlib
    from copy import deepcopy
    from auto_annotation_tool.project_resource_import import reconcile_project_resource_identities
    from auto_annotation_tool.gui.z3_approved_source import source_for_campaign
    first=tmp_path/'a/photo.png';first.parent.mkdir();Image.new('RGB',(100,60),'red').save(first)
    sha=hashlib.sha256(first.read_bytes()).hexdigest()
    entry=dict(entry_key=str(first),image_name=first.name,source_image_path=str(first),source_file_sha256=sha,source_image_id='img-sha256-'+sha,width=100,height=60,plate_count=1,plates=[dict(polygon=[[10,10],[80,10],[80,40],[10,40]],attributes={})])
    path=campaign.get_plate_approved_set_path();campaign._write_json_file(path,dict(entries={str(first):entry}))
    assert reconcile_project_resource_identities(campaign)['AT_ready_plates']==1
    stored=campaign.list_plate_approved_entries()[0]
    assert stored['entry_key']=='img-sha256-'+sha and str(first) in stored['legacy_entry_keys']
    second=tmp_path/'b/renamed.png';second.parent.mkdir();first.rename(second)
    assert campaign.photograph_identity_key(source_image_path=second)==stored['entry_key']
    stored.update(image_name=second.name,source_image_path=str(second))
    assert campaign.upsert_plate_approved_entries([stored])['total']==1
    stored['approved_at']='2026-01-01T10:00:00'
    campaign.upsert_plate_approved_entries([stored],preserve_approval_timestamp=False)
    repeated=dict(stored,approved_at='2026-12-07T10:00:00')
    campaign.upsert_plate_approved_entries([repeated])
    enriched=deepcopy(repeated)
    enriched['approved_at']='2099-01-01T00:00:00'
    enriched['plates'][0].setdefault('attributes',{})['external_text_reference']='A*B'
    campaign.upsert_plate_approved_entries([enriched])
    assert campaign.list_plate_approved_entries()[0]['approved_at']=='2026-01-01T10:00:00'
    assert campaign.list_plate_approved_entries()[0]['plates']==repeated['plates']
    assert campaign.list_plate_approved_entries()[0]['approved_at']=='2026-01-01T10:00:00'
    impostor=tmp_path/'c/renamed.png';impostor.parent.mkdir();Image.new('RGB',(100,60),'blue').save(impostor)
    assert campaign.photograph_identity_key(source_image_path=impostor)!=stored['entry_key']
    wrong=deepcopy(stored);wrong['source_image_path']=str(impostor)
    with pytest.raises(ValueError,match='SHA-256'):campaign.upsert_plate_approved_entries([wrong])
    from types import SimpleNamespace
    from auto_annotation_tool.gui.z2_manifest_runtime import _filter_campaign_project_approved_annotations
    ann=SimpleNamespace(filename=impostor.name)
    host=SimpleNamespace(_is_free_mode_session_context=lambda:False,_get_campaign_plate_approved_filenames=lambda:{impostor.name},_get_campaign_plate_approved_source_keys=lambda:{stored['entry_key']},_build_campaign_source_image_key=lambda path:campaign.photograph_identity_key(source_image_path=path))
    visible,_,hidden=_filter_campaign_project_approved_annotations(host,[ann],image_dir=impostor.parent,extra_hidden_filenames={impostor.name})
    assert visible==[ann] and hidden==0
    Image.new('RGB',(100,60),'blue').save(second)
    with pytest.raises(ValueError,match='SHA-256'):source_for_campaign(campaign)
    assert len(campaign.list_plate_approved_entries())==1

def test_az_and_classification_follow_sha_across_package_rename(campaign,tmp_path):
    import shutil,hashlib
    from auto_annotation_tool.ranking import scene_classification as sc
    was=tmp_path/'was';(was/'images').mkdir(parents=True);(was/'labels').mkdir()
    Image.new('RGB',(100,60),'purple').save(was/'images/photo.png')
    (was/'labels/photo.txt').write_text('1 .5 .5 .8 .6\n2 .4 .5 .1 .3\n')
    one=append_project_resources(campaign,was)
    sha=hashlib.sha256((was/'images/photo.png').read_bytes()).hexdigest()
    policy=SourcePurposeStore(Path(campaign.state_file).parent);policy.reserve([sha],track='RENAMED_SOURCE')
    other=tmp_path/'moved';shutil.copytree(was,other)
    (other/'images/photo.png').rename(other/'images/other.png');(other/'labels/photo.txt').rename(other/'labels/other.txt')
    two=append_project_resources(campaign,other)
    assert two['photographs']==one['photographs']==1 and two['AZ']['crop_count']==one['AZ']['crop_count']==1
    assert sha in policy.blocked()['train']
    classified=tmp_path/'sorting_manifest.json'
    classified.write_text(json.dumps(dict(schema='alpr.eval_sorting_manifest.v2',tag_scope='photograph',copy_status='completed',selected_image_sha256=[sha],tags_by_sha256={sha:['day']},classification_by_sha256={sha:sc.REVIEWED},tag_catalog=['day'])))
    labels=sc.from_sorter(classified,{hashlib.sha256((other/'images/other.png').read_bytes()).hexdigest()})
    assert labels['tags_by_sha256'][sha]==['day']

def test_recovered_exact_pairs_retain_native_at_and_az_approval(campaign,tmp_path):
    import hashlib
    package=tmp_path/'recovered';package.mkdir()
    Image.new('RGB',(100,60),'purple').save(package/'photo.png')
    Image.new('RGB',(50,20),'red').save(package/'crop.png')
    source_sha=hashlib.sha256((package/'photo.png').read_bytes()).hexdigest()
    (package/'pose.txt').write_text('0 .5 .5 .8 .6 .1 .2 .9 .2 .9 .8 .1 .8\n')
    (package/'chars.txt').write_text('10 .5 .5 .2 .6\n')
    rows=[dict(role='MT',record_id='MT:photo',source_sha256=source_sha,source_image_path='photo.png',historical_split='train',approval=dict(approved_at='2026-09-05T12:00:00',plate_count=1),ready=dict(image_path='photo.png',label_path='pose.txt')),
          dict(role='MZ',record_id='MZ:crop',source_sha256=source_sha,image_path='crop.png',label_path='chars.txt',objects=1,original_item=dict(provenance={},characters=[dict(reading_row=1)]),ready=dict(image_path='crop.png',label_path='chars.txt'),status_evidence='native historical GOLD',layout={})]
    (package/'RECOVERY_MANIFEST.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    (package/'TRANSFER_SHA256.json').write_text(json.dumps({p.name:dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in package.iterdir() if p.is_file()}))
    result=append_project_resources(campaign,package)
    assert result['AT_ready_photographs']==1 and result['AT_ready_plates']==1
    assert campaign.get_project_start_plate_source()['source_mode']=='project_resource_import'
    assert result['AZ']['ready_count']==1 and result['AZ']['pending_review_count']==0
    preview=Path(campaign.get_step3_preview_dir());metadata=json.loads((preview/'metadata.json').read_text('utf-8'))
    assert next(iter(metadata.values()))['gold_state']['approved']
    from copy import deepcopy
    from auto_annotation_tool.gui.z3_review_runtime import review_approval_is_current
    from auto_annotation_tool.gui.z3_goldpack_ui import is_gold_export_eligible_data
    historical=next(iter(metadata.values()))
    assert not historical.get('ground_truth_text')
    assert review_approval_is_current(historical) and is_gold_export_eligible_data(historical)
    edited=deepcopy(historical);edited['characters'][0]['character']='B'
    assert not review_approval_is_current(edited) and not is_gold_export_eligible_data(edited)
    binding=json.loads((preview/'extract_manifest.json').read_text('utf-8'))
    from types import SimpleNamespace
    from auto_annotation_tool.gui.z3_extraction_sources import extract_manifest_freshness
    from auto_annotation_tool.gui.z3_paths import preview_dir_is_campaign_inflated
    source=binding['source']
    variable=lambda value:SimpleNamespace(get=lambda:value)
    host=SimpleNamespace(annotation_run_dir_var=variable(source['annotation_run_dir']),xml_path_var=variable(source['xml_path']),images_dir_var=variable(source['images_dir']),_paths_equivalent=lambda a,b:Path(a)==Path(b))
    assert extract_manifest_freshness(host,binding)['geometry_current']
    assert not preview_dir_is_campaign_inflated(host,preview)
    changed=tmp_path/'changed.xml'
    changed.write_text(Path(source['xml_path']).read_text('utf-8').replace('10.00,12.00','11.00,12.00'))
    # Change actual polygon geometry irrespective of exporter precision.
    import xml.etree.ElementTree as ET
    tree=ET.parse(changed);polygon=tree.find('.//polygon');parts=polygon.attrib['points'].split(';');x,y=parts[0].split(',');parts[0]=f'{float(x)+1},{y}';polygon.set('points',';'.join(parts));tree.write(changed,encoding='utf-8')
    host.xml_path_var=variable(str(changed))
    assert extract_manifest_freshness(host,binding)['recrop_required']
    repeated=append_project_resources(campaign,package)
    assert repeated['photographs']==1 and repeated['AZ']['ready_count']==1
    # Extending the AT pool must not force re-cutting unchanged imported AZ.
    from auto_annotation_tool.project_resource_import import _bind_imported_preview_source
    added=campaign.get_iteration_raw_dir()/'next.png';Image.new('RGB',(100,60),'green').save(added)
    entry=deepcopy(campaign.list_plate_approved_entries()[0])
    entry.update(entry_key=str(added).lower(),image_name=added.name,source_image_path=str(added),source_file_sha256=hashlib.sha256(added.read_bytes()).hexdigest(),source_image_id='img-sha256-'+hashlib.sha256(added.read_bytes()).hexdigest())
    assert campaign.upsert_plate_approved_entries([entry])['ok']
    _bind_imported_preview_source(campaign,preview)
    extended=json.loads((preview/'extract_manifest.json').read_text('utf-8'))
    assert extended['source']['xml_plate_count']==2
    entry['plates'][0]['polygon'][0][0]+=1
    assert campaign.upsert_plate_approved_entries([entry])['ok']
    _bind_imported_preview_source(campaign,preview)
    assert json.loads((preview/'extract_manifest.json').read_text('utf-8'))==extended
    # Explicit reference reconciliation keeps transported crop domains intact.
    # Ordinary operator edits above still invalidate their snapshot.
    _bind_imported_preview_source(campaign,preview,reference_reconciliation=True)
    refreshed=json.loads((preview/'extract_manifest.json').read_text('utf-8'))
    assert refreshed['reference_selection_history']
    host.xml_path_var=variable(refreshed['source']['xml_path'])
    host.annotation_run_dir_var=variable(refreshed['source']['annotation_run_dir'])
    assert extract_manifest_freshness(host,refreshed)['geometry_current']

def test_both_native_split_paths_use_project_assignment(campaign,tmp_path,monkeypatch):
    import auto_annotation_tool.campaign_manager as cm
    from auto_annotation_tool.dataset_split_assignment import build_group_assignment
    from auto_annotation_tool.training.scene_split import assign_scene_splits
    from auto_annotation_tool.ranking.photo_reference import digest
    monkeypatch.setattr(cm,'CAMPAIGN',campaign)
    photographs=tmp_path/'images';photographs.mkdir()
    for i in range(20):Image.new('RGB',(40,40),(i,20,40)).save(photographs/f'{i}.png')
    held=digest(photographs/'0.png');SourcePurposeStore(Path(campaign.state_file).parent).reserve([held])
    append_project_resources(campaign,photographs)
    native=campaign.load_ingest_manifest()['selected_images'];ratios=dict(train=.8,val=.1,test=.1)
    mt,assignment=assign_scene_splits([dict(name=r['name'],image=Path(r['target_path'])) for r in native],ratios)
    mz_items=[dict(pid=str(i),image_path='images/'+r['name'],label_path='labels/'+str(i)+'.txt',provenance=dict(source_image_id=r['source_image_id'])) for i,r in enumerate(native)]
    mz=build_group_assignment(dict(items=mz_items),source_dataset_id='fixture',source_manifest_sha256='a'*64,ratios=ratios)
    mt_by_sha={r['source_image_sha256']:r['split'] for r in assignment['items']}
    assert mt_by_sha[held]=='test'
    for r in mz['items']:assert r['split']==mt_by_sha[native[int(r['source_item_id'])]['content_sha256']]
