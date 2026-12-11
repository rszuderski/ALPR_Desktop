from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import hashlib,json,sys

import pytest
from PIL import Image

from auto_annotation_tool.registry.source_purpose import SourcePurposeStore,require_records_allowed,require_dataset_allowed
from auto_annotation_tool.ranking import photo_reference as photo,photo_material as pm,source_routing,scene_classification as sc
from auto_annotation_tool.data_models import Detection,ImageAnnotation


def test_sticky_reservation_follows_groups_and_reopen(tmp_path):
    a,b,c=['%064x'%i for i in (1,2,3)];store=SourcePurposeStore(tmp_path)
    store.bind_groups({'scene':[a,b]});store.reserve([a],track='FINAL500')
    assert SourcePurposeStore(tmp_path).blocked()['val']=={a,b}
    store.assign(a,'defer')
    with pytest.raises(ValueError,match='chroniona'):store.assign(b,'train')
    store.assign(c,'train')
    assert store.destinations([a,b,c])=={a:'test',b:'test',c:'train'}
    with pytest.raises(ValueError,match='testowy'):require_records_allowed([dict(source_image_sha256=b)],workspace=tmp_path)
    require_records_allowed([dict(source_image_sha256=b,split='test')],workspace=tmp_path)


def test_crop_ancestry_blocks_both_tasks_but_identical_labels_do_not_merge_photos(tmp_path):
    a,b,crop,label=['%064x'%i for i in (1,2,3,4)];store=SourcePurposeStore(tmp_path)
    store.register_assets([dict(source_sha256=a,sha256=a,path=tmp_path/'a.jpg',kind='source_original'),
        dict(source_sha256=a,sha256=crop,path=tmp_path/'crop.png',kind='legacy_plate_crop',parent_sha256=a),
        dict(source_sha256=a,sha256=label,path=tmp_path/'one.txt',kind='legacy_char_labels',parent_sha256=crop),
        dict(source_sha256=b,sha256=b,path=tmp_path/'b.jpg',kind='source_original'),
        dict(source_sha256=b,sha256=label,path=tmp_path/'two.txt',kind='legacy_char_labels',parent_sha256=b)])
    store.reserve([a])
    assert {a,crop}<=store.blocked()['train'] and b not in store.blocked()['train']
    with pytest.raises(ValueError):require_records_allowed([dict(image_sha256=crop)],workspace=tmp_path)
    require_records_allowed([dict(source_image_sha256=b)],workspace=tmp_path)


def test_legacy_preserved_val_does_not_become_strict_test(tmp_path):
    h='a'*64;store=SourcePurposeStore(tmp_path);store.reserve([h],track='historical_val',exclude_val=False)
    require_records_allowed([dict(source_image_sha256=h,split='val')],workspace=tmp_path)
    with pytest.raises(ValueError):require_records_allowed([dict(source_image_sha256=h,split='train')],workspace=tmp_path)
    store.reserve([h],track='FINAL500')
    with pytest.raises(ValueError):require_records_allowed([dict(source_image_sha256=h,split='val')],workspace=tmp_path)
    with pytest.raises(ValueError):require_records_allowed([dict(data=dict(source_file_sha256=h))],workspace=tmp_path)


@pytest.mark.parametrize('pose',[True,False])
def test_native_training_validator_blocks_reserved_source_for_mt_and_mz(tmp_path,monkeypatch,pose):
    from auto_annotation_tool import config
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    workspace=tmp_path/'ws';monkeypatch.setattr(config.CONFIG,'WORKSPACE_DIR',workspace)
    reserved='a'*64;SourcePurposeStore(workspace).reserve([reserved])
    dataset=tmp_path/'dataset';items=[]
    for split,color in [('train','purple'),('val','red'),('test','blue')]:
        (dataset/'images'/split).mkdir(parents=True);(dataset/'labels'/split).mkdir(parents=True)
        image=dataset/'images'/split/'image.png';Image.new('RGB',(100,60),color).save(image)
        (dataset/'labels'/split/'image.txt').write_text('0 .5 .5 .2 .1'+(' .4 .4 .6 .4 .6 .6 .4 .6' if pose else '')+'\n')
        items.append(dict(pid=split,image_path='images/'+split+'/image.png',label_path='labels/'+split+'/image.txt',split=split,provenance=dict(source_image_id='img-sha256-'+(reserved if split=='train' else photo.digest(image)))))
    config_text='train: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: [plate]\n'+('kpt_shape: [4,2]\n' if pose else '')
    (dataset/'data.yaml').write_text(config_text)
    (dataset/'metadata_manifest.json').write_text(json.dumps(dict(items=items)))
    trainer=object.__new__(YOLOPoseTrainer)
    ok,message,_=trainer.validate_dataset(dataset)
    assert not ok and 'testowy' in message
    items[0]['provenance']['source_image_id']='img-sha256-'+photo.digest(dataset/'images/train/image.png')
    items[2]['provenance']['source_image_id']='img-sha256-'+reserved
    (dataset/'metadata_manifest.json').write_text(json.dumps(dict(items=items)))
    assert trainer.validate_dataset(dataset)[0]


def fixture_annotations(tmp_path):
    images=tmp_path/'images';images.mkdir()
    Image.new('RGB',(100,60),'purple').save(images/'positive.png')
    Image.new('RGB',(100,60),'black').save(images/'negative.png')
    det=Detection('plate',1,(10,10,90,35),polygon=[(10,10),(90,10),(90,35),(10,35)],attributes={'ground_truth_text':'TEST123','ground_truth_source':'manual_z2'})
    return [ImageAnnotation('positive.png',100,60,[det]),ImageAnnotation('negative.png',100,60,[])],images


def test_imported_run_counts_and_persists_source_roles(tmp_path,monkeypatch):
    from auto_annotation_tool import config
    from auto_annotation_tool.gui.z2_source_routing import refresh_counts
    workspace=tmp_path/'ws';monkeypatch.setattr(config.CONFIG,'WORKSPACE_DIR',workspace)
    run=workspace/'run';run.mkdir(parents=True)
    (run/'run_manifest.json').write_text('{}')
    anns,images=fixture_annotations(tmp_path)
    policy=SourcePurposeStore(workspace)
    policy.assign(photo.digest(images/'positive.png'),'train')
    policy.reserve([photo.digest(images/'negative.png')])
    label=SimpleNamespace(configure=lambda **kw:setattr(label,'text',kw['text']))
    host=SimpleNamespace(source_route_counts=label,current_annotation_run_dir=run,current_annotations=anns,_resolve_preview_image_path=lambda ann:images/ann.filename)
    refresh_counts(host)
    assert 'Trening: 1' in label.text and 'Test: 1' in label.text
    assert len(json.loads((run/'run_manifest.json').read_text())['source_sha_by_name'])==2
    host._resolve_preview_image_path=lambda _:pytest.fail('Resumed native source bindings should be reused')
    for ann in anns:del ann._source_purpose_sha
    refresh_counts(host)
    assert 'Test: 1' in label.text


def test_native_gt_negative_and_sorter_round_trip(tmp_path,monkeypatch):
    from auto_annotation_tool import config
    workspace=tmp_path/'Workspace';monkeypatch.setattr(config.CONFIG,'WORKSPACE_DIR',workspace)
    monkeypatch.setenv('ALPR_MATERIALS_DIR',str(tmp_path.parent/'materials'))
    anns,images=fixture_annotations(tmp_path)
    paths={a.filename:images/a.filename for a in anns}
    material=source_routing.publish_z2_selection(anns,destination='test',workspace=workspace,negatives=['negative.png'],image_paths=paths)
    ref=material.reference();states=[ref.state(k) for k in material.order]
    assert any(s['presence']=='NO_PLATES' for s in states)
    assert any(s['objects'] and s['objects'][0]['gt_text']=='TEST123' for s in states)
    assert all(photo.complete(s) for s in states)
    labels=sc.empty(sc.population(material),['blur'])
    labels['tags_by_sha256']={h:['blur'] for h in sc.population(material)}
    labels['classification_by_sha256']={h:sc.REVIEWED for h in sc.population(material)}
    sc.Store(material).save(labels)
    project=source_routing.sorter_project(material,workspace=workspace)
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'menadzer_obrazow'))
    from alpr_eval_sorter.session import SortingSession
    from alpr_eval_sorter.project import Project
    p=Project.open(project,lambda _:None)
    output=p.binding['output_dir'];p.close()
    session=SortingSession.resume(output)
    try:
        assert session.state['native_reference']['sha256']==photo.digest(material.default_output)
        for index in session.pool:session.assign(session.buckets[0],index=index)
        session.copy_labeled()
    finally:session.close()
    copied=pm.sorter_export(Path(output)/'sorting_manifest.json',store=tmp_path/'received')
    copied_ref=copied.reference()
    bysha={copied.images[k]['source_file_sha256']:copied_ref.state(k) for k in copied.order}
    assert bysha=={material.images[k]['source_file_sha256']:ref.state(k) for k in material.order}
    assert sc.Store(copied).data['tags_by_sha256']==labels['tags_by_sha256']
    # Merging a subset must preserve all other scenes and earlier GT history.
    assert source_routing.merge_reserved_reference(copied,material)==2
    assert all(photo.complete(copied.reference().state(k)) for k in copied.order)


def fake_final500(monkeypatch, composition, *, complete=True):
    hashes=['%064x'%i for i in range(500)];cohorts={};offset=0
    for key,n in composition.items():cohorts[key]=hashes[offset:offset+n];offset+=n
    material=SimpleNamespace(order=hashes,images={h:dict(source_file_sha256=h) for h in hashes},data=dict(presentation=dict(cohorts=cohorts,cohort_sizes=composition)),reference_status=lambda:dict(state='complete' if complete else 'partial',complete=500 if complete else 326,total=500))
    monkeypatch.setattr(sc,'Store',lambda _:SimpleNamespace(data=dict(classification_by_sha256={h:sc.REVIEWED for h in hashes})))
    return material


def test_explicit_multisource_composition_and_desktop_without_tv(monkeypatch):
    material=fake_final500(monkeypatch,dict(ours=176,uc3m=150,new=174))
    assert pm.final500_readiness(material,purpose='desktop')==[]
    assert any('stanowiska' in p for p in pm.final500_readiness(material,purpose='mobile'))
    assert pm.final500_readiness(fake_final500(monkeypatch,dict(a=300,b=200)),purpose='desktop')==[]


def test_composition_keeps_gt_and_disjointness_gates(monkeypatch):
    material=fake_final500(monkeypatch,dict(ours=176,uc3m=150,new=174),complete=False)
    assert any('GT 326/500' in p for p in pm.final500_readiness(material,purpose='desktop'))
    cohorts=material.data['presentation']['cohorts'];cohorts['new'][0]=cohorts['ours'][0]
    assert any('wspólne' in p for p in pm.final500_readiness(material,purpose='desktop'))
