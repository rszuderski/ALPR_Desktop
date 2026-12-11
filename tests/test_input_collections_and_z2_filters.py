import copy
import json
from types import SimpleNamespace as NS
import pytest
from auto_annotation_tool import input_collections as collections
from auto_annotation_tool.gui import z2_list_filters as view


def manifest():
    return dict(selected_images=[dict(name='one.jpg',content_sha256='a'*64,assigned_split='test',protected_train=True,
        external_sources=[dict(kind='photographs',path='/SAMPLE/one.jpg'),dict(kind='wasilewski',path='/Was/one.jpg')],
        external_annotation={'plates':[{'quad':[[0,0],[20,0],[20,10],[0,10]]}]})])


def test_backfill_many_memberships_preserves_all_original_resource_fields():
    original=manifest();before=copy.deepcopy(original)
    prepared=collections.prepare(original)
    assert original==before
    assert len(prepared['selected_images'])==1
    assert len(prepared['selected_images'][0]['collection_ids'])==2
    assert {v['name'] for v in prepared['input_collections'].values()}=={'SAMPLE','Wasilewski'}
    assert collections.resource_projection(prepared)==before
    assert collections.prepare(prepared)==prepared


def test_named_collection_uuid_does_not_depend_on_name_or_path():
    first=collections.new_collection('A');second=collections.new_collection('A')
    assert first['id']!=second['id']
    prepared=collections.attach(manifest(),first,sha256s={'a'*64})
    ident=first['id'];prepared['input_collections'][ident]['name']='Inny katalog'
    assert ident in prepared['selected_images'][0]['collection_ids']
    assert len(prepared['selected_images'])==1


def test_rename_transaction_never_hashes_or_changes_resources(tmp_path,monkeypatch):
    path=tmp_path/'manifest.json';path.write_text(json.dumps(collections.prepare(manifest())))
    campaign=NS(get_ingest_manifest_path=lambda:path,get_project_state_dir=lambda:tmp_path,
                _read_json_file=lambda p:json.loads(p.read_text()),_ingest_manifest_cache={})
    original=json.loads(path.read_text());ident=next(iter(original['input_collections']))
    from auto_annotation_tool import campaign_image_identity
    monkeypatch.setattr(campaign_image_identity,'file_sha256',lambda *a:pytest.fail('Raster hash in metadata rename'))
    renamed=collections.rename(campaign,ident,'Fotografie operatora','Opis')
    assert renamed['input_collections'][ident]['name']=='Fotografie operatora'
    assert collections.resource_projection(renamed)==collections.resource_projection(original)
    with pytest.raises(ValueError):
        collections.save_metadata(campaign,lambda value:dict(value,selected_count=999))


@pytest.fixture
def host(monkeypatch):
    from auto_annotation_tool.campaign_manager import CAMPAIGN
    monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:None)
    from auto_annotation_tool.gui import resource_list_presentation
    monkeypatch.setattr(resource_list_presentation,'photo_index',lambda host:{})
    return NS(current_annotations=[],_preview_counter_version=0,_get_preview_approved_filenames_base=lambda:set())


def plate(text='',completeness=None,origin='external_reference',proposal=False,polygon=True):
    attrs=dict(ground_truth_text=text,annotation_origin=origin)
    if completeness:attrs['ground_truth_completeness']=completeness
    if proposal:attrs['source_pose_proposal']='[[0,0],[20,0],[20,10],[0,10]]'
    return NS(label='plate',attributes=attrs,polygon=[[0,0],[20,0],[20,10],[0,10]] if polygon else None,
              bbox=(0,0,20,10),geometry={})


@pytest.mark.parametrize('plates,expected',[
    ([plate('ABC')],'Pełne GT'),([plate('A', 'partial')],'Częściowe GT'),([plate()],'Brak GT'),
    ([plate('ABC'),plate()],'Mieszane GT'),([plate('A','partial'),plate('B','partial')],'Częściowe GT')])
def test_gt_is_independent_of_external_acceptance(host,plates,expected):
    ann=NS(filename='one.jpg',detections=plates,_approved_for_training=True)
    f=view.facts(host,ann)
    assert f['gt']==expected and f['approved']
    assert f['origin']=='Referencje zewnętrzne' and 'Auto' not in f['origins']


def test_accepted_negative_has_no_text_requirement(host):
    f=view.facts(host,NS(filename='negative.jpg',detections=[],_approved_for_training=True))
    assert f['at']=='Negatywne OK' and f['gt']=='Nie dotyczy'
    assert f['approved'] and not f['nok']


def test_manual_auto_geometry_and_acceptance_are_orthogonal(host):
    ann=NS(filename='one.jpg',detections=[plate('AB',origin='manual'),plate('',origin='auto',proposal=True)])
    f=view.facts(host,ann)
    assert f['origins']=={'Manual','Auto'}
    assert f['nok'] and not f['approved'] and f['gt']=='Mieszane GT'
    assert f['at_states']=={'Poprawne Pose','Propozycja Pose'}


def test_source_bbox_never_presented_as_pose(host):
    f=view.facts(host,NS(filename='one.jpg',detections=[plate('AB',polygon=False)]))
    assert f['at']=='BBOX' and f['nok']


def test_cvat_manual_serialization_does_not_turn_supplier_reference_into_our_manual_work(host):
    p=plate('ABC');p._cvat_source='manual'
    f=view.facts(host,NS(filename='one.jpg',detections=[p]))
    assert f['origins']=={'Referencje zewnętrzne'}


def test_known_model_origin_survives_recovered_package_import(host):
    p=plate('ABC',origin='auto');p.attributes['source_provider']='recovered'
    assert view.facts(host,NS(filename='one.jpg',detections=[p]))['origins']=={'Auto'}


def test_deleting_all_plates_does_not_inherit_negative_acceptance(host,monkeypatch):
    from auto_annotation_tool.campaign_manager import CAMPAIGN
    from auto_annotation_tool.gui import resource_list_presentation
    monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:'project')
    monkeypatch.setattr(CAMPAIGN,'list_plate_approved_entries',lambda:[dict(source_identity_sha256='a'*64,plates=[dict(polygon=[[0,0],[20,0],[20,10],[0,10]])])])
    monkeypatch.setattr(resource_list_presentation,'photo_index',lambda h:{'one.jpg':dict(source_identity_sha256='a'*64)})
    f=view.facts(host,NS(filename='one.jpg',detections=[]))
    assert f['at']=='Brak AT' and not f['approved'] and f['gt']=='Brak GT'


def test_crop_provenance_keeps_photo_memberships_separate_from_annotation_package(monkeypatch):
    photo=collections.new_collection('Moje fotografie')
    package=collections.new_collection('Referencje dostawcy')
    package['annotation_package_id']='az-package-1'
    row=dict(source_identity_sha256='a'*64,collection_ids=[photo['id']])
    catalog={'input_collections':{photo['id']:photo,package['id']:package}}
    monkeypatch.setattr(collections,'context',lambda campaign=None:(catalog,{'a'*64:row}))
    result=collections.provenance(dict(source_file_sha256='a'*64,import_batch_id='az-package-1'))
    assert result['collection_ids']==[photo['id']]
    assert result['annotation_collection_ids']==[package['id']]
    assert result['input_collections'][0]['name']=='Moje fotografie'


def test_column_minimums_survive_redistribution():
    from auto_annotation_tool.gui.z2_image_listbox import column_widths
    minimums=(52,91,61,75,75,121)
    widths=column_widths(570,(7,29,18,19,14,13),minimums)
    assert sum(widths)==pytest.approx(570)
    assert all(width>=minimum for width,minimum in zip(widths,minimums))
