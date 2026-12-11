import copy
import itertools
import json

from auto_annotation_tool.project_resource_import import merge_reference_scenes
from auto_annotation_tool.training.external_annotations import normalize_provider_polygon


def plate(x=10,text=None,characters=None):
    return dict(source_index=0,quad=[[x,10],[x+60,10],[x+60,30],[x,30]],bbox=[x,10,x+60,30],characters=characters or [],attributes={'ground_truth_text':text} if text else {})


def test_per_plate_components_are_independent_and_order_invariant():
    manual=dict(provider='recovered',historical_approval={'approved_at':'old'},plates=[plate()])
    external=dict(provider='wasilewski',plates=[plate(11,'ABC',[dict(char='A',bbox=[12,11,20,29])]),plate(100,'XYZ')])
    prediction=dict(provider='model',plates=[plate(12,'WRONG')])
    results=[merge_reference_scenes(list(order),[200,100]) for order in itertools.permutations([manual,external,prediction])]
    assert all(r==results[0] for r in results)
    selected=results[0]['plates'][0]
    assert selected['quad']==manual['plates'][0]['quad']
    assert selected['attributes']['ground_truth_text']=='ABC'
    assert selected['characters']==external['plates'][0]['characters']
    assert len(results[0]['plates'])==2
    assert json.loads(selected['attributes']['reference_selection'])['AT']=='recovered'


def test_equal_manual_versions_are_not_silently_approved():
    scenes=[dict(provider='recovered',historical_approval={'old':True},plates=[plate(x)]) for x in (10,12)]
    a=merge_reference_scenes(scenes,[200,100]);b=merge_reference_scenes(scenes[::-1],[200,100])
    assert a==b and not a['ready']
    assert a['plates'][0]['attributes']['reference_version_conflict']=='true'


def test_collinear_normalization_retains_raw_vertices():
    points=[[10,10],[40,10],[70,10],[70,30],[10,30]];before=copy.deepcopy(points)
    result=normalize_provider_polygon(points,[200,100])
    assert result['status']=='normalized_reference' and len(result['quad'])==4
    assert result['original_polygon']==before==points


def test_uc3m_01843_is_proposal_not_automatic_reference():
    result=normalize_provider_polygon([[3895,1671],[4407,1547],[4424,1654],[4123,1734],[3909,1775]],[6000,4000])
    assert result['status']=='proposal_requires_review' and result['quad'] is None
    assert len(result['proposal'])==4 and result['edge_deviation_px']>9


def test_nonconvex_boundary_is_not_accepted():
    result=normalize_provider_polygon([[10,10],[70,10],[70,30],[40,20],[10,30]],[200,100])
    assert result['status']!='normalized_reference'


def test_superseded_gold_cannot_be_exported():
    from auto_annotation_tool.gui.z3_goldpack_ui import is_gold_export_eligible_data
    assert not is_gold_export_eligible_data(dict(status='perfect',gold_state={'approved':True},annotation_selection={'active':False}))


def test_presentation_does_not_reclassify_an_accepted_supplier_reference():
    from auto_annotation_tool.gui.z3_review_runtime import accept_external_character_reference
    from auto_annotation_tool.gui.z3_goldpack_ui import ensure_plate_source_metadata
    data=dict(crop_identity_sha256='a'*64,source_geometry_hash='b'*64,plate_image_width=100,plate_image_height=30,characters=[dict(character='A',bbox=[10,5,20,25],source_kind='uc3m')],gold_state={'approved':False,'candidate':False,'excluded':False})
    accept_external_character_reference(data,revision_id='AZR-proof',payload_sha256='c'*64,provider='uc3m')
    before=copy.deepcopy(data)
    assert not ensure_plate_source_metadata(object(),data)
    assert data==before


def test_manual_text_survives_external_geometry_selection():
    manual=plate();manual['attributes'].update(ground_truth_text='OUR',ground_truth_source='manual_z3',GT_reference_trust='3',GT_reference_provider='recovered_manual')
    external=plate(11,'PROVIDER')
    result=merge_reference_scenes([dict(provider='uc3m',plates=[manual]),dict(provider='model',plates=[external])],[200,100])
    p=result['plates'][0]
    assert p['attributes']['ground_truth_text']=='OUR'
    assert json.loads(p['attributes']['reference_selection'])['GT']=='recovered_manual'


def test_reviewed_at_does_not_promote_ocr_text_or_predicted_characters():
    own=plate(10,'OCR',[dict(char='X',bbox=[11,11,20,29])]);own['attributes']['ground_truth_source']='ocr'
    supplier=plate(11,'PROVIDER',[dict(char='A',bbox=[12,11,20,29])])
    result=merge_reference_scenes([dict(provider='native_project_approved',historical_approval={'approved':True},plates=[own]),dict(provider='uc3m',plates=[supplier])],[200,100])
    p=result['plates'][0]
    assert p['quad']==own['quad'] and p['attributes']['ground_truth_text']=='PROVIDER'
    assert p['characters']==supplier['characters']
    alone=merge_reference_scenes([dict(provider='native_project_approved',historical_approval={'approved':True},plates=[own])],[200,100])['plates'][0]
    assert not alone['attributes'].get('ground_truth_text')
    assert alone['attributes']['unverified_ground_truth_proposal']=='OCR'


def test_operator_approval_resolves_older_import_conflict():
    imported=[dict(provider='recovered',historical_approval={'old':True},plates=[plate(x)]) for x in (10,12)]
    old=merge_reference_scenes(imported,[200,100])
    selected=plate(11);selected['attributes']['reference_selection']=old['plates'][0]['attributes']['reference_selection']
    chosen=dict(provider='native_project_approved',historical_approval={'approved':True},plates=[selected])
    result=merge_reference_scenes(imported+[chosen],[200,100])
    assert result['ready'] and result['plates'][0]['quad']==selected['quad']


def test_photo_approval_does_not_hide_an_additional_plate():
    from auto_annotation_tool.data_models import Detection,ImageAnnotation
    from auto_annotation_tool.gui.z2_manifest_runtime import _annotation_covered_by_approved_snapshot
    q=plate()['quad'];snapshot={'plates':[{'polygon':q}]}
    ann=ImageAnnotation('a.jpg',200,100,[Detection('plate',1,(10,10,70,30),polygon=q)])
    assert _annotation_covered_by_approved_snapshot(ann,snapshot)
    ann.detections.append(Detection('plate',1,(100,10,160,30),polygon=plate(100)['quad']))
    assert not _annotation_covered_by_approved_snapshot(ann,snapshot)


def test_reviewed_reference_is_independent_from_ready_and_split(tmp_path):
    import hashlib
    from PIL import Image
    from auto_annotation_tool.project_resource_import import _verified_recovery_approval
    from auto_annotation_tool.campaign_image_identity import ImageHashIndex
    Image.new('RGB',(200,100),'green').save(tmp_path/'photo.png')
    (tmp_path/'approved.txt').write_text('0 .2 .2 .3 .2')
    info=dict(width=200,height=100,exif_orientation=1)
    approval=dict(width=200,height=100,plates=[dict(polygon=plate()['quad'],attributes={'manually_edited':'true'})])
    record=dict(source_image_path='photo.png',source_sha256=hashlib.sha256((tmp_path/'photo.png').read_bytes()).hexdigest(),approved_label_path='approved.txt',approval=approval,image_info=info,approved_image_info=info,ready=None,exclusion_reasons=['protected_split'],binding='approved_original_corner_indices_preserved__legacy_export_vertex_permutation_proved')
    (tmp_path/'RECOVERY_MANIFEST.jsonl').write_text(json.dumps(record))
    entries={p.name:dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in (tmp_path/'photo.png',tmp_path/'approved.txt',tmp_path/'RECOVERY_MANIFEST.jsonl')}
    (tmp_path/'TRANSFER_SHA256.json').write_text(json.dumps(entries))
    index=ImageHashIndex(tmp_path/'cache.json')
    assert _verified_recovery_approval(tmp_path,record,index)==approval
    assert record['exclusion_reasons']==['protected_split'] and record['ready'] is None
    unknown=dict(record,binding='unknown_identity')
    assert _verified_recovery_approval(tmp_path,unknown,index) is None


def test_unapproved_manual_draft_is_preserved_without_auto_acceptance():
    result=merge_reference_scenes([dict(provider='uc3m',plates=[plate()]),dict(provider='native_project_approved',review_pending=True,plates=[plate(11)])],[200,100])
    assert result['plates'][0]['quad']==plate(11)['quad']
    assert not result['ready'] and not result['plates'][0]['reference_accepted']


def test_az_geometry_identity_wins_over_disagreeing_supplier_labels():
    import sqlite3
    from contextlib import contextmanager
    from types import SimpleNamespace
    from auto_annotation_tool.project_resource_import import _select_existing_az_objects
    connection=sqlite3.connect(':memory:')
    connection.execute('CREATE TABLE project_crop_az(project_id,crop_id,effective_status)')
    connection.executemany('INSERT INTO project_crop_az VALUES(?,?,?)',[('P','ours','approved'),('P','supplier','accepted_external_reference')])
    @contextmanager
    def transaction():
        with connection:yield connection
    sha='a'*64;own=plate();supplier=plate(11,characters=[{'char':'X','bbox':[12,11,20,29]}]);supplier['quad']=None
    row=dict(annotation_alternatives=[dict(provider='recovered',plates=[own]),dict(provider='wasilewski',plates=[supplier])])
    az=dict(own=dict(crop_id='ours',source_file_sha256=sha,source_annotation_id='plate-ann-old',characters=[{'character':'A'}],gold_state={'approved':True},append_provenance={'package_id':'recovered-test'}),provider=dict(crop_id='supplier',source_file_sha256=sha,source_annotation_id='wasilewski:0',characters=[{'character':'X'}],gold_state={'approved':False},append_provenance={'package_id':'wasilewski-test'}))
    result=dict(AZ_objects_with_selection=0,AZ_superseded=0)
    _select_existing_az_objects(SimpleNamespace(database=SimpleNamespace(transaction=transaction)),'P',az,{sha:row},result)
    assert az['own']['annotation_selection']['active'] is True
    assert az['provider']['annotation_selection']['active'] is False
    assert az['own']['characters']==[{'character':'A'}]


def test_full_manual_text_can_identify_one_incomplete_supplier_reference():
    from auto_annotation_tool.project_resource_import import _unique_partial_manual_match
    supplier=plate(characters=[{'char':c,'bbox':[12+i*8,11,18+i*8,29]} for i,c in enumerate('T04')])
    assert _unique_partial_manual_match([supplier],[plate()],'NT04')==[supplier]
    assert not _unique_partial_manual_match([supplier,copy.deepcopy(supplier)],[plate()],'NT04')
    assert not _unique_partial_manual_match([supplier],[plate(100)],'NT04')
    assert not _unique_partial_manual_match([supplier],[plate()],'XYT04')


def test_operator_can_select_a_retained_alternative_without_changing_annotations():
    import sqlite3
    from contextlib import contextmanager
    from types import SimpleNamespace
    from auto_annotation_tool.registry.pz2_revision_registry import choose_external_az_version
    connection=sqlite3.connect(':memory:');connection.row_factory=sqlite3.Row
    connection.execute('CREATE TABLE project_crop_az(project_id,crop_id,az_revision_id,effective_status)')
    connection.executemany('INSERT INTO project_crop_az VALUES(?,?,?,?)',[('P','A','RA','approved'),('P','B','RB','superseded_by_reference')])
    @contextmanager
    def transaction():
        with connection:yield connection
    registry=SimpleNamespace(initialize=lambda:None,database=SimpleNamespace(transaction=transaction))
    metadata={key:dict(crop_id=key,source_file_sha256='a'*64,az_reuse={'az_revision_id':'R'+key},characters=[{'character':key}],gold_state={'approved':key=='A','excluded':False},annotation_selection=dict(object_id='object',active=key=='A',selected_crop='A')) for key in ('A','B')}
    before=copy.deepcopy(metadata)
    changed=choose_external_az_version(registry,metadata,'B',project_id='P')
    assert metadata==before
    assert changed['B']['annotation_selection']['active'] and not changed['A']['annotation_selection']['active']
    assert changed['B']['annotation_selection']['operator_choice']
    for key in before:
        assert changed[key]['characters']==before[key]['characters']
        assert changed[key]['gold_state']==before[key]['gold_state']
