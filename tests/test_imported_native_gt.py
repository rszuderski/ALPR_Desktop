import copy
import json
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import pytest

from auto_annotation_tool.plate_ground_truth import (
    character_reference_text,materialize_external_plate_gt,plate_text_reference,
    full_plate_ground_truth,ground_truth_reference_metadata,set_plate_ground_truth,
)
from auto_annotation_tool.gt_pack import ALPRGTPack,merge_gt_packs
from auto_annotation_tool.gui.resource_list_presentation import matches


def chars(text,y=10):
    return [dict(character=c,bbox=[i*12,y,i*12+8,y+12]) for i,c in enumerate(text)]


def test_uc3m_working_text_masks_metadata_and_manual_priority():
    a=dict(source_provider='uc3m',external_text_reference='1*35JX*',external_character_boxes=json.dumps(chars('135JX')))
    assert materialize_external_plate_gt(a)
    assert a['ground_truth_text']=='135JX'
    assert a['ground_truth_masked_positions']=='[1, 6]'
    assert plate_text_reference(a)==('partial','1*35JX*')
    assert full_plate_ground_truth(a)==''
    assert not materialize_external_plate_gt(a)
    set_plate_ground_truth(a,'135JX')
    assert plate_text_reference(a)[0]=='partial'
    set_plate_ground_truth(a,'WA1234')
    before=copy.deepcopy(a)
    assert not materialize_external_plate_gt(a) and a==before
    assert full_plate_ground_truth(a)=='WA1234'


def test_wasilewski_detect_reading_order_one_two_and_ambiguous():
    assert character_reference_text(list(reversed(chars('WX123'))))==('WX123','','single_row')
    tilted=chars('WX123')
    for i,c in enumerate(tilted):c['bbox'][1]+=i*8;c['bbox'][3]+=i*8
    assert character_reference_text(tilted)==('WX123','','single_row')
    assert character_reference_text(chars('WX')+chars('123',30))==('WX123','','two_row')
    a={'source_provider':'wasilewski'}
    materialize_external_plate_gt(a,characters=chars('WX')+chars('123',30))
    assert a['ground_truth_text']=='WX123' and a['ground_truth_derivation']=='provider_detect_reading_order'
    bad=chars('AB');bad[1]['bbox']=bad[0]['bbox']
    a={'source_provider':'wasilewski'}
    materialize_external_plate_gt(a,characters=bad)
    assert 'ground_truth_text' not in a and plate_text_reference(a)[0]=='ambiguous'


def test_partial_gt_pack_is_portable_and_metadata_revisions_are_immutable(tmp_path):
    pack=ALPRGTPack.create(tmp_path/'one.alprgt')
    sha='a'*64
    a=dict(source_provider='uc3m',external_text_reference='1*35JX*')
    materialize_external_plate_gt(a)
    with pack.batch_updates():
        pack.add_image(tmp_path/'does-not-need-decoding.jpg',indexed_identity=dict(source_file_sha256=sha,width=100,height=100))
        pack.ensure_plate(image_id='img-sha256-'+sha,plate_id='plate-one',polygon=[[0,0],[90,0],[90,40],[0,40]])
        first=pack.set_ground_truth('plate-one','135JX',source='external_reference',reference_metadata=ground_truth_reference_metadata(a))
    target=merge_gt_packs([pack.root],tmp_path/'two.alprgt')
    state=target.resolve_ground_truth('plate-one')
    assert state['text']=='135JX' and state['reference_metadata']['ground_truth_completeness']=='partial'
    target.set_ground_truth('plate-one','135JX',source='manual_z2',reference_metadata={'ground_truth_completeness':'full'})
    assert target.get_revision(first['revision_id'])==first
    assert target.resolve_ground_truth('plate-one')['reference_metadata']['ground_truth_completeness']=='full'


def test_search_matches_native_visible_gt_and_photo_name(monkeypatch):
    from auto_annotation_tool.gui import resource_list_presentation as ui
    class V:
        def __init__(self,value):self.value=value
        def get(self):return self.value
    host=SimpleNamespace(_resource_list_filters=[V('135jx'),V('Wszystkie'),V('Wszystkie'),V('Wszystkie')])
    monkeypatch.setattr(ui,'describe',lambda *a,**kw:(('AT','00110.jpg','UC3M','test'),{}))
    rec=SimpleNamespace(detections=[SimpleNamespace(attributes={'ground_truth_text':'135JX'})])
    assert matches(host,rec)
    host._resource_list_filters[0].value='00110'
    assert matches(host,rec)
    host._resource_list_filters[0].value='unmatched'
    assert not matches(host,rec)


def test_z3_checks_visible_signs_without_reporting_complete_ocr():
    from auto_annotation_tool.gui import z3_preview_metadata_runtime as runtime
    from auto_annotation_tool.plate_ground_truth import trusted_character_gt
    a={'source_provider':'uc3m','external_text_reference':'1*35JX*'}
    materialize_external_plate_gt(a)
    host=SimpleNamespace(_characters_to_text=lambda records,**kw:''.join(r['character'] for r in records),
        _preview_uses_plate_gt_contract=lambda data:True,_get_preview_ground_truth_text=lambda data:data['ground_truth_text'],
        _is_exportable_character_record=lambda record:True,_preview_layout_separator_conflicts_with_chars=lambda *args:False)
    data=dict(a,source_annotation_id='uc3m:0')
    assert trusted_character_gt(data)
    validated=runtime._build_raw_detection_validation(host,data,chars('135JX'))
    assert validated['status']=='perfect' and validated['expected_char_count']==5
    assert validated['ocr_reference_complete'] is False and validated['exact_plate_match'] is None
    assert validated['reference_scope']=='visible_characters'


def test_native_plate_id_precedes_provider_local_id_in_z3():
    from auto_annotation_tool.gui.z3_plate_gt_runtime import _plate_id
    assert _plate_id({'source_annotation_id':'uc3m:0','plate_annotation_id':'plate-ann-unique'})=='plate-ann-unique'


@pytest.mark.parametrize('shape',['polygon','box'])
def test_in_place_integration_preserves_az_split_and_plate_identity(tmp_path,monkeypatch,shape):
    from auto_annotation_tool import project_resource_import as adapter
    sha='a'*64;root=tmp_path;state=root/'_campaign_state';state.mkdir()
    attrs=dict(source_sha256=sha,source_image_id='img-sha256-'+sha,plate_annotation_id='plate-test',source_provider='uc3m',external_text_reference='1*35JX*',external_character_boxes=json.dumps(chars('135JX')))
    xml=root/'_staging/auto_annotations/project_resources/annotations.xml';xml.parent.mkdir(parents=True)
    el=ET.Element('annotations');im=ET.SubElement(el,'image',name=sha+'.jpg',width='100',height='100');poly=ET.SubElement(im,'polygon',label='plate',points='0,0;90,0;90,40;0,40')
    for k,v in attrs.items():ET.SubElement(poly,'attribute',name=k).text=v
    if shape=='box':
        poly.tag='box';poly.attrib.pop('points');poly.attrib.update(xtl='0',ytl='0',xbr='90',ybr='40')
    ET.ElementTree(el).write(xml)
    row=dict(source_identity_sha256=sha,name=sha+'.jpg',width=100,height=100,assigned_split='test',protected_train=True,external_annotation={})
    manifest={'selected_images':[row]};mp=state/'manifest.json';mp.write_text(json.dumps(manifest));ap=state/'approved.json'
    accepted=dict(source_image_id='img-sha256-'+sha,plates=[dict(polygon=[[0,0],[90,0],[90,40],[0,40]],attributes={'plate_annotation_id':'plate-approved-old'})])
    ap.write_text(json.dumps({'entries':{'one':accepted}}))
    meta=root/'3_cropped_characters/project_resources/metadata.json';meta.parent.mkdir(parents=True)
    record=dict(plate_attributes=attrs,characters=chars('135JX'),status='perfect',source_gt_revision_id='previous',gold_state={'approved':True})
    meta.write_text(json.dumps({'crop-one':record}))
    manager=SimpleNamespace(get_active_project_name=lambda:'P',get_project_root_dir=lambda p:root,get_project_state_dir=lambda:state,load_ingest_manifest=lambda:copy.deepcopy(manifest),get_step2_staging_run=lambda:'',get_iteration_artifact_bundle=lambda **kw:{},get_current_iteration_num=lambda:1,get_ingest_manifest_path=lambda:mp,get_plate_approved_set_path=lambda p:ap,_ingest_manifest_cache={})
    monkeypatch.setattr(adapter,'resource_summary',lambda *a,**kw:{'photographs':1})
    result=adapter.materialize_project_text_references(manager)
    updated=json.loads(meta.read_text())['crop-one']
    assert updated['ground_truth_text']=='135JX' and updated['ground_truth_completeness']=='partial'
    assert all(updated[k]==record[k] for k in ('characters','status','gold_state'))
    assert updated['source_gt_revision_id'].startswith('rev-sha256-')
    assert json.loads(mp.read_text())['selected_images'][0]==row
    assert result['GT_integration']['counts']=={'partial':1}
    tree=ET.parse(xml);values={a.get('name'):a.text for a in tree.findall('.//attribute')}
    assert values['plate_annotation_id']=='plate-test' and values['ground_truth_text']=='135JX'
    approved_attrs=json.loads(ap.read_text())['entries']['one']['plates'][0]['attributes']
    assert approved_attrs['plate_annotation_id']=='plate-approved-old'
    assert approved_attrs['ground_truth_text']=='135JX' and approved_attrs['ground_truth_completeness']=='partial'
    pack=ALPRGTPack.open(state/'ground_truth/current_work.alprgt')
    assert pack.resolve_ground_truth('plate-approved-old')['text']=='135JX'
    xml_bytes=xml.read_bytes();approved_bytes=ap.read_bytes()
    revisions=len(pack.list_revisions())
    resumed=adapter.materialize_project_text_references(manager)
    assert xml.read_bytes()==xml_bytes and ap.read_bytes()==approved_bytes
    assert len(pack.list_revisions())==revisions
    assert resumed['GT_integration']['changed'].get('XML_plates',0)==0
