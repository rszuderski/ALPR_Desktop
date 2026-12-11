import json
from auto_annotation_tool.training.external_annotations import parse_uc3m,prepare_mz
from auto_annotation_tool.data_models import Detection,ImageAnnotation
from auto_annotation_tool.gui.z2_auto_run_result import merge_plate_proposals
from auto_annotation_tool.gui.z2_gt_readiness import plate_geometry_valid


def test_polygon_is_reference_even_without_pose_quad_and_characters_survive():
    raw=dict(imageWidth=200,imageHeight=100,lps=[dict(lp_id='AD-A*B',poly_coord=[[10,10],[100,10],[110,25],[90,40],[10,40]],characters=[dict(char_id='A',bbox_coord=[[12,12],[24,35]]),dict(char_id='B',bbox_coord=[[60,12],[75,35]])])])
    scene=parse_uc3m(raw,[200,100],image_name='test.jpg');plate=scene['plates'][0]
    assert plate['quad'] is None and plate['raw_quad']==raw['lps'][0]['poly_coord']
    assert plate['bbox']==[10,10,110,40] and len(plate['characters'])==2
    trace,boxes=prepare_mz(plate,[200,100])
    assert trace['profile']=='bbox_crop' and trace['pose_reference'] is False
    assert len(boxes)==2 and plate['source_text']=='A*B'
    assert not plate_geometry_valid(dict(bbox=plate['bbox'],attributes=dict(source_provider='uc3m',external_geometry_issues=json.dumps(plate['mz_issues']))))


def test_rectification_outside_crop_uses_source_envelope_without_clipping():
    plate=dict(quad=[[20,20],[80,20],[80,40],[20,40]],bbox=[20,20,80,40],raw_quad=[[20,20],[80,20],[80,40],[20,40]],layout='single_row',layout_source='provider',mz_issues=[],characters=[dict(source_index=0,class_id=10,bbox=[18,21,30,39])])
    trace,boxes=prepare_mz(plate,[100,100])
    assert trace['profile']=='bbox_crop' and trace['crop_rectangle'][0]==18
    assert boxes[0]['source_bbox']==[18,21,30,39]


def test_auto_merge_keeps_undetected_objects_source_identity_and_az():
    attrs=dict(source_annotation_id='uc3m:1',external_character_boxes='source',source_sha256='a'*64)
    old=ImageAnnotation('a.jpg',200,100,[Detection('plate',1,(10,10,80,40),attributes=attrs),Detection('plate',1,(110,10,180,40),attributes=dict(manually_edited='true'))])
    prediction=ImageAnnotation('a.jpg',200,100,[Detection('plate',.9,(9,9,81,41),polygon=[[10,10],[80,10],[80,40],[10,40]]),Detection('plate',.8,(10,60,80,90))])
    result=merge_plate_proposals(old,prediction)
    assert len(result.detections)==3
    assert result.detections[0].bbox==old.detections[0].bbox and result.detections[0].polygon is None
    assert result.detections[0].attributes['external_character_boxes']=='source'
    assert result.detections[0].attributes['source_annotation_id']=='uc3m:1'
    assert result.detections[1]==old.detections[1]
    assert result.detections[2].attributes['auto_proposal']=='true'
    assert 'auto_pose_proposal' not in old.detections[0].attributes


def test_native_cvat_reader_keeps_plate_bbox_and_source_order(tmp_path):
    from types import SimpleNamespace
    from auto_annotation_tool.gui.z2_preview_workflow import _parse_cvat_preview_annotations
    path=tmp_path/'annotations.xml'
    path.write_text('''<annotations><image name="a.jpg" width="200" height="100">
    <box label="plate" xtl="110" ytl="10" xbr="180" ybr="40"><attribute name="source_annotation_id">uc3m:1</attribute><attribute name="external_character_boxes">[]</attribute></box>
    <polygon label="plate" points="10,10;80,10;80,40;10,40"><attribute name="source_annotation_id">uc3m:0</attribute></polygon>
    </image></annotations>''')
    host=SimpleNamespace(_bbox_from_polygon=lambda q:(min(p[0] for p in q),min(p[1] for p in q),max(p[0] for p in q),max(p[1] for p in q)))
    records=_parse_cvat_preview_annotations(host,path)
    assert len(records[0].detections)==2
    assert [d.attributes['source_annotation_id'] for d in records[0].detections]==['uc3m:0','uc3m:1']
    assert records[0].detections[1].polygon is None


def test_accepting_pose_uses_native_manual_geometry_and_keeps_source_az():
    from types import SimpleNamespace
    from auto_annotation_tool.gui.z2_auto_run_result import accept_selected_proposal
    plate=Detection('plate',1,(10,10,80,40),attributes=dict(source_provider='wasilewski',source_annotation_id='wasilewski:1',external_character_boxes='source',auto_pose_proposal=json.dumps([[12,12],[78,12],[78,38],[12,38]])))
    ann=ImageAnnotation('a.jpg',200,100,[plate]);calls=[]
    host=SimpleNamespace(_get_preview_annotation=lambda:ann,_get_selected_plate_index_for_ann=lambda a:0,_get_plate_detections=lambda a:a.detections,
        _mark_preview_image_dirty=lambda *a,**k:calls.append('dirty'),_refresh_preview_canvas=lambda **k:None,_schedule_preview_post_interaction_refresh=lambda **k:None)
    accept_selected_proposal(host)
    assert plate.geometry['manual_edit'] and plate.attributes['external_character_boxes']=='source'
    assert json.loads(plate.attributes['geometry_before_pose_acceptance'])['bbox']==[10,10,80,40]
    assert plate.attributes['source_annotation_id']=='wasilewski:1'
    assert tuple(plate.bbox)==(12,12,78,38) and calls==['dirty']
