"""Mobile cards append to saved research evidence without changing other answers."""
import copy,json,hashlib
from pathlib import Path
from PIL import Image
from auto_annotation_tool.training.research_graph import attach_mobile_image_evidence
from auto_annotation_tool.training.research_answers import export_answers,verify_export
from auto_annotation_tool.ranking import mobile_tv_bbox_evidence as tv
from test_research_graph import graph_for
from test_mobile_image_path import sample_session


def test_append_cards_and_export_existing_twelve_answers(tmp_path,monkeypatch):
    graph,sources=graph_for(tmp_path);before=copy.deepcopy(graph);s=sample_session(tmp_path)
    args=dict(archive=str(s.path),archive_sha256=s.bundle.source_archive_sha256,selection=dict(frame_key='frame1',attempt_id='a1'))
    catalog=dict(schema='alpr.mobile.image_path_catalog.v1',sessions=[dict(args=args,selections=[args['selection']],experiment='F6',frames=1,original_bindings=0)])
    p=tmp_path/'catalog.json';p.write_text(json.dumps(catalog),encoding='utf-8');attach_mobile_image_evidence(graph,p)
    assert all(graph['nodes'][k]==v for k,v in before['nodes'].items())
    assert graph['relations']==before['relations']
    assert all(graph['questions'][i]==before['questions'][i] for i in range(12) if i+1 not in (8,10,11))
    assert all(graph['questions'][i-1]['mobile_image_node_ids'] for i in (8,10,11))
    monkeypatch.setattr(tv,'open_image_path_source',lambda args:dict(session=s,originals={}))
    monkeypatch.setattr(tv,'read_image_path_step',lambda *args:Image.new('RGB',(80,60),'navy'))
    out=export_answers(graph,sources,tmp_path/'exports',copy_sources=False)
    assert verify_export(out)['questions']==12
    text=(out/'01_ODPOWIEDZI_DO_PROMOTORA.md').read_text('utf-8')
    assert text.count('### Osobne dowody z toru mobilnego')==3
    packets=list((out/'sources').glob('mobile-images_*/image_paths.json'));assert len(packets)==1
    packet=json.loads(packets[0].read_text('utf-8'));assert packet['examples'][0]['case']['result']['displayed']==[]
    assert packet['examples'][0]['case']['result']['final_user_result'] is None
    (packets[0].parent/'01_camera.png').write_bytes(b'corrupt exported image')
    import pytest
    with pytest.raises(ValueError,match='SHA_MISMATCH'):verify_export(out)
