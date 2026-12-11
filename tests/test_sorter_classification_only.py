import json,sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image
from auto_annotation_tool.project_resource_import import receive_project_classification
from auto_annotation_tool.ranking.scene_classification import empty,from_sorter

def test_native_receiver_accepts_features_without_export_or_model_contract(tmp_path):
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'menadzer_obrazow'))
    from alpr_eval_sorter.session import SortingSession
    raw=tmp_path/'raw';raw.mkdir();Image.new('RGB',(16,12),'red').save(raw/'a.png')
    session=SortingSession.scan(raw,tmp_path/'sorter',[],material_purpose='classification',selection_mode='multilabel',tags=['noc'])
    try:
        sha=session.current['candidate_sha256'];session.toggle_tag('noc');session.flush();session._write_manifests()
        (raw/'scene_classification.json').write_text(json.dumps(empty([sha],['dzień'])),encoding='utf-8')
        sentinel=raw/'at_gt_az.bin';sentinel.write_bytes(b'protected annotation revision')
        manifest=session.output/'sorting_manifest.json'
        assert not session.draft['labels'] and not session.draft['exports']
        with pytest.raises(ValueError):from_sorter(manifest,[sha])
        assert receive_project_classification(SimpleNamespace(get_iteration_raw_dir=lambda:raw),manifest)==1
        data=json.loads((raw/'scene_classification.json').read_bytes())
        assert data['tags_by_sha256'][sha]==['noc'] and data['classification_by_sha256'][sha]=='REVIEWED'
        assert data['tag_catalog']==['dzień','noc']
        assert sentinel.read_bytes()==b'protected annotation revision'
    finally:session.close()


def test_frozen_projection_only_receives_reviewed_scope_and_preserves_local_edits(tmp_path):
    from auto_annotation_tool.ranking.scene_classification import FILENAME,read
    first,second,third=('a'*64,'b'*64,'c'*64)
    raw=tmp_path/'raw';frozen=tmp_path/'frozen';raw.mkdir();frozen.mkdir()
    for directory,hashes in [(raw,[first,second,third]),(frozen,[first,second])]:
        (directory/FILENAME).write_text(json.dumps(empty(hashes,['noc'])),encoding='utf-8')
    outgoing=tmp_path/'sorting_manifest.json'
    outgoing.write_text(json.dumps(dict(schema='alpr.eval_sorting_manifest.v2',material_purpose='classification',
        tag_scope='photograph',tag_catalog=['noc'],classification_population_sha256=[first,second,third],
        classification_by_sha256={first:'REVIEWED',second:'REVIEWED'},tags_by_sha256={first:['noc'],second:[]})),encoding='utf-8')
    ctx=dict(final_set={first,second},binding=dict(frozen_material=str(frozen)),frozen_rows={sha:dict(source_file_sha256=sha) for sha in (first,second)})
    owner=SimpleNamespace(get_iteration_raw_dir=lambda:raw)
    def receive(shas):return receive_project_classification(owner,outgoing,scope_sha256=shas,frozen_context=ctx)
    assert receive([second,third])==1
    assert read(frozen/FILENAME)['classification_by_sha256']=={second:'REVIEWED'}
    assert receive([first])==1
    local=read(frozen/FILENAME);local['tags_by_sha256'][second]=['noc']
    (frozen/FILENAME).write_text(json.dumps(local),encoding='utf-8')
    with pytest.raises(ValueError,match='inne zapisane cechy'):receive([second])
    assert read(raw/FILENAME)['tags_by_sha256'][second]==[]
