"""Q8 completion: comparable overlays, honest qualification and read-only evidence export."""
import copy,json,sqlite3
from pathlib import Path
import pytest
from PIL import Image
from auto_annotation_tool.ranking.e2e_case_evidence import Q8ReviewStore,q8_outcome,q8_needs_cause,q8_review_directory,cases
from auto_annotation_tool.ranking.e2e_case_images import q8_overlay_geometry
from auto_annotation_tool.training.research_answers import export_answers,verify_export
from auto_annotation_tool.training.run_evidence import file_sha
from test_q8_simple_review import context,review_ui
from test_research_graph import graph_for


def shapes():
    gt=dict(bbox=[10,10,90,35],quad=[[10,10],[90,11],[89,35],[11,34]],pose_eligible=True)
    mt=dict(mt=dict(bbox=[12,12,92,37],keypoints=[[12,12],[92,13],[91,37],[13,36]]),rectification={'status':'RECTIFIED'})
    return gt,mt


def test_default_draws_only_two_comparable_recorded_quads():
    gt,mt=shapes();before=copy.deepcopy((gt,mt));g=q8_overlay_geometry(gt,mt,(200,100))
    assert g['mode']=='QUAD_PAIR' and len(g['primary'])==2 and not g['additional']
    assert [p['coordinates'] for p in g['primary']]==[gt['quad'],mt['mt']['keypoints']]
    assert (gt,mt)==before and not g['coordinates_modified']
    detailed=q8_overlay_geometry(gt,mt,(200,100),details=True)
    assert len(detailed['primary'])==2 and [p['kind'] for p in detailed['additional']]==['bbox','bbox']


@pytest.mark.parametrize('failure',['missing_mt_quad','invalid_mt_quad','unqualified_gt'])
def test_bbox_fallback_is_explicit_and_invalid_geometry_remains_available(failure):
    gt,mt=shapes()
    if failure=='missing_mt_quad':mt['mt']['keypoints']=None;mt['rectification']['status']='QUAD_INVALID'
    if failure=='invalid_mt_quad':mt['mt']['keypoints']=[[10,10],[90,35],[90,10],[10,35]]
    if failure=='unqualified_gt':gt['pose_eligible']=False;gt['geometry_issue']='GT_CORNER_ORDER_REVERSED'
    before=copy.deepcopy((gt,mt));g=q8_overlay_geometry(gt,mt,(200,100),details=True)
    assert g['mode']=='BBOX_PAIR' and len(g['primary'])==2 and all(p['kind']=='bbox' for p in g['primary'])
    assert 'ramka bbox' in g['legend'] and 'niekwalifikowany' in g['legend']
    assert (gt,mt)==before
    if failure=='unqualified_gt':assert next(p for p in g['additional'] if p['role']=='GT')['coordinates']==gt['quad']
    if failure=='missing_mt_quad':assert not any(p['role']=='MT' and p['kind']=='quad' for p in g['additional'])


def test_no_match_does_not_invent_other_side_or_a_quad():
    gt,mt=shapes();g=q8_overlay_geometry(gt,None,(200,100));assert len(g['primary'])==1 and g['primary'][0]['role']=='GT'
    g=q8_overlay_geometry(None,mt,(200,100));assert len(g['primary'])==1 and g['primary'][0]['role']=='MT'
    assert 'Brak przypisanej tablicy' in g['legend']


def all_cases(tmp_path):
    report,index,folder=context(tmp_path);d=json.loads(index.read_text('utf-8'));selected=cases(report,pair='MT-DAY__MZ-DAY')
    d['cases']=[dict(case_id=f'Q8-{i:02}',pair=r['pair'],scene_sha256=r['scene_sha256'],plate_id=r['plate_id'],prediction_index=r.get('prediction_index'),prediction=r['prediction'],gt=(r.get('scoring') or {}).get('ground_truth')) for i,r in enumerate(selected,1)]
    index.write_text(json.dumps(d),encoding='utf-8');return report,index,folder


def test_correct_unreadable_fp_and_missing_evidence_stay_distinct(tmp_path):
    report,index,folder=all_cases(tmp_path);before=copy.deepcopy(report);store=Q8ReviewStore(index,folder,report)
    rev=store.rate('Q8-01','UNREADABLE',revision=0)['revision']
    assert store.snapshot()['answers']['Q8-01']['cause']=='NOT_APPLICABLE'
    with pytest.raises(ValueError):store.rate('Q8-02','CLEAR',revision=rev)
    rev=store.rate('Q8-02','DIFFICULT','IMAGE_QUALITY',revision=rev)['revision']
    rev=store.rate('Q8-05','CLEAR',revision=rev)['revision']
    assert store.snapshot()['answers']['Q8-05']['cause']=='NOT_EVALUABLE'
    assert not q8_needs_cause(store.rows['Q8-05'])
    with pytest.raises(ValueError):store.rate('Q8-06','CLEAR',revision=rev)
    store.rate('Q8-06','CLEAR','CHARACTERS',revision=rev)  # The operator is not forced to choose detection.
    summary=store.summary();assert summary['text_denominator']==4 and summary['cause_denominator']==2
    assert len(summary['outcomes']['CORRECT'])==1 and len(summary['outcomes']['ERROR'])==3 and len(summary['outcomes']['FP'])==2
    assert summary['causes']['CHARACTERS']==['Q8-06'] and report==before
    assert q8_outcome(dict(record_kind='GT',readable=True,scoring=None))=='UNKNOWN_EVIDENCE'
    assert q8_outcome(dict(record_kind='GT',readable=False,scoring=None))=='UNREADABLE_GT'


def test_existing_legacy_answers_are_preserved_and_readonly_does_not_write(tmp_path):
    report,index,folder=context(tmp_path);store=Q8ReviewStore(index,folder,report)
    with sqlite3.connect(store.path) as db:
        db.execute("INSERT INTO events(operation,case_id,readability,cause) VALUES ('RATE','Q8-01','CLEAR','UNKNOWN')")
        db.execute("INSERT INTO answers VALUES ('Q8-01','CLEAR','UNKNOWN',1)")
    before=store.path.read_bytes();reader=Q8ReviewStore(index,folder,report,readonly=True);s=reader.summary();payload=reader.export_snapshot()
    assert s['answers']['Q8-01']['cause']=='UNKNOWN' and s['legacy_inapplicable_causes']==['Q8-01'] and s['causes']['UNKNOWN']==[]
    assert payload['records'][0]['assessment']['cause']=='UNKNOWN' and not payload['records'][0]['cause_applicable']
    with pytest.raises(PermissionError):reader.rate('Q8-02','CLEAR','UNKNOWN',revision=1)
    with pytest.raises(PermissionError):reader.undo(revision=1)
    assert store.path.read_bytes()==before
    missing=tmp_path/'absent_reviews';empty=Q8ReviewStore(index,missing,report,readonly=True)
    assert not empty.summary()['database_present'] and not missing.exists()


def test_overlay_toggle_preserves_zoom_pan_and_pending_choice(review_ui):
    root,w,p,*_=review_ui;p.q8_show_case('Q8-02');root.update();p.q8_readability_buttons['DIFFICULT'].invoke();root.update()
    c=p.scene_canvas;c.zoom_level=2.;c.pan_data.update(x=-30.,y=-20.);c._update_display();root.update()
    before=(c.zoom_level,c.pan_data['x'],c.pan_data['y']);p.q8_overlay_details.set(True);p.q8_render_current(preserve_view=True);root.update()
    assert (c.zoom_level,c.pan_data['x'],c.pan_data['y'])==before
    assert p.q8_readability=='DIFFICULT' and p.q8_store.summary()['rated']==0 and p.q8_rendered
    assert c.show_info
    p.q8_overlay_details.set(False);p.q8_render_current(preserve_view=True);root.update()
    assert not c.show_info and not c.find_withtag('info')


def test_missing_crop_still_shows_photo_and_two_choice_workflow(review_ui):
    root,w,p,report,index,folder,patch=review_ui
    patch.setattr('auto_annotation_tool.ranking.e2e_case_images.render_case',lambda *a,**k:(Image.new('RGB',(640,480),'navy'),None,'Brak wycinka',{'inference_performed':False}))
    p.q8_show_case('Q8-03');root.update();assert p.q8_rendered and p.scene_canvas.original_image and p.crop_canvas.original_image is None
    assert any(p.crop_canvas.type(i)=='text' for i in p.crop_canvas.find_all())
    p.q8_readability_buttons['CLEAR'].invoke();assert p.q8_store.summary()['rated']==0
    p.q8_cause_buttons['UNKNOWN'].invoke();assert p.q8_store.summary()['rated']==1


def test_q8_export_includes_assessments_figures_and_leaves_other_questions_untouched(tmp_path,monkeypatch):
    graph,sources=graph_for(tmp_path);review_root=tmp_path/'review_fixture';review_root.mkdir();report,index,folder=context(review_root)
    sources['campaign']=report;sources['verified_mz']=None;sources['paths']['repo_root']=str(tmp_path)
    eid='q8-index';graph['evidence'][eid]=dict(id=eid,source_path=str(index.resolve()),sha256=file_sha(index),actual_sha256=file_sha(index),status='AVAILABLE',method='DIRECT_RECORD',record=None,unit='selected case',numerator=None,denominator=3,reason='')
    graph['nodes']['closure:q8']=dict(id='closure:q8',kind='artifact',title='Q8 fixture',group='Przykłady',summary='Test-only cases',steps=[],details={'cases':[1,2,3]},evidence=[eid],actions=[dict(kind='q8_review',args=dict(review_index=str(index.resolve())),evidence=[eid],available=True)])
    store=Q8ReviewStore(index,q8_review_directory(tmp_path,index),report);state=store.rate('Q8-01','CLEAR',revision=0);store.rate('Q8-02','DIFFICULT','UNKNOWN',revision=state['revision'])
    before=copy.deepcopy(graph);db_before=store.path.read_bytes()
    def render(*a,**kw):
        return Image.new('RGB',(40,20),'navy'),Image.new('RGB',(20,5),'white'),'TEST FIXTURE crop',dict(geometry={'legend':'TEST FIXTURE GT / MT'},inference_performed=False)
    monkeypatch.setattr('auto_annotation_tool.ranking.e2e_case_images.render_case',render)
    out=export_answers(graph,sources,tmp_path/'exports',copy_sources=False);assert verify_export(out)['questions']==12
    exported=json.loads((out/'questions.json').read_text('utf-8'));payload=exported[7]['operator_review']
    assert payload['summary']['rated']==2 and payload['summary']['cause_denominator']==1 and payload['illustrations']
    assert all(exported[i]==before['questions'][i] for i in range(12) if i!=7)
    assert graph==before and store.path.read_bytes()==db_before
    assert 'Osobna ocena jakościowa' in (out/'01_ODPOWIEDZI_DO_PROMOTORA.md').read_text('utf-8')
    markdown=(out/'04_Q8_OCENY_OPERATORA.md').read_text('utf-8')
    assert '| Warstwa | Wynik / wskazanie | Liczba | Mianownik |\n|---|---|---:|---:|\n| Scoring' in markdown
    image=out/payload['illustrations'][0]['scene'];image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='SHA_MISMATCH|FIGURE_CHANGED'):verify_export(out)
