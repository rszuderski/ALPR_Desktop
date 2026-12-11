"""History stays a metadata projection: no inferred origins, fresh scan or GT edits."""
import copy,csv,json
from pathlib import Path
import pytest
from auto_annotation_tool.training import research_graph_sources as api
from auto_annotation_tool.ranking.eval396 import digest
from auto_annotation_tool.training.run_evidence import file_sha
from auto_annotation_tool.training.research_graph import build_graph
from auto_annotation_tool.training.research_answers import build_questions,export_answers,verify_export
from test_research_graph import graph_sources


def history_fixture(tmp_path,monkeypatch):
    state=graph_sources(tmp_path);root=tmp_path/'history';root.mkdir();paths={}
    def write(key,doc,suffix='.json'):
        p=root/(key+suffix);p.write_text(json.dumps(doc,ensure_ascii=False,indent=2) if suffix=='.json' else doc,encoding='utf-8');paths[key]=str(p);return p
    source=write('handoff','Fixture author declaration.', '.md')
    author=write('author',dict(schema='alpr.research_history_author.v1',method='AUTHOR_STATEMENT',source_file=str(source),source_sha256=file_sha(source),base_origin='Według autora: własne, internet, promotor i praca Wasilewskiego.',eval_origin='Według autora: Facebook.',base_training_and_migration='Według autora: druga maszyna i migracja.',historical_prescan_fallback=dict(total=8,eligible=5,excluded_model_overlap=1,duplicate_candidate=1,unreadable=1)))
    records=[dict(decision=d,candidate_sha256=str(i),bucket_name='') for i,d in enumerate(['unlabeled']*5+['excluded_model_overlap','duplicate_candidate','unreadable'])]
    session=write('session',dict(session_id='one',records=records,packages=[dict(models=[dict(model_id='MZ-fixture',role='character',source_scene_hash_count=1)])]))
    chosen=[dict(sha256=str(i),domain=d,file=d+'/'+str(i)+'.jpg') for i,d in [(0,'DAY'),(1,'NIGHT'),(2,'NIGHT')]]
    manifest_records=copy.deepcopy(records)
    for r,c in zip(manifest_records,chosen):r.update(decision='labeled',bucket_name=c['domain'],export_status='copied')
    manifest=write('manifest',dict(session_id='one',records=manifest_records,counts=dict(labeled=3,copied=3,buckets=dict(DAY=1,NIGHT=2))))
    write('draft',dict(session_id='one',session_sha256=file_sha(session),labels={str(i):r['domain'] for i,r in enumerate(chosen)},exports={str(i):dict(sha256=r['sha256'],bucket=r['domain']) for i,r in enumerate(chosen)}))
    mcsv=write('manifest_csv','sha256,bucket\n0,DAY\n1,NIGHT\n2,NIGHT\n','.csv')
    write('source_freeze',dict(total=3,day=1,night=2,files=[dict(sha256=r['sha256'],bucket=r['domain']) for r in chosen],audit_files={p.name:file_sha(p) for p in (session,manifest,mcsv)}))
    write('import','sha256,domain\n0,DAY\n1,NIGHT\n2,NIGHT\n','.csv');write('gt_sources',chosen)
    write('gt_freeze',dict(files={'source_inventory.json':digest(chosen)},freeze_fingerprint_sha256='logical-fingerprint',created_at_utc='2026-01-01T10:00:00Z',counts=dict(scenes=3,plates=4,approved=4,characters=20)))
    included=write('included',chosen[:2]);excluded=write('excluded',[dict(chosen[2],reason='TRAIN_EVAL_EXACT_SOURCE_SHA_OVERLAP')])
    write('selection',dict(files={included.name:file_sha(included),excluded.name:file_sha(excluded)},references=dict(parent_freeze_fingerprint_sha256='logical-fingerprint',parent_source_inventory_sha256=digest(chosen)),counts=dict(scenes=dict(ALL=2,DAY=1,NIGHT=1),plates=dict(ALL=dict(all=3,approved=3,excluded_unreadable=0))),excluded_source_count=1,not_a_gt_freeze=True,created_at_utc='2026-01-01T12:00:00Z',selection_fingerprint_sha256='selection-fingerprint'))
    write('pz2_history','Po naprawie i promocji 33 rekordów pakietu końcowy stan PZ2/AZ\n- records: `6`;\n- approved: `5`;\n- excluded: `1`;\n- pending: `0`;\n- az_revisions: `7`;','.md')
    write('pz3',dict(total_count=6,exportable_plate_count=5,exportable_char_count=30,perfect_count=6))
    write('mt_preparation','Saved preparation description.','.md');write('migration','Saved migration description.','.md')
    write('mt_assist',dict(plate_model_identity='fixture MT',result_total_plates=7,has_manual_edits=True));write('mz_assist',dict(model='fixture MZ',characters=40));write('extract',dict(plate_count=4))
    with (root/'MANIFEST_SHA256.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','sha256']);w.writeheader();w.writerow(dict(path=author.name,sha256=file_sha(author)))
    state['paths'].update(repo_root=str(tmp_path),history_author=str(author));monkeypatch.setattr(api,'history_paths',lambda root:{k:v for k,v in paths.items() if k not in {'author','handoff'}})
    return state,paths


def test_saved_counts_are_dynamic_and_no_photo_pool_is_opened(tmp_path,monkeypatch):
    state,paths=history_fixture(tmp_path,monkeypatch);before=copy.deepcopy(state['audit']);hashes={p:file_sha(p) for p in paths.values()};original=api.file_sha
    def metadata_only(p):
        assert Path(p).suffix.lower() not in {'.jpg','.jpeg','.png','.pt'}
        return original(p)
    monkeypatch.setattr(api,'file_sha',metadata_only);api.attach_preparation_history(state);h=state['preparation_history']
    assert h['scan']['total']==8 and h['scan']['eligible']==5 and h['manual']['total']==3
    assert h['scan']['individually_reviewed'] is None and h['scan']['experiment_contract'] is None
    assert h['scan']['models'][0]['role']=='character' and h['scan']['method']=='DIRECT_RECORD'
    assert h['pz2']['approved']==5 and h['pz2']['characters']==30 and h['pz2']['method']=='HISTORICAL_RECORD'
    assert h['selection']['counts']['scenes']['ALL']==2 and h['selection']['excluded_domains']=={'NIGHT':1}
    assert not h['issues'] and not h['photo_pool_rescanned'] and not h['complete_click_journal']
    assert state['audit']==before and all(file_sha(p)==sha for p,sha in hashes.items())
    # Canonical JSON digest is deliberately different from the physical file SHA.
    assert file_sha(paths['gt_sources'])!=json.loads(Path(paths['gt_freeze']).read_text())['files']['source_inventory.json']


def test_absent_scan_is_explicit_history_not_new_execution(tmp_path,monkeypatch):
    state,paths=history_fixture(tmp_path,monkeypatch);Path(paths['session']).unlink();api.attach_preparation_history(state);h=state['preparation_history']
    assert h['scan']['method']=='HISTORICAL_RECORD' and not h['checks']['scan']
    assert h['scan']['individually_reviewed'] is None and 'manual' not in h


@pytest.mark.parametrize('change,section,reason',[
    ('session_id','manual_to_frozen','HISTORY_SESSION_ID_MISMATCH'),
    ('draft_sha','manual_to_frozen','HISTORY_DRAFT_SESSION_SHA'),
    ('bucket','manual_to_frozen','HISTORY_MANUAL_SELECTION_MISMATCH'),
    ('copied','manual_to_frozen','HISTORY_MANIFEST_COUNT_MISMATCH'),
    ('parent','selection','HISTORY_PARENT_FREEZE_MISMATCH'),
    ('member','selection','HISTORY_SELECTION_MEMBER_SHA'),
    ('chronology','selection','HISTORY_GT_CHRONOLOGY'),
    ('pz2','pz2','HISTORY_PZ2_PZ3_COUNTS')])
def test_broken_evidence_is_not_promoted_to_verified(tmp_path,monkeypatch,change,section,reason):
    state,paths=history_fixture(tmp_path,monkeypatch)
    key={'session_id':'draft','draft_sha':'draft','bucket':'draft','copied':'manifest','parent':'selection','member':'included','chronology':'selection','pz2':'pz3'}[change]
    p=Path(paths[key]);d=json.loads(p.read_text('utf-8'))
    if change=='session_id':d['session_id']='another'
    elif change=='draft_sha':d['session_sha256']='wrong'
    elif change=='bucket':d['labels']['0']='NIGHT'
    elif change=='copied':d['counts']['copied']=4
    elif change=='parent':d['references']['parent_freeze_fingerprint_sha256']='wrong'
    elif change=='member':d[0]['sha256']='wrong'
    elif change=='chronology':d['created_at_utc']='2025-01-01T00:00:00Z'
    elif change=='pz2':d['exportable_plate_count']=6
    p.write_text(json.dumps(d),encoding='utf-8');api.attach_preparation_history(state);h=state['preparation_history']
    assert not h['checks'][section] and any(reason in i['reason'] for i in h['issues'])
    if section=='selection':assert h['selection'] is None
    if section=='manual_to_frozen':assert 'manual' not in h


def test_two_processes_keep_origins_as_claims_and_q8_unchanged(tmp_path,monkeypatch):
    state,paths=history_fixture(tmp_path,monkeypatch);before=build_graph(state);q=build_questions(before,state)
    api.attach_preparation_history(state);g=build_graph(state);g['questions']=build_questions(g,state)
    assert set(before['nodes'])<=set(g['nodes'])
    assert {n['id'] for n in g['nodes'].values() if n['id'].startswith('history:') and n['kind']=='process'}=={'history:base_preparation','history:eval_preparation'}
    assert q[7]==g['questions'][7]
    for nid in ('history:base_pool','history:eval_pool'):
        assert all(g['evidence'][r]['method']=='AUTHOR_STATEMENT' for r in g['nodes'][nid]['evidence'])
    assert all(e['source'] in g['nodes'] and e['target'] in g['nodes'] and e['evidence'] in g['evidence'] for e in g['relations'])
    assert not any(e['source'].startswith('case:') and e['target'] in {'history:base_pool','history:eval_pool'} for e in g['relations'])
    assert all(g['questions'][i-1]['status']=='PARTIAL' for i in (1,2,3,7))
    out=export_answers(g,state,tmp_path/'exports',question_ids=[1,2,3,7],copy_sources=False)
    assert verify_export(out)['questions']==4 and not list((out/'sources').iterdir()) and not list((out/'figures').iterdir())
    assert 'Dwa tory' in (out/'nodes/history_base_preparation.md').read_text('utf-8')
    assert 'Lekki eksport' in (out/'README.md').read_text('utf-8')


def test_existing_tk_renderer_opens_process_tables_and_sources(tmp_path,monkeypatch):
    import tkinter as tk
    from auto_annotation_tool.gui.z4_research_graph import ResearchGraphWindow
    from test_z4_research_graph_ui import wait
    state,paths=history_fixture(tmp_path,monkeypatch);api.attach_preparation_history(state)
    root=tk.Tk();root.withdraw();errors=[];root.report_callback_exception=lambda *a:errors.append(a);w=ResearchGraphWindow(root,sources=state)
    try:
        wait(root,lambda:w.graph is not None)
        for nid in ('history:base_preparation','history:eval_preparation'):
            w.navigate(nid);root.update();assert w.answer_tables and w.answer_tables[0]['widget'].winfo_ismapped()
            assert w.actions.winfo_ismapped()
            assert all(button.winfo_ismapped() and button.winfo_rooty()+button.winfo_height()<=w.winfo_rooty()+w.winfo_height() for button in w.actions.winfo_children())
            row=w.answer_tables[0]['table']['rows'][0];w.open_answer_row(row);root.update();assert w.current==row['node_ids'][0]
        w.navigate('history:manual_selection');action=w.graph['nodes'][w.current]['actions'][0];view=w.activate(action);assert view is not None,w.status.get();view.destroy();root.update()
        w.navigate('q:7');root.update();assert w.answer_tables and not errors
    finally:w.destroy();root.update();root.destroy()
