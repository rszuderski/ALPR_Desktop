"""Contract regressions: no fabricated lineage, operator history or F6 acceptance."""
import json
import threading
from pathlib import Path
import pytest
from auto_annotation_tool.training.evidence_audit import build_audit
from auto_annotation_tool.training.augmentation_evidence import build_pairs
from auto_annotation_tool.training.research_graph import build_graph,Builder
from auto_annotation_tool.training.research_answers import build_questions,export_answers,verify_export
from auto_annotation_tool.training.run_evidence import file_sha
from test_training_run_evidence import fixture
from test_augmentation_evidence import make_audit


def graph_sources(tmp_path):
    base,dataset=make_audit(tmp_path);run=fixture(tmp_path)
    initial=tmp_path/'yolo26n.pt';initial.write_bytes(b'test-only initial checkpoint')
    run.update(training_target='char',base_model=str(initial),dataset_path=str(dataset),name='MZ-DAY test',created_at='test',training_dataset_snapshot=base['datasets'][str(dataset)]['current_fingerprint'])
    audit=build_audit([run]);audit_path=tmp_path/'saved_audit.json';audit_path.write_text(json.dumps(audit),encoding='utf-8')
    proofs={}
    for d in audit['datasets'].values():
        for p in d['proof']:proofs[str(Path(p['source_path']).resolve())]=dict(p,actual_sha256=p['file_sha256'],status='AVAILABLE')
    for r in audit['runs']:
        for p in r['proof']:proofs[str(Path(p['source_path']).resolve())]=dict(p,actual_sha256=p['file_sha256'],status='AVAILABLE')
    return dict(paths=dict(audit=str(audit_path),cohorts=None),proof=proofs,issues=[],audit=audit,augmentation=build_pairs(audit),cohorts=None,campaign=None,paired=None,examples=[],package=None,f6=None,distribution=None,distribution_test=None,architectures={'fixture':dict(declared_initial_architecture='yolo26n',summary_line='test-only source')})


def graph_for(tmp_path):
    s=graph_sources(tmp_path);g=build_graph(s);g['questions']=build_questions(g,s);return g,s


def test_numbers_and_missing_physical_measurement_remain_distinct(tmp_path):
    g,s=graph_for(tmp_path);questions=g['questions']
    assert [q['number'] for q in questions]==list(range(1,13))
    assert 'best.pt' in questions[4]['title'] and 'n/s' in questions[5]['title']
    assert [questions[i]['status'] for i in (9,10)]==['NEW_TEST_REQUIRED']*2
    assert questions[11]['status']=='PARTIAL'
    assert not any('operator sprawdził każdy' in q['draft'].lower() for q in questions)
    assert all(not n['details'].get('manual_history_complete') for n in g['nodes'].values() if n['id'].startswith('gt_inspection:'))
    assert not any(e['relation']=='derived_from' for e in g['relations'])


def test_recorded_f6_host_success_cannot_become_physical_acceptance(tmp_path):
    g,s=graph_for(tmp_path)
    s['f6']={'report':{'rows':[{'status':'MEASURED'}], 'display_evidence':{'summary':{'evidence_complete':True}},'host_test':'PASS'},'first_counts':{'MEASURED':1}}
    q=build_questions(g,s)
    assert q[9]['checks']['full_source_coverage'] is True
    assert q[9]['status']==q[10]['status']=='NEW_TEST_REQUIRED'


def test_missing_dependency_and_changed_source_disable_actions(tmp_path):
    g,s=graph_for(tmp_path);b=Builder(s);p=tmp_path/'proof.txt';p.write_text('real saved bytes')
    r=b.ref(p)
    assert not b.action('Case','cases',[r])['available']
    before=file_sha(p);p.write_text('different')
    changed=b.ref(p,expected=before)
    assert b.evidence[changed]['status']=='CHANGED'
    assert not b.action('Source','source',[changed])['available']


def test_export_reopens_same_questions_and_has_claim_links(tmp_path):
    g,s=graph_for(tmp_path);before={p:file_sha(p) for p in s['proof']}
    result=export_answers(g,s,tmp_path/'exports');receipt=verify_export(result)
    assert receipt['questions']==12 and receipt['evidence_rows']>0
    assert json.loads((result/'questions.json').read_text(encoding='utf-8'))==g['questions']
    assert all(file_sha(p)==sha for p,sha in before.items())
    assert (result/'02_MATERIAL_DO_PRACY.md').is_file()
    (result/'00_STAN_12_PYTAN.md').write_text('tampered')
    with pytest.raises(ValueError,match='EXPORT_SHA_MISMATCH'):verify_export(result)


def test_export_rejects_changed_input_and_protected_destination(tmp_path):
    g,s=graph_for(tmp_path)
    dataset=next(iter(s['audit']['datasets'].values()))
    with pytest.raises(ValueError,match='EXPORT_INSIDE_HISTORICAL_SOURCE'):export_answers(g,s,Path(dataset['path'])/'exports')
    Path(s['paths']['audit']).write_text('{}')
    with pytest.raises(ValueError,match='EVIDENCE_CHANGED'):export_answers(g,s,tmp_path/'exports')


def test_cancel_after_hash_inventory_never_publishes(tmp_path,monkeypatch):
    from auto_annotation_tool.training import research_answers as api
    g,s=graph_for(tmp_path);event=threading.Event();write=api._write_csv
    def interrupt(path,rows):
        write(path,rows)
        if path.name=='manifest_sha256.csv':event.set()
    monkeypatch.setattr(api,'_write_csv',interrupt)
    with pytest.raises(InterruptedError):export_answers(g,s,tmp_path/'exports',cancel=event)
    folders=list((tmp_path/'exports').iterdir());assert len(folders)==1 and folders[0].name.endswith('.partial')
    assert json.loads((folders[0]/'INCOMPLETE.json').read_text())['status']=='CANCELLED'
    with pytest.raises(ValueError,match='INCOMPLETE_EXPORT'):verify_export(folders[0])


def test_selection_identity_is_not_compared_to_raw_manifest_digest(tmp_path):
    # Same semantics can have a different file-byte digest; both identities are kept.
    s=graph_sources(tmp_path);p=tmp_path/'selection_manifest.json';p.write_text('{"selection_sha":"semantic"}')
    s['proof'][str(p.resolve())]=dict(file_sha256=file_sha(p),actual_sha256=file_sha(p),status='AVAILABLE')
    b=Builder(s);ref=b.ref(p,record='/selection_sha')
    assert b.evidence[ref]['status']=='AVAILABLE' and b.evidence[ref]['sha256']!='semantic'


def test_missing_training_audit_keeps_other_evidence_and_all_questions(tmp_path):
    s=graph_sources(tmp_path);s['audit']=None
    g=build_graph(s);q=build_questions(g,s)
    assert 'missing:audit' in g['nodes'] and 'f6:display' in g['nodes']
    assert len(q)==12 and q[3]['status']=='PARTIAL'


def test_repeated_exports_have_distinct_directories_and_no_overwrite(tmp_path):
    g,s=graph_for(tmp_path)
    one=export_answers(g,s,tmp_path/'exports',question_ids=[2])
    two=export_answers(g,s,tmp_path/'exports',question_ids=[8])
    all_questions=export_answers(g,s,tmp_path/'exports')
    assert len({one,two,all_questions})==3
    assert all(p.name.startswith('answers_12q_') and p.is_dir() for p in (one,two,all_questions))
    assert [verify_export(p)['questions'] for p in (one,two,all_questions)]==[1,1,12]


def test_declared_parent_with_wrong_checkpoint_never_verifies_genealogy(tmp_path):
    s=graph_sources(tmp_path);r=s['audit']['runs'][0];r['parent_run_id']='unavailable-parent'
    g=build_graph(s);q=build_questions(g,s)
    assert q[3]['checks']['parent_bindings'] is False
    assert not any(e['relation']=='derived_from' for e in g['relations'])
