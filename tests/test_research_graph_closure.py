"""Closure-specific regressions: provenance loss stays unknown; no physical acceptance inferred."""
import copy,csv,json
from pathlib import Path
import pytest
from auto_annotation_tool.training.research_graph_sources import attach_closure_sources
from auto_annotation_tool.training.research_answers import build_questions
from auto_annotation_tool.training.run_evidence import file_sha
from test_research_graph import graph_for


def sealed_closure(tmp_path):
    source=tmp_path/'input.json';source.write_text('{"historical":true}',encoding='utf-8')
    folder=tmp_path/'closure_evidence';folder.mkdir();artifact=folder/'q8_case_index.json'
    artifact.write_text('{"assessment":"UNREVIEWED"}',encoding='utf-8')
    scenes=[{'sha256':f'{i:064x}'} for i in range(24)]
    doc=dict(schema='alpr.research_closure.v1',source_run=str(tmp_path/'saved_run'),source_files={str(source):file_sha(source)},artifacts=[str(artifact)],q8={'cases':[{'scene_sha256':x['sha256']} for x in scenes]})
    path=folder/'closure.json'
    def seal():
        path.write_text(json.dumps(doc),encoding='utf-8')
        with (folder/'MANIFEST_SHA256.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['path','sha256']);w.writeheader();w.writerows(dict(path=p.name,sha256=file_sha(p)) for p in (path,artifact))
    seal();state=dict(paths={'closure':str(path)},proof={},issues=[],campaign={'run_dir':doc['source_run'],'reference':scenes})
    return state,doc,source,artifact,seal


def test_closure_is_source_bound_and_does_not_replace_previous_identity(tmp_path):
    state,doc,source,artifact,seal=sealed_closure(tmp_path)
    old=dict(file_sha256='historical binding',actual_sha256=file_sha(source),status='CHANGED')
    state['proof'][str(source)]=old.copy();attach_closure_sources(state)
    assert state['closure']==doc and state['proof'][str(source)]==old
    source.write_text('changed')
    attach_closure_sources(state)
    assert 'closure' not in state and 'SOURCE_CHANGED' in state['issues'][-1]['reason']


@pytest.mark.parametrize('problem',['repeat_scene','foreign_scene','wrong_run','escape','changed_artifact'])
def test_invalid_review_evidence_is_not_loaded(tmp_path,problem):
    state,doc,source,artifact,seal=sealed_closure(tmp_path)
    if problem=='repeat_scene':doc['q8']['cases'][-1]=doc['q8']['cases'][0]
    elif problem=='foreign_scene':doc['q8']['cases'][-1]={'scene_sha256':'foreign'}
    elif problem=='wrong_run':doc['source_run']=str(tmp_path/'different_run')
    elif problem=='escape':doc['artifacts'].append(str(source))
    seal()
    if problem=='changed_artifact':artifact.write_text('unsigned replacement')
    attach_closure_sources(state)
    assert not state.get('closure') and state['issues']


def test_requested_labels_and_simple_answers_keep_proof_and_unknowns(tmp_path):
    graph,state=graph_for(tmp_path)
    for q in graph['questions']:
        assert q['status_label'] in {'POTWIERDZONE','CZĘŚCIOWE','NOWY_POMIAR'}
        assert q['tables'][0]['title'].startswith('Fakt → metoda')
        assert q['tables'][0]['rows'][0]['claim_ids']
    assert graph['questions'][4]['status']=='PARTIAL'
    assert [q['status_label'] for q in graph['questions'][9:11]]==['NOWY_POMIAR']*2


def test_q12_author_statement_is_separate_from_exact_launched_bytes_and_windows11(tmp_path,monkeypatch):
    graph,state=graph_for(tmp_path)
    proof=next(iter(graph['evidence']))
    graph['nodes']['package:eval396']=dict(graph['nodes'][next(iter(graph['nodes']))],id='package:eval396',evidence=[proof])
    graph['nodes']['closure:q12']=dict(graph['nodes']['package:eval396'],id='closure:q12',summary='AUTHOR_REPORTED; exact launched archive SHA unknown')
    state['package']={'sha256':'fixture_package','counts':{'images':2,'plates':2,'characters':10,'ocr_eligible':2,'unreadable':0},'characteristics':{'domains':{'DAY':1,'NIGHT':1},'bbox_height_px':{'median':40},'acquisition_origin':'UNKNOWN','visual_difficulty_labels':'NOT_ADJUDICATED'}}
    state['closure']={'q12':dict(zip_crc='PASS',inner_manifest='PASS',reference_package_sha256='fixture_package',author_launch={'status':'AUTHOR_REPORTED','exact_launched_archive_sha256':None})}
    state['distribution_test']={'second_pc_test':'PENDING'}
    # Isolate the evidence gate from the richer presentation projection.
    from auto_annotation_tool.training import research_answer_tables
    monkeypatch.setattr(research_answer_tables,'present_answers',lambda a,g,s:a)
    answers=build_questions(graph,state);q=answers[11]
    assert q['status']=='SUPPORTED' and 'second_machine' not in q['checks']
    assert any('SHA' in x for x in q['gaps'])
    state['closure']['q12']['inner_manifest']='FAIL'
    assert build_questions(graph,state)[11]['status']=='PARTIAL'


def test_checkpoint_summary_reports_actual_coverage_instead_of_unconditional_success():
    from auto_annotation_tool.training.research_answer_tables import checkpoint_rule_summary
    data=dict(library_version='test-version',runs=[dict(version='other-version',best_is_maximum_within_tolerance=False,checkpoint_fitness_consistent=True,preserved_version_match=False,termination={'status':'UNKNOWN'})])
    result=checkpoint_rule_summary(data)
    assert '0/1' in result and 'other-version' in result and 'test-version' in result
    data['runs'][0].update(best_is_maximum_within_tolerance=True,preserved_version_match=True,termination={'status':'DIRECT_EARLY_STOP'})
    assert '1/1' in checkpoint_rule_summary(data)


def test_long_public_status_labels_fit_native_column(tmp_path):
    import tkinter as tk
    from tkinter import font
    from auto_annotation_tool.gui.z4_research_graph import ResearchGraphWindow
    from auto_annotation_tool.training.research_answers import STATUS_LABELS
    from test_research_graph import graph_sources
    from test_z4_research_graph_ui import wait
    root=tk.Tk();root.withdraw();w=ResearchGraphWindow(root,sources=graph_sources(tmp_path))
    try:
        wait(root,lambda:w.graph is not None)
        width=w.question_tree.column('status','width')
        assert width>=max(font.nametofont('TkDefaultFont').measure(v) for v in STATUS_LABELS.values())+16
    finally:w.destroy();root.update();root.destroy()
