"""Saved evidence opens without an implicit historical audit; actions still verify bytes."""
import json,csv,copy,time,tkinter as tk
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from auto_annotation_tool.training import research_graph_sources as api
from auto_annotation_tool.training.run_evidence import file_sha,hash_session,verified_run_parameters,run_identity
from auto_annotation_tool.gui.z4_research_graph import ResearchGraphWindow,checked_evidence
from auto_annotation_tool.gui.z4_run_evidence import open_run_audit
from auto_annotation_tool.gui.z4_train_tab_builder import _build_history_heading
from auto_annotation_tool.gui import z4_training_metrics as metrics
from test_research_graph import graph_for
from test_z4_research_graph_ui import wait
from test_z4_history_presentation import detail_host


def snapshot(tmp_path):
    g,s=graph_for(tmp_path);s['paths']['repo_root']=str(tmp_path)
    folder=tmp_path/'output/fixture/evidence_snapshot';folder.mkdir(parents=True)
    graph=folder/'graph.json';sources=folder/'sources.json';graph.write_text(json.dumps(g),encoding='utf-8');sources.write_text(json.dumps(s),encoding='utf-8')
    index=dict(schema='alpr.saved_evidence_snapshot.v1',graph=dict(path=str(graph),sha256=file_sha(graph)),sources=dict(path=str(sources),sha256=file_sha(sources)),audit=dict(path=s['paths']['audit'],sha256=file_sha(s['paths']['audit'])))
    path=folder/'index.json';path.write_text(json.dumps(index),encoding='utf-8')
    with (folder/'MANIFEST_SHA256.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','sha256']);w.writeheader();w.writerow(dict(path='index.json',sha256=file_sha(path)))
    return g,s,index


def test_hash_dedup_is_per_operation_and_invalidates_changed_files(tmp_path):
    p=tmp_path/'proof.txt';p.write_text('first')
    with hash_session() as one:
        first=file_sha(p);assert file_sha(p)==first and one['reads']==1 and one['hits']==1
        p.write_text('changed bytes');assert file_sha(p)!=first and one['reads']==2
    with hash_session() as two:
        file_sha(p);assert two['reads']==1 and two['hits']==0


def test_graph_reads_only_sealed_snapshot_and_preserves_all_nodes_questions(tmp_path,monkeypatch):
    original,s,index=snapshot(tmp_path)
    monkeypatch.setattr(api,'load_sources',Mock(side_effect=AssertionError('No global source scan on opening')))
    real=api.file_sha;seen=[]
    def small(path):
        seen.append(str(path));assert Path(path).suffix not in {'.jpg','.png','.pt'}
        return real(path)
    monkeypatch.setattr(api,'file_sha',small);state,g=api.load_saved_graph(tmp_path)
    assert set(g['nodes'])==set(original['nodes']) and g['relations']==original['relations'] and g['questions']==original['questions']
    assert state['_deferred'] and 'audit' not in state
    assert all(e['status']!='AVAILABLE' for e in g['evidence'].values())
    assert all(Path(p).name=='index.json' for p in seen)


def test_altered_snapshot_is_rejected_without_fallback_audit(tmp_path,monkeypatch):
    original,s,index=snapshot(tmp_path);Path(index['graph']['path']).write_text('{}')
    monkeypatch.setattr(api,'load_sources',Mock(side_effect=AssertionError('No fallback full scan')))
    with pytest.raises(ValueError,match='SAVED_SNAPSHOT_SHA_CHANGED'):api.load_saved_graph(tmp_path)


def test_changed_opened_evidence_and_changed_dataset_block_verification(tmp_path):
    original,s,index=snapshot(tmp_path);state,g=api.load_saved_graph(tmp_path)
    evidence=next(e for e in g['evidence'].values() if e['source_path']==str(Path(s['paths']['audit']).resolve()) and e['status']=='NOT_RECHECKED')
    checked_evidence(g,[evidence['id']]);assert evidence['status']=='AVAILABLE'
    d=next(iter(s['audit']['datasets'].values()));p=Path(d['records'][0]['image']);p.write_bytes(b'changed image')
    with pytest.raises(ValueError,match='SOURCE_SHA_CHANGED'):api.prepare_saved_export(g,state)
    Path(evidence['source_path']).write_text('{}')
    with pytest.raises(ValueError,match='Źródło zmieniło'):checked_evidence(g,[evidence['id']])


def test_saved_run_binding_includes_directory_not_only_id(tmp_path):
    g,s,index=snapshot(tmp_path);run=s['audit']['runs'][0]['source_run']
    report=api.load_saved_run_audit(tmp_path,[run]);assert len(report['runs'])==1
    wrong=dict(run,output_dir=str(tmp_path/'different run'))
    with pytest.raises(ValueError,match='dokładnie tych runów'):api.load_saved_run_audit(tmp_path,[wrong])


def test_run_fields_do_not_call_dataset_audit_or_use_history_maximum(tmp_path,monkeypatch,detail_host):
    g,s,index=snapshot(tmp_path);r=s['audit']['runs'][0];run=copy.deepcopy(r['source_run']);before=copy.deepcopy(run)
    from auto_annotation_tool.training.training_history import TrainingRun
    from auto_annotation_tool.training import evidence_audit
    monkeypatch.setattr(evidence_audit,'audit_dataset',Mock(side_effect=AssertionError('No dataset scan')))
    native=TrainingRun.from_dict(run);native.metrics_history=[dict(epoch=149,map50_95=.99)]
    fields=verified_run_parameters(native);assert fields['best']['best_epoch']==r['best']['best_epoch']
    detail_host._run_details_evidence=fields
    rows=dict(metrics._build_training_run_detail_rows(detail_host,native))
    assert 'epoka 149' not in rows['Najlepsze wagi'] and 'checkpoint + CSV' in rows['Najlepsze wagi']
    assert 'LR zadany' in rows and 'LR efektywny' in rows and run==before
    detail_host._run_details_evidence=None
    assert 'epoka N/A' in dict(metrics._build_training_run_detail_rows(detail_host,native))['Najlepsze wagi']


def test_real_tk_saved_graph_and_immediate_run_rows_without_build_audit(tmp_path,monkeypatch):
    original,s,index=snapshot(tmp_path);run=s['audit']['runs'][0]['source_run']
    import auto_annotation_tool.gui.z4_run_evidence as audit_ui
    monkeypatch.setattr(audit_ui,'build_audit',Mock(side_effect=AssertionError('Implicit audit forbidden')))
    monkeypatch.setattr(api,'load_sources',Mock(side_effect=AssertionError('Global loading forbidden')))
    root=tk.Tk();root.withdraw();errors=[];root.report_callback_exception=lambda *a:errors.append(a)
    graph=ResearchGraphWindow(root,repo_root=tmp_path);window=open_run_audit(root,[run],repo_root=tmp_path)
    try:
        assert len(window._models.get_children())==1 and window._audit_state['report'] is None
        wait(root,lambda:graph.graph is not None and window._audit_state['report'] is not None)
        assert len(graph.question_tree.get_children())==12 and graph.notice.get()
        graph.navigate('q:2');root.update();assert graph.answer_tables
        assert 'ZAPISANY AUDYT' in window._models.set('0','Status')
        assert not errors
    finally:graph.destroy();window.destroy();root.update();root.destroy()


def test_direct_entry_requires_neither_dataset_nor_selected_runs(tmp_path,monkeypatch):
    import auto_annotation_tool.gui.z4_research_graph as ui
    seen=[];monkeypatch.setattr(ui,'open_research_graph',lambda parent,**kwargs:seen.append((parent,kwargs)) or 'opened')
    root=tk.Tk();root.withdraw();owner=SimpleNamespace(frame=root,_open_run_details_modal=lambda run:None)
    try:
        header=_build_history_heading(owner,root);header.pack();root.update();owner.research_graph_button.invoke()
        assert owner._research_graph_window=='opened' and seen[0][1]['on_run']==owner._open_run_details_modal
    finally:root.destroy()
