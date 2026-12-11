"""Imported training-machine evidence cannot rebind local sources or mutate histories."""
import copy,json,csv,hashlib
from pathlib import Path
import pytest
from auto_annotation_tool.training.research_graph_sources import attach_training_machine_sources
from auto_annotation_tool.training.run_evidence import file_sha
from test_research_graph import graph_sources,graph_for


def layer(tmp_path):
    state=graph_sources(tmp_path);base=tmp_path/'remote_layer';base.mkdir();source=tmp_path/'remote_inventory.csv';source.write_text('fixture source bytes',encoding='utf-8');archive=tmp_path/'input.zip';archive.write_bytes(b'fixture archive bytes')
    key,d=next(iter(state['audit']['datasets'].items()));r=state['audit']['runs'][0]
    doc=dict(schema='alpr.training_machine_evidence.v1',archive={'path':str(archive),'sha256':file_sha(archive)},archive_members={str(source):file_sha(source)},source_files={r['best']['proof']['results_csv']['source_path']:r['best']['proof']['results_csv']['file_sha256']},dataset_bindings=[dict(dataset_id=d['dataset_id'],dataset_key=key,split_sha256=d['current_fingerprint']['split_sha256'])],run_bindings=[dict(run_id=r['run_id'],checkpoint_sha256=r['output_checkpoint']['sha256'],results_sha256=r['best']['proof']['results_csv']['file_sha256'],best_epoch=r['best']['best_epoch'])])
    path=base/'evidence.json'
    def seal():
        path.write_text(json.dumps(doc),encoding='utf-8')
        with (base/'MANIFEST_SHA256.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['path','sha256']);w.writeheader();w.writerow(dict(path=path.name,sha256=file_sha(path)))
    seal();state['paths']['training_machine']=str(path)
    return state,doc,source,archive,seal


def test_additive_layer_preserves_original_datasets_histories_and_expected_hashes(tmp_path):
    state,doc,source,archive,seal=layer(tmp_path);original=copy.deepcopy(state['audit']);before={p:file_sha(p) for p in state['proof']}
    old=dict(source_path=str(source),file_sha256='earlier expected binding',actual_sha256=file_sha(source),status='CHANGED');state['proof'][str(source)]=old.copy()
    attach_training_machine_sources(state)
    assert state['training_machine']==doc and state['audit']==original
    assert state['proof'][str(source)]==old and all(file_sha(p)==h for p,h in before.items())


@pytest.mark.parametrize('change',['archive','inventory','dataset','weights','csv','epoch','seal'])
def test_changed_or_unbound_evidence_is_not_attached(tmp_path,change):
    state,doc,source,archive,seal=layer(tmp_path)
    if change=='dataset':doc['dataset_bindings'][0]['split_sha256']='wrong'
    if change=='weights':doc['run_bindings'][0]['checkpoint_sha256']='wrong'
    if change=='csv':doc['run_bindings'][0]['results_sha256']='wrong'
    if change=='epoch':doc['run_bindings'][0]['best_epoch']=999
    seal()
    if change=='archive':archive.write_bytes(b'changed')
    if change=='inventory':source.write_text('changed')
    if change=='seal':Path(state['paths']['training_machine']).write_text('{}')
    state['training_machine']={'stale':'must disappear'};attach_training_machine_sources(state)
    assert not state.get('training_machine') and state['issues']


def test_existing_gt_view_accepts_only_explicit_source_subset_without_mutating_dataset(tmp_path):
    import tkinter as tk
    from auto_annotation_tool.gui.z4_research_graph import ResearchGraphWindow
    from test_z4_research_graph_ui import wait
    state=graph_sources(tmp_path);dataset_key,d=next(iter(state['audit']['datasets'].items()));before=copy.deepcopy(d);root=tk.Tk();root.withdraw();w=ResearchGraphWindow(root,sources=state)
    try:
        wait(root,lambda:w.graph is not None);nid=w.graph['index']['datasets'][dataset_key];action=copy.deepcopy(next(a for a in w.graph['nodes'][nid]['actions'] if a['kind']=='training_gt'))
        action['args']['record_images']=[d['records'][0]['image']];view=w.activate(action);assert view is not None,w.status.get();root.update()
        assert len(view.session.material.records)==1 and view.readonly
        assert d==before;view.close();root.update()
        action['args']['record_images']=[str(tmp_path/'not in this dataset.jpg')]
        assert w.activate(action) is None and 'dokładnie wskazanych' in w.status.get()
    finally:w.destroy();root.update();root.destroy()
