import tkinter as tk
import time
import json
from pathlib import Path
import pytest
from test_research_graph import graph_sources
from auto_annotation_tool.gui.z4_research_graph import ResearchGraphWindow
from auto_annotation_tool.training.research_answers import verify_export


def wait(root,condition,timeout=25):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        root.update()
        if condition():return
        time.sleep(.02)
    raise AssertionError('Navigator condition timeout')


def test_native_gt_pairs_history_and_question_export(tmp_path):
    sources=graph_sources(tmp_path);root=tk.Tk();root.withdraw();errors=[];root.report_callback_exception=lambda *args:errors.append(repr(args));w=ResearchGraphWindow(root,sources=sources)
    try:
        wait(root,lambda:w.graph is not None)
        assert len(w.question_tree.get_children())==12
        dataset=next(iter(w.graph['index']['datasets'].values()));w.navigate(dataset);w.navigate('q:2');root.update()
        assert w.highlighted and 'ręcznych' in w.summary.get('1.0','end')
        assert w.footer.winfo_ismapped()
        related=w.related_tree.get_children()[0];target=w.related_ids[related];w.related_tree.selection_set(related);w.open_relation();root.update();assert w.current==target
        w.navigate(dataset);w.navigate('q:2');root.update()
        w.back.invoke();root.update();assert w.current==dataset
        w.forward.invoke();root.update();assert w.current=='q:2'
        w.navigate(dataset);actions=w.graph['nodes'][dataset]['actions']
        host=w.activate(next(a for a in actions if a['kind']=='training_gt'));assert host is not None,w.status.get()
        root.update();assert host.session.predictions_exposed is None
        assert host._image is not None and host.readonly and host.session.scene(host.current_invocation)['checked'] is False
        assert all(o['kind']=='recorded_training_label' for o in host.session.scene(host.current_invocation)['objects'])
        with pytest.raises(PermissionError):host.session._save(None)
        host.close();root.update()
        pairs=w.activate(next(a for a in actions if a['kind']=='augmentation'));assert pairs is not None,w.status.get()
        wait(root,lambda:pairs.data is not None and all(c.original_image is not None for c in pairs.canvases));assert len(pairs.list.get_children())==2
        pairs.destroy();root.update()
        w.navigate('q:2');draft=w.summary.get('1.0','end');w.export(selected=True,output=tmp_path/'export')
        wait(root,lambda:w.exported_path is not None)
        assert verify_export(w.exported_path)['questions']==1
        exported=json.loads((Path(w.exported_path)/'questions.json').read_text(encoding='utf-8'))[0]
        assert exported['draft'] in draft and exported==w.graph['questions'][1]
        assert not errors
    finally:w.destroy();root.update();root.destroy()


def test_navigator_entry_visible_in_compact_native_compare(tmp_path):
    from types import SimpleNamespace
    from auto_annotation_tool.gui.tab_training import TrainingTab
    from auto_annotation_tool.gui.z4_training_compare import _open_training_compare_modal
    from auto_annotation_tool.training.training_history import TrainingRun
    from tkinter import ttk
    sources=graph_sources(tmp_path);data=sources['audit']['runs'][0]['source_run']
    runs=[TrainingRun.from_dict(dict(data,id='test_'+str(i))) for i in range(2)]
    root=tk.Tk();root.withdraw();errors=[];root.report_callback_exception=lambda *a:errors.append(a)
    host=TrainingTab.__new__(TrainingTab);host.frame=ttk.Frame(root);host.app=SimpleNamespace(palette={});host._dynamic_metric_tables=[]
    def descendants(w):
        for child in w.winfo_children():
            yield child
            yield from descendants(child)
    try:
        _open_training_compare_modal(host,runs);host._training_compare_dialog.geometry('1100x700');root.update()
        entry=next(w for w in descendants(host._training_compare_dialog) if w.winfo_class()=='TButton' and str(w.cget('text')).startswith('Przebieg badań'))
        assert entry.winfo_ismapped() and entry.winfo_rooty()<host._training_compare_dialog.winfo_rooty()+100
        assert not errors
    finally:root.destroy()
