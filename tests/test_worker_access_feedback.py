"""The completed access request remains readable across real Tk refreshes."""
from types import SimpleNamespace
import tkinter as tk

import pytest

from auto_annotation_tool.gui.compute_stations import StationWindow


@pytest.fixture
def station_window(tmp_path,monkeypatch):
    root=tk.Tk();root.withdraw()
    node=dict(worker_id='fixture-worker',name='Rysy',url='https://127.0.0.1:8765')
    data=dict(local={},nodes={node['worker_id']:dict(node=node,revoked=True,
        error='Dostęp cofnięty.',jobs=[])})
    controller=SimpleNamespace(snapshot=lambda:data)
    monkeypatch.setattr('auto_annotation_tool.gui.compute_toolbar.controller_for',lambda app:controller)
    app=SimpleNamespace(root=root,palette=dict(bg='#f6f7f4',fg='#26372b'),tabs={},
        compute_stations_root=tmp_path/'client',worker_root=tmp_path/'worker')
    window=StationWindow(app);window.withdraw()
    window.nodes.selection_set(node['worker_id'])
    window.access_pending=SimpleNamespace(node=node)
    yield window,data,node
    for timer in root.tk.call('after','info'):root.tk.call('after','cancel',timer)
    window.destroy();root.destroy()


@pytest.mark.parametrize('outcome,word',[('rejected','odrzucona'),('cancelled','anulowana')])
def test_result_survives_refresh_and_belongs_to_selected_worker(station_window,outcome,word):
    window,data,node=station_window
    window.access_result(dict(status=outcome))
    for _ in range(4):window.auto_refresh()
    text=' '.join(child.cget('text') for child in window.access_box.winfo_children())
    assert word in text and 'dostęp nie został przyznany' in text and 'Rysy' in text
    assert window.access_box.winfo_manager()=='grid'
    assert window.access_pending is None
    window.nodes.selection_set('local');window.show_selected()
    assert not window.access_box.winfo_manager()
    window.nodes.selection_set(node['worker_id']);window.show_selected()
    assert window.access_box.winfo_manager()=='grid'
    data['nodes'][node['worker_id']].update(available=True,revoked=False,error=None,
        cap=dict(permissions=dict(devices=['0']),disk_free=0))
    window.show_selected()
    assert not window.access_box.winfo_manager()
    assert window._access_feedback_node is None
