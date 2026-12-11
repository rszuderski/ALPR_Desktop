"""Native history selection and column visibility without changing training records."""
import tkinter as tk
from tkinter import ttk,font as tkfont
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from auto_annotation_tool.gui.z4_train_tab_builder import _build_history_tree
from auto_annotation_tool.gui import z4_training_runtime as runtime,z4_training_compare as compare,z4_history_runtime as catalog
from test_z4_history_catalog import host


@pytest.fixture(autouse=True)
def isolated_project_catalog(tmp_path,monkeypatch):
    monkeypatch.setattr(catalog.CONFIG,'DIR_9_PROJECTS',tmp_path/'projects')


@pytest.fixture
def view(host):
    owner,dirs=host;root=tk.Tk();root.geometry('1140x390+20+20');errors=[];root.report_callback_exception=lambda *a:errors.append(a)
    shell=ttk.Frame(root,padding=6);shell.pack(fill='both',expand=True)
    owner._on_run_selected=lambda event=None:runtime._on_run_selected(owner)
    owner._show_history_context_menu=Mock();_build_history_tree(owner,shell);owner._load_history();root.update()
    yield root,owner,dirs,errors
    root.destroy()


def click_box(root,tree,iid):
    tree.see(iid);root.update();x,y,width,height=tree.bbox(iid,'#0')
    tree.event_generate('<ButtonPress-1>',x=x+width//2,y=y+height//2)
    tree.event_generate('<ButtonRelease-1>',x=x+width//2,y=y+height//2)
    root.update()


def test_checkboxes_toggle_without_ctrl_and_feed_existing_compare(view):
    root,owner,_,errors=view;tree=owner.tree;ids=tree.get_children();values={i:tree.item(i,'values') for i in ids}
    assert all(tree.item(i,'text')=='☐' for i in ids)
    click_box(root,tree,ids[0]);click_box(root,tree,ids[1])
    assert set(tree.selection())==set(ids[:2])
    assert [tree.item(i,'text') for i in ids[:2]]==['☑','☑']
    runs=compare._selected_training_compare_runs(owner)
    assert {r.training_target for r in runs}=={owner._history_row_refs[i]['target'] for i in ids[:2]}
    assert len(runs)==2 and len({r.id for r in runs})==1  # Same timestamp, distinct storage.
    click_box(root,tree,ids[0]);assert tree.selection()==(ids[1],)
    owner._open_run_details_modal.assert_not_called()
    assert values=={i:tree.item(i,'values') for i in ids} and not errors


def test_keyboard_all_and_programmatic_selection_stay_in_sync(view):
    root,owner,_,errors=view;tree=owner.tree;ids=tree.get_children()
    tree.focus_force();tree.focus(ids[1]);root.update();tree.event_generate('<KeyPress-space>');root.update()
    assert tree.selection()==(ids[1],) and tree.item(ids[1],'text')=='☑'
    tree.event_generate('<KeyRelease-space>');root.update()
    root.tk.call(tree.heading('#0','command'));root.update()
    assert set(tree.selection())==set(ids) and all(tree.item(i,'text')=='☑' for i in ids)
    root.tk.call(tree.heading('#0','command'));root.update();assert not tree.selection()
    tree.selection_set(ids[0]);root.update();assert tree.item(ids[0],'text')=='☑'
    assert not errors


def test_refresh_preserves_all_scoped_selections_without_history_writes(view):
    root,owner,dirs,errors=view;tree=owner.tree;ids=tree.get_children();tree.selection_set(ids[:2]);tree.focus(ids[1]);root.update()
    before={str(p):(p/'training_history.json').read_bytes() for p in dirs.values()}
    owner._load_history();root.update()
    assert set(tree.selection())==set(ids[:2]) and tree.focus()==ids[1]
    assert all(tree.item(i,'text')=='☑' for i in ids[:2])
    assert before=={str(p):(p/'training_history.json').read_bytes() for p in dirs.values()} and not errors


@pytest.mark.parametrize('width',[760,1140,1550])
def test_complete_headers_and_values_fit_with_horizontal_scroll(view,width):
    root,owner,_,errors=view;tree=owner.tree;root.geometry(f'{width}x390');iid=tree.get_children()[0]
    data=('Tablice','MT-261009-1419-F225','DS-TB-261008-1841-C62E','TRN-261009-1142-1201','09.10 11:42','completed (dotren.)','150/150','0.891')
    tree.item(iid,values=data);runtime._fit_history_columns(owner);root.update()
    style=ttk.Style(tree);body=tkfont.Font(root=tree,font=style.lookup('Treeview','font') or 'TkDefaultFont');heading=tkfont.Font(root=tree,font=style.lookup('Treeview.Heading','font') or 'TkHeadingFont')
    for column in tree['columns']:
        assert tree.column(column,'minwidth')>=max(heading.measure(tree.heading(column,'text')),body.measure(tree.set(iid,column)))+12
        assert tree.column(column,'width')>=tree.column(column,'minwidth')
    assert owner.history_xscroll.winfo_ismapped()
    tree.xview_moveto(1);root.update();x,y,w,h=tree.bbox(iid,'mAP50-95')
    assert x>=0 and x+w<=tree.winfo_width()+2
    assert tree.set(iid,'Status')==data[5] and tree.set(iid,'Epoki')=='150/150' and not errors


def test_live_epoch_status_can_grow_columns_without_losing_checks(view):
    root,owner,_,errors=view;tree=owner.tree;iid='plate:same_timestamp';tree.selection_set(iid);root.update()
    owner.current_run_id=owner._history_row_refs[iid]['run'].id
    owner.trainer.current_run=owner._history_row_refs[iid]['run']
    owner.trainer.is_training=True
    assert runtime._update_training_history_progress(owner,run_id=owner.current_run_id,epoch=150,total_epochs=150)
    root.update();assert tree.selection()==(iid,) and tree.item(iid,'text')=='☑'
    assert not errors
