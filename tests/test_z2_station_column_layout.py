"""The default layout fits the workstation; deliberate custom widths survive."""
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace
import pytest
from auto_annotation_tool.gui.z2_image_listbox import ImageListbox
from auto_annotation_tool.config import SESSION

@pytest.fixture(scope='module')
def window():
    root=tk.Tk();root.geometry('800x240');yield root;root.destroy()

def test_default_columns_fit_and_custom_widths_can_be_reset(window,monkeypatch):
    preferences={'list_column_widths_v1':[350,240,240,260,125,140]}
    monkeypatch.setattr(SESSION,'get',lambda section,key,default=None:preferences.get(key,default))
    monkeypatch.setattr(SESSION,'set',lambda section,key,value:preferences.__setitem__(key,value))
    monkeypatch.setattr(SESSION,'save_session',lambda:None)
    host=ttk.Frame(window);host.pack(fill='both',expand=True)
    try:
        box=ImageListbox(host,owner=SimpleNamespace(),font=('Consolas',9));box.pack(fill='both',expand=True)
        minimums=(52,105,65,132,92,117)
        box.set_columns(('Lp.','Fotografia','Zbiór','Stan AT','Stan GT','Przeznaczenie'),lambda i,s:('1','a.jpg','SAMPLE +1','BBOX','Pełne','train'),(7,29,18,19,14,13),minimums)
        header=SimpleNamespace(refresh_heading=lambda:None);bar=SimpleNamespace(set=lambda *v:None)
        window.update();box.enable_resizable_columns(header,bar);window.update()
        assert sum(box.get_column_widths())<=box.winfo_width()
        assert box.get_column_widths()[0]==minimums[0]
        assert box.get_column_widths()[1]>minimums[1] and box.get_column_widths()[2]>minimums[2]
        box.resize_column(1,950,persist=True)
        assert preferences['list_column_layout_v2']['mode']=='manual'
        assert sum(box.get_column_widths())>box.winfo_width()
        box.reset_column_widths()
        assert sum(box.get_column_widths())<=box.winfo_width()
        assert preferences['list_column_layout_v2']=={'mode':'auto'}
    finally:host.destroy()

def test_toolbar_icons_have_native_disabled_state_and_equal_height(window):
    from auto_annotation_tool.gui.z2_mt_assistance import tool_button
    from auto_annotation_tool.gui.app_theme_definitions import get_theme_palette
    frame=ttk.Frame(window);frame.pack()
    owner=SimpleNamespace(app=SimpleNamespace(palette=get_theme_palette()))
    try:
        buttons=[tool_button(owner,frame,icon,lambda:None,'Test',text) for icon,text in [('scan','MT OFF'),('settings',''),('play','Auto'),('square',''),('sliders-horizontal','DET/FIT')]]
        for b in buttons:b.pack(side='left')
        window.update_idletasks()
        assert len({b.winfo_height() for b in buttons})==1
        buttons[3].configure(state='disabled');buttons[3].apply_theme()
        assert buttons[3].instate(['disabled'])
        assert len(buttons[3].cget('image'))==3
    finally:frame.destroy()
