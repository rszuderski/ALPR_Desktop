from types import SimpleNamespace
import tkinter as tk
import pytest
from auto_annotation_tool.gui.resource_list_presentation import describe,matches
from auto_annotation_tool.gui.z3_paths import preview_image_path
from auto_annotation_tool.gui.campaign_ui_helpers import fit_canvas_box_label


def test_original_name_and_filters_use_existing_sha_index(monkeypatch):
    from auto_annotation_tool.gui import resource_list_presentation as ui
    index={'a'*64:dict(name_display='PO1234_original.jpg',assigned_split='test',protected_train=True,source_display='Moje UC3M')}
    monkeypatch.setattr(ui,'photo_index',lambda host:index)
    record=dict(source_file_sha256='a'*64,source_annotation_id='uc3m:0',status='perfect',
                review_state=dict(source='accepted_external_reference',character_reference=dict(provider='uc3m')),plate_layout='single_row')
    host=SimpleNamespace(preview_metadata={'crop_sha':record})
    values,row=describe(host,record,z3=True)
    assert values==('Ref. zewn.','PO1234_original.jpg','1','Moje UC3M','1R')
    class Var:
        def __init__(self,v):self.v=v
        def get(self):return self.v
    host._resource_list_filters=[Var(v) for v in ('po1234','Moje UC3M','Ref. zewn.','Chronione')]
    assert matches(host,record,z3=True)
    host._resource_list_filters[-1].v='train'
    assert not matches(host,record,z3=True)
    assert record['source_file_sha256']=='a'*64 and record['status']=='perfect'


def test_preview_artifact_lookup_reuses_catalog_and_supports_png(tmp_path,monkeypatch):
    images=tmp_path/'images';images.mkdir();(images/'crop_sha.png').write_bytes(b'png')
    host=SimpleNamespace(preview_dir_var=SimpleNamespace(get=lambda:str(tmp_path)))
    assert preview_image_path(host,'crop_sha')==images/'crop_sha.png'
    import os
    monkeypatch.setattr(os,'scandir',lambda *_:pytest.fail('Catalog rebuilt on selection'))
    assert preview_image_path(host,'crop_sha')==images/'crop_sha.png'


def test_shared_scrollbar_does_not_force_empty_panel_height():
    from auto_annotation_tool.gui.web_slim_scrollbar import WebSlimScrollbar
    root=tk.Tk();root.withdraw()
    try:
        frame=tk.Frame(root);frame.pack()
        content=tk.Canvas(frame,width=200,height=70);content.pack(side='left')
        bar=WebSlimScrollbar(frame,command=content.yview);bar.pack(side='right',fill='y')
        root.update_idletasks()
        assert frame.winfo_reqheight()==content.winfo_reqheight()
        assert frame.winfo_reqheight()<100
    finally:root.destroy()


@pytest.mark.parametrize('dpi_scale',[1.,1.5,2.])
def test_graph_multiline_label_stays_inside_real_tk_box(dpi_scale):
    root=tk.Tk();root.withdraw();root.tk.call('tk','scaling',dpi_scale)
    try:
        canvas=tk.Canvas(root);rect=(0,0,180,76)
        item=canvas.create_text(8,8,anchor='nw',text='T02 TRENUJ MODEL ZNAKÓW NA PODSTAWIE JUŻ ISTNIEJĄCYCH ANOTACJI TABLIC',font=('Segoe UI',10,'bold'),width=160)
        fit_canvas_box_label(canvas,item,rect)
        x0,y0,x1,y1=canvas.bbox(item)
        assert 0<=x0<x1<=180 and 0<=y0<y1<=76
        assert canvas.itemcget(item,'text')
    finally:root.destroy()
