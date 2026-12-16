"""Pointer activation must not scroll an ancestor into view."""
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace
import pytest

from auto_annotation_tool.gui.form_scroll import FormScroll
from auto_annotation_tool.gui.z4_augmentation_modal import Step4AugmentationModal


@pytest.fixture
def root():
    app = tk.Tk()
    app.geometry("480x320+0+0")
    errors = []
    app.report_callback_exception=lambda *args:errors.append(args)
    yield app
    app.destroy()
    assert not errors


def test_visible_checkbutton_keeps_pointer_and_keyboard_reveals_just_one_field(root):
    outside=ttk.Entry(root)
    outside.pack()
    canvas=tk.Canvas(root,highlightthickness=0,bd=0)
    canvas.pack(fill="both",expand=True)
    body=ttk.Frame(canvas)
    canvas.create_window(0,0,anchor="nw",width=420,window=body)
    checks=[]
    for i in range(24):
        row=ttk.Frame(body,padding=10)
        row.pack(fill="x")
        box=ttk.Checkbutton(row,text=str(i))
        box.pack(anchor="w")
        ttk.Entry(row).pack()
        checks.append(box)
    body.bind("<Configure>",lambda _:canvas.configure(scrollregion=canvas.bbox("all")))
    FormScroll(root,canvas)
    root.update()
    outside.focus_force()
    root.update()
    canvas.yview_moveto(.41)
    root.update()
    start=canvas.canvasy(0)
    for check in checks[11:13]:
        y=check.winfo_rooty()-canvas.winfo_rooty()
        assert 0<y<canvas.winfo_height()-check.winfo_height()
        for event in ("<ButtonPress-1>","<ButtonRelease-1>"):
            check.event_generate(event,x=7,y=7)
            root.update()
            assert canvas.canvasy(0)==start
            assert check.winfo_rooty()-canvas.winfo_rooty()==y
        assert check.instate(['selected'])
    for check in (checks[-1],checks[0]):
        check.focus_set()
        root.update()
        y=check.winfo_rooty()-canvas.winfo_rooty()
        assert 0<=y<=canvas.winfo_height()-check.winfo_height()


def test_zero_wind_is_centered_and_angles_use_the_display_axes(root):
    host=SimpleNamespace(dirt_flow_air_angle_var=tk.DoubleVar(root,90.),
                         dirt_flow_wind_strength_var=tk.DoubleVar(root,0.))
    points=Step4AugmentationModal._wind_vector_panel_points
    geom=dict(start=(100,100),scale=60)
    start,end,_=points(host,geom,True)
    assert end==start
    host.dirt_flow_wind_strength_var.set(.75)
    for angle,expected in [(90,(100,55)),(0,(145,100)),(-90,(100,145)),(180,(55,100))]:
        host.dirt_flow_air_angle_var.set(angle)
        assert points(host,geom,True)[1]==pytest.approx(expected)


def test_scale_keyboard_nudge_uses_displayed_step(root):
    v=tk.DoubleVar(root,.50)
    control=ttk.Scale(root,from_=0,to=1,variable=v)
    control.pack()
    Step4AugmentationModal._bind_inspector_scale_click(SimpleNamespace(),control,v,None,0,1,.01)
    root.update()
    control.focus_force()
    root.update()
    for key,expected in [("Right",.51),("Left",.50),("Down",.49),("Up",.50)]:
        control.event_generate("<"+key+">")
        root.update()
        assert v.get()==pytest.approx(expected)
    control.state(["disabled"])
    control.event_generate("<Left>")
    root.update()
    assert v.get()==.50
