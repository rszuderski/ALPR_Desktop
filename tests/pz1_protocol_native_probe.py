"""Visible native TrainingTab with isolated data, no training or production writes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,tkinter as tk
import pytest
from test_pz1_protocol_ui import make_native_host
from test_pz1_procedural_stage3b2a import real_fixture

parser=argparse.ArgumentParser()
parser.add_argument('--size',default='1366x768')
parser.add_argument('--theme',default='dark_visual_cs')
parser.add_argument('--protocol',choices=('A','B','C'),default='A')
parser.add_argument('--capture')
args=parser.parse_args()
base=Path('output/pz1_protocol_20261212').resolve()
root=tk.Tk();root.maxsize(3000,2000);root.geometry(args.size)
root.title('ALPR PZ1 - natywny odbiór izolowany')
patch=pytest.MonkeyPatch()
host=make_native_host(root,base/'visual_workspace',patch,args.theme)
source=base/'visual_fixture'
if not source.exists():real_fixture(source)
host.split_src_var.set(str(source))
if args.protocol!='A':
    from auto_annotation_tool.gui import z4_procedural_plan as ui
    from auto_annotation_tool.training import pz1_protocol as q,pz1_procedural_plan as p
    from test_pz1_protocol_split import synthetic_plan
    from test_pz1_procedural_stage3b2a import config
    host._pz1_protocol_var.set(q.SYNTHETIC_TRAIN if args.protocol=='B' else q.SYNTHETIC)
    ui.switch_protocol(host)
    if args.protocol=='C':
        host.split_src_var.set('')
        plan=synthetic_plan(bound=ui.current_binding(host,host._resolve_dataset_split_inputs()))
        host._pz1_procedural_plan=plan['procedural']
        host._pz1_protocol_state['evaluation']={r:plan['evaluation'][r] for r in ('val','test')}
    else:
        host._pz1_procedural_plan=p.create_plan(config(),ui.current_binding(host,host._resolve_dataset_split_inputs()))
    host._refresh_dataset_split_cta_state()
def record():
    widgets={}
    def walk(w):
        if w.winfo_ismapped():
            try:text=str(w.cget('text'))
            except tk.TclError:text=''
            widgets[str(w)]=dict(kind=w.winfo_class(),text=text,x=w.winfo_rootx(),y=w.winfo_rooty(),
                width=w.winfo_width(),height=w.winfo_height(),required_width=w.winfo_reqwidth(),required_height=w.winfo_reqheight())
            for child in w.winfo_children():walk(child)
    walk(root)
    (base/'native_geometry.json').write_text(json.dumps(widgets,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.capture:
        from PIL import ImageGrab
        ImageGrab.grab(window=root.winfo_id()).save(base/Path(args.capture).name)
        root.after(100,root.destroy)
root.after(2000,record)
root.mainloop()
