"""Render the real Desktop components in an isolated acceptance workspace."""
import os
from pathlib import Path
import sys
import tempfile

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
TEST=Path(tempfile.gettempdir())/'ALPR_WORKER_GUI_20261209'
os.environ['ALPR_DATA_DIR']=str(TEST/'settings')
os.environ['ALPR_WORKSPACE_DIR']=str(TEST/'Workspace')
os.environ['PYTHONIOENCODING']='utf-8'
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')

from windows_dpi import enable_windows_dpi_awareness
enable_windows_dpi_awareness()
import tkinter as tk
from PIL import ImageGrab
from auto_annotation_tool.gui.app import AutoAnnotationApp
from auto_annotation_tool.gui import compute_stations
from alpr_worker.client import Stations
from alpr_worker.common import atomic_json

root=tk.Tk();root.title('ALPR Desktop — ODBIÓR WORKER NA KOPII');root.geometry('1400x900')
app=AutoAnnotationApp(root)
compute_stations.Stations=lambda: Stations(Path(tempfile.gettempdir())/'ALPR_WORKER_ACCEPT_20261209/client')
out=REPO/'output/ALPR_WORKER_20261209';out.mkdir(parents=True,exist_ok=True)
results=[]

def capture(window,name):
    window.update_idletasks()
    rect=(window.winfo_rootx(),window.winfo_rooty(),window.winfo_rootx()+window.winfo_width(),window.winfo_rooty()+window.winfo_height())
    ImageGrab.grab(bbox=rect).save(out/name)
    results.append(dict(file=name,rectangle=rect,scaling=float(root.tk.call('tk','scaling'))))

def manager():
    window=app._open_compute_stations()
    nodes=window.store.all()
    if nodes:window.nodes.selection_set(next(iter(nodes)))
    root.after(4500,lambda:manager_done(window))

def manager_done(window):
    window.lift();capture(window,'01_stations.png')
    window.toggle_pair();root.after(400,lambda:pair_done(window))

def pair_done(window):
    capture(window,'02_pairing.png');window.destroy()
    tab=app._ensure_tab_loaded('training',select=True)
    tab._ensure_step4_train_tab_built()
    tab.main_nb.select(tab.tab_train)
    tab._step4_train_unlocked=True
    keys=list(tab._compute_station_ids)
    if len(keys)>1:
        tab.compute_station_var.set(keys[1]);compute_stations.station_changed(tab)
    root.state('zoomed')
    root.after(4500,lambda:finish(tab))

def finish(tab):
    root.lift();capture(root,'03_z4_station.png')
    results.append(dict(station=tab.compute_station_var.get(),devices=list(tab.device_combo.cget('values')),summary=tab.compute_summary_var.get()))
    atomic_json(out/'gui_render.json',results)
    app._release_runtime_references()
    root.destroy()

root.after(1800,manager)
root.after(35000,lambda:root.destroy())
root.mainloop()
