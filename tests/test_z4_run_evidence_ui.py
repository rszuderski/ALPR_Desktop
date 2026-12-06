from pathlib import Path
import tkinter as tk
import time
from auto_annotation_tool.gui.z4_run_evidence import open_run_audit
from test_training_run_evidence import fixture
from test_native_training_evidence_audit import dataset
from auto_annotation_tool.training.model_provenance import build_dataset_training_provenance
from auto_annotation_tool.training.evidence_audit import build_audit


def wait(root, condition, timeout=15):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        root.update()
        if condition():return
        time.sleep(.01)
    raise AssertionError("Native audit UI timeout")


def test_z4_audit_projects_verified_record_and_exports_same_data(tmp_path,monkeypatch):
    run=fixture(tmp_path);d=dataset(tmp_path)
    run.update(dataset_path=str(d),training_target="plate",training_dataset_snapshot=build_dataset_training_provenance(d,target="plate"))
    root=tk.Tk();root.withdraw();errors=[]
    root.report_callback_exception=lambda *args:errors.append(args)
    try:
        w=open_run_audit(root,[run],saved_report=build_audit([run]))
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)
        model_tree=next(x for x in descendants(w) if x.winfo_class()=="Treeview")
        wait(root,lambda:w._audit_state['report'] is not None)
        values=model_tree.item(model_tree.get_children()[0])["values"]
        assert values[2:4]==[1,2]
        export=next(x for x in descendants(w) if x.winfo_class()=="TButton" and x.cget("text").startswith("Eksportuj"))
        monkeypatch.setattr("auto_annotation_tool.gui.z4_run_evidence.filedialog.askdirectory",lambda **kw:str(tmp_path/"export"))
        export.invoke()
        wait(root,lambda:bool(list((tmp_path/"export").glob("*/models.csv"))))
        wait(root,lambda:str(export.cget("state"))=="normal")
        w.event_generate("<<Close>>")
    finally:root.destroy()
    assert not errors
