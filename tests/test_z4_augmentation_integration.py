from pathlib import Path
import tkinter as tk
from test_z4_augmentation_evidence_ui import wait
from test_training_run_evidence import fixture
from test_augmentation_evidence import make_audit
from auto_annotation_tool.gui.z4_run_evidence import open_run_audit
from auto_annotation_tool.training.evidence_audit import build_audit
from auto_annotation_tool.training.augmentation_evidence import build_pairs


def test_existing_z4_action_opens_selected_dataset_and_native_run_callback(tmp_path):
    audit,dataset=make_audit(tmp_path);run=fixture(tmp_path/'training')
    run.update(dataset_path=str(dataset),training_target='char',training_dataset_snapshot=audit['datasets'][str(dataset)]['current_fingerprint'])
    root=tk.Tk();root.withdraw();seen=[];errors=[];root.report_callback_exception=lambda *args:errors.append(args)
    report=build_audit([run])
    window=open_run_audit(root,[run],on_run=lambda value:seen.append(value),saved_report=report,saved_augmentation=build_pairs(report))
    try:
        wait(root,lambda:str(window._augmentation_button.cget('state'))=='normal')
        window._augmentation_button.invoke();panel=window._augmentation_window
        wait(root,lambda:panel.dataset is not None and all(c.original_image is not None for c in panel.canvases))
        panel.run_button.invoke();assert seen==[run]
        assert panel.dataset['key']==str(dataset)
        panel.destroy();root.update();assert not errors
    finally:
        window.tk.call(window.protocol('WM_DELETE_WINDOW'));root.destroy()
