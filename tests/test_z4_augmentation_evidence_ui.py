import time,tkinter as tk
from pathlib import Path
from test_augmentation_evidence import make_audit
from auto_annotation_tool.gui.z4_augmentation_evidence import AugmentationWindow
from auto_annotation_tool.training.augmentation_evidence import verify_export


def wait(root,condition,timeout=30):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        root.update()
        if condition():return
        time.sleep(.02)
    raise AssertionError('UI condition timeout')


def test_two_real_images_survive_zoom_filter_navigation_and_native_export(tmp_path,monkeypatch):
    audit,dataset=make_audit(tmp_path);root=tk.Tk();root.withdraw();errors=[];root.report_callback_exception=lambda *args:errors.append(args)
    w=AugmentationWindow(root,audit)
    try:
        wait(root,lambda:w.data and all(c.original_image is not None for c in w.canvases))
        assert len(w.list.get_children())==2
        assert w.canvases[0].original_image.getpixel((0,0))!=(w.canvases[1].original_image.getpixel((0,0)))
        w.fit();root.update();assert not errors
        w.move(1);wait(root,lambda:w.current_pair['record_index']==1 and all(c.original_image is not None for c in w.canvases))
        assert w.canvases[0].original_image.getpixel((0,0))[0] in range(120,135)
        w.search.set('synth-a');wait(root,lambda:len(w.list.get_children())==1 and w.current_pair['record_index']==0)
        monkeypatch.setattr('auto_annotation_tool.gui.z4_augmentation_evidence.filedialog.askdirectory',lambda **kw:'')
        w.export();assert not w.busy
        monkeypatch.setattr('auto_annotation_tool.gui.z4_augmentation_evidence.filedialog.askdirectory',lambda **kw:str(tmp_path/'export'))
        w.export();wait(root,lambda:w.exported_path is not None)
        assert len(list((Path(w.exported_path)/'figures').glob('*.png')))==2 and verify_export(w.exported_path)
        assert 'NOT_AVAILABLE' in w.comparison_status.get()
        w.search.set('absent');wait(root,lambda:not w.list.get_children());assert all(c.original_image is None for c in w.canvases)
        assert not errors
    finally:w.destroy();root.update();root.destroy()
