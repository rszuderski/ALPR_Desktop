from pathlib import Path
import hashlib
import tkinter as tk
import pytest
from auto_annotation_tool.gui.z4_research_dataset import show_package, PackageMaterial, PackageReference
from auto_annotation_tool.ranking.research_dataset import DatasetPackage, upgrade_reference_package
from test_research_dataset_package import pack_fixture


def test_existing_z4_canvas_reads_portable_gt_without_mutation(tmp_path):
    source,crops,_=pack_fixture(tmp_path)
    path=upgrade_reference_package(source,tmp_path/"portable.alprdataset",crop_root=crops)
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    p=DatasetPackage(path);root=tk.Tk();root.withdraw()
    errors=[];root.report_callback_exception=lambda *args:errors.append(args)
    try:
        host=show_package(root,p);root.update()
        assert host.readonly
        assert len(host.subject_tree.get_children())==1
        assert host._image.size==(40,30)
        assert host._canvas_editor.reference_source is not None
        assert host.source.policy("p1")["gt_editable"] is False
        with pytest.raises(PermissionError):host.session.empty(host.current_invocation)
        host._canvas_editor.selected="p1"
        button=next(w for w in host.toolbar.winfo_children() if hasattr(w,"cget") and w.winfo_class()=="TButton" and w.cget("text")=="Crop GT i znaki")
        button.invoke();root.update()
        host.close();root.update()
    finally:root.destroy();p.close()
    assert not errors
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before



def test_pose_exception_uses_source_bbox_for_display_without_rewriting_quad(tmp_path):
    import json
    from test_research_dataset_package import write_legacy
    from auto_annotation_tool.gui.z4_research_dataset import PackageCanvasSource
    original, _, contents = pack_fixture(tmp_path)
    scenes = json.loads(contents['gt/scoring_reference.json'])
    plate = scenes[0]['plates'][0]
    plate['quad'] = list(reversed(plate['quad']))
    original_quad = json.loads(json.dumps(plate['quad']))
    plate['pose_eligible'] = False
    contents['gt/scoring_reference.json'] = json.dumps(scenes).encode()
    write_legacy(original, contents)
    package = DatasetPackage(original)
    try:
        material = PackageMaterial(package)
        reference = PackageReference(material)
        item = reference.state(material.order[0])['objects'][0]
        assert item['quad'] == original_quad
        assert item['localization_quad'] == [[1,1],[20,1],[20,10],[1,10]]
        assert item['source_bbox'] == plate['bbox']
        assert item['pose_eligible'] is False
        assert PackageCanvasSource.geometry_style(None, item)['label'] == 'GT bbox / Pose N/A'
        assert package.scenes[0]['plates'][0]['quad'] == original_quad
    finally:
        package.close()
