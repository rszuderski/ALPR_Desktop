from pathlib import Path
import ast
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8-sig")


def test_mt_preview_is_full_image_not_plate_surface():
    source = read("auto_annotation_tool/gui/z4_augmentation_modal.py")
    assert 'self._scene_viewport_visible: bool = self.target != "plate"' in source
    assert 'desired_scene_visible = (self.target != "plate" and key != "geometry") or key == "illumination"' in source
    assert 'if scene_visible:' in source
    assert 'self.scene_plate_texture_var.set(True)' in source


def test_mt_ui_exposes_scene_lights_without_plate_geometry():
    source = read("auto_annotation_tool/gui/z4_augmentation_modal.py")
    assert 'if active_toolbox == "illumination":' in source
    assert "Oświetlenie pełnej sceny" in source
    assert "Pogoda pełnej sceny" in source
    # Evaluate the real guard: extra MZ view conditions must not break this
    # check, and MT must short-circuit before accessing plate-local controls.
    tree=ast.parse(source)
    method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_draw_vector_overlay')
    guard=next(n for n in ast.walk(method) if isinstance(n,ast.If) and
        any(isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='_draw_headlight_handles'
            for statement in n.body for c in ast.walk(statement)))
    condition=compile(ast.Expression(guard.test),'<MT light guard>','eval')
    host=SimpleNamespace(target='plate',_active_toolbox='illumination',_normalize_toolbox_key=lambda k:k)
    assert eval(condition,{'self':host,'geometry_view':False}) is True
    assert eval(condition,{'self':host,'geometry_view':True}) is False


def test_mt_profile_forces_crop_only_controls_off():
    source = read("auto_annotation_tool/gui/z4_augmentation_modal.py")
    assert "wet_reflection_strength = 0.0" in source
    assert "False if is_plate_dataset else bool(self.scene_plate_texture_var.get())" in source
    assert "0.0\n            if is_plate_dataset\n            else float(self.dark_relief_var.get() or 0.0)" in source


def test_backend_sanitizes_old_presets_for_mt_full_scene():
    source = read("auto_annotation_tool/training/dataset_augmentation.py")
    start = source.index("def _effective_image_profile")
    guard = source[start:source.index("def _apply_image_postprocess", start)]
    assert 'if _profile_task_target(profile) == "plate":' in guard
    required = (
        "scene_plate_texture_enabled=False",
        "dark_relief_strength=0.0",
        "water_film_strength=0.0",
        "wet_reflection_strength=0.0",
        "plate_reflect_glare_strength=0.0",
        "dirt_flow_points=0",
    )
    for token in required:
        assert token in guard
    assert "rain_edge_mist_strength=0.0" in guard
    assert "traffic_headlight_strength=0.0" not in guard
