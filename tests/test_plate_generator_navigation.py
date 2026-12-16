"""Scrolling, raster reuse and annotation alignment in the PZ1 generator."""
import time
import tkinter as tk
import weakref
from tkinter import ttk
from types import SimpleNamespace

import numpy as np
import pytest

from auto_annotation_tool.gui import z4_procedural_plan as plan
from auto_annotation_tool.gui.plate_generator_preview import region_covers, screen_transform, view_region
from auto_annotation_tool.gui.synthetic_plate_generator import PlateGeneratorWindow
from auto_annotation_tool.synthetic_plates.backend import CPUBackend
from auto_annotation_tool.synthetic_plates.render import render_clean
from auto_annotation_tool.synthetic_plates.viewport import viewport
from auto_annotation_tool.training import pz1_protocol as protocol
from test_pz1_protocol_ui import make_native_host, pump
from test_pz1_semantic_ui import close


@pytest.mark.parametrize("scale,pan", [(1, (0, 0)), (2, (83, -51)), (4, (-140, 37)), (8, (11, 6))])
@pytest.mark.parametrize("mode", ["pixels", "smooth"])
def test_visible_tile_matches_full_raster(scale, pan, mode):
    dimensions, size = (64, 32), (199, 157)
    sample = SimpleNamespace(image=np.arange(32*64*3, dtype=np.uint8).reshape(32, 64, 3))
    _, origin = screen_transform(dimensions, size, scale, pan)
    region = view_region(dimensions, size, origin, scale)
    assert region_covers(region, size, dimensions, origin, scale)
    x, y, w, h = region
    local = origin[0] - x, origin[1] - y
    tile = viewport(sample, (w, h), local, scale, mode, CPUBackend())
    full = viewport(sample, size, origin, scale, mode, CPUBackend())
    shown = np.full_like(full, (34, 39, 35))
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x+w, size[0]), min(y+h, size[1])
    shown[top:bottom, left:right] = tile[top-y:bottom-y, left-x:right-x]
    np.testing.assert_array_equal(shown, full)


@pytest.mark.parametrize("scale", [1, 2, 4, 8])
def test_each_pixel_of_drag_moves_one_pixel_on_odd_sized_canvas(scale):
    positions = [screen_transform((1024, 256), (999, 551), scale, (i, -i))[1]
                 for i in range(-9, 10)]
    for (x, y), (next_x, next_y) in zip(positions, positions[1:]):
        assert (next_x-x, next_y-y) == (1, -1)


def test_large_zoom_is_bounded_and_refreshes_when_exposing_new_pixels():
    dims, size = (2048, 512), (1001, 551)
    scale, origin = screen_transform(dims, size, 16, (0, 0))
    x, y, w, h = view_region(dims, size, origin, scale)
    assert (w, h) == (size[0]+128, size[1]+128)
    for dx in (-65, -64, 0, 64, 65):
        moved = origin[0]+dx, origin[1]
        assert region_covers((x+dx, y, w, h), size, dims, moved, scale) == (abs(dx) <= 64)
    assert view_region(dims, size, origin, scale, fixed_target=True) == (0, 0, *size)
    assert view_region(dims, (4096, 2048), origin, scale)[2:] == (4096, 2048)


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    root = tk.Tk()
    errors = []
    root.report_callback_exception = lambda _, error, tb: errors.append(error)
    root.geometry("1366x768")
    root.tk.call("tk", "scaling", 120/72)
    # Use a known sample in the canvas test and keep generation out of layout tests.
    monkeypatch.setattr(PlateGeneratorWindow, "preview", lambda self: None)
    try:
        host = make_native_host(root, tmp_path/"workspace", monkeypatch)
        host._pz1_protocol_var.set(protocol.SYNTHETIC)
        plan.switch_protocol(host)
        pump(root, .1)
        plan.open_config(host)
        window = host._procedural_plate_window
        window.maxsize(3000, 2000)
        window.geometry("1649x980+0+0")
        pump(root, .15)
        yield window
        window._close()
        pump(root, .05)
        assert not errors
    finally:
        close(root)


def test_close_releases_tcl_variables_even_while_window_is_referenced(recipe):
    variables = [weakref.ref(v) for v in vars(recipe).values() if isinstance(v, tk.Variable)]
    variables.extend(weakref.ref(v) for pair in recipe.variables.values() for v in pair)
    assert variables and all(ref() is not None for ref in variables)
    recipe._close()
    assert all(ref() is None for ref in variables)


def test_recipe_wheel_ownership_and_no_blank_scroll(recipe):
    sc, bar, table = recipe.settings_canvas, recipe.settings_bar, recipe.batch_table
    body, = sc.winfo_children()
    assert sc.yview() == (0., 1.) and not bar.winfo_ismapped()
    sc.yview_moveto(1)
    assert sc.canvasy(0) == 0
    recipe.geometry("1366x660+0+0")
    # Ensure overflow even with compact platform fonts.
    body.configure(padding=(10, 0, 6, 240))
    pump(recipe, .1)
    assert bar.winfo_ismapped() and bar.get()[1] < 1
    assert bar.get() == pytest.approx(sc.yview())
    original = recipe.config()
    for control in (recipe.image_count_label, bar, sc):
        sc.yview_moveto(0)
        control.event_generate("<MouseWheel>", delta=-30)
        quarter = sc.canvasy(0)
        control.event_generate("<MouseWheel>", delta=-90)
        assert sc.canvasy(0) > quarter > 0
        control.event_generate("<MouseWheel>", delta=120)
        assert sc.canvasy(0) == 0
    # K4: the entire table belongs to the form. It has no inner scrolling
    # because all rows are visible. An inactive chart has the same owner.
    assert not recipe.number_editor.bar.winfo_ismapped()
    for control in (table, recipe.number_editor.wheel):
        sc.yview_moveto(0)
        control.event_generate("<MouseWheel>", delta=-120)
        assert table.yview()==(0.,1.) and sc.canvasy(0)>0
    assert recipe.config() == original
    sc.yview_moveto(1)
    assert sc.canvasy(0) > 0
    body.configure(padding=(10, 0, 6, 6))
    recipe.geometry("1649x980+0+0")
    pump(recipe, .1)
    assert not bar.winfo_ismapped() and sc.canvasy(0) == 0
    assert body.winfo_rooty() == sc.winfo_rooty()


def test_pan_moves_existing_raster_and_marks_together(recipe, monkeypatch):
    recipe.clean = recipe.hq_clean = render_clean("TPI309UU", "ordinary")
    monkeypatch.setattr(recipe, "_device_selection", lambda: "cpu")
    recipe.preview_style.set("Render HQ")
    recipe._view_mode_changed()
    deadline = time.monotonic() + 5
    while recipe.view_running and time.monotonic() < deadline:
        pump(recipe, .02)
    assert recipe._displayed_view and not recipe.view_running
    canvas = recipe.canvas
    before = {item: np.array(canvas.coords(item)) for item in canvas.find_withtag("plate")}
    # The AZ recipe starts with character boxes and GT, without an AT border.
    assert {canvas.type(item) for item in before} == {"image", "rectangle"}
    assert not recipe.show_plate.get() and canvas.find_withtag("plate_text")
    photo = recipe.tk_image
    serial = recipe.view_serial
    canvas.event_generate("<ButtonPress-1>", x=50, y=50)
    for dx in range(1, 101):
        canvas.event_generate("<B1-Motion>", x=50+dx, y=61, state=256)
    canvas.event_generate("<ButtonRelease-1>", x=151, y=61)
    assert recipe.drag is None and recipe.pan == (101, 11)
    assert recipe.tk_image is photo and recipe.view_serial == serial
    for item, initial in before.items():
        np.testing.assert_allclose(np.array(canvas.coords(item)) - initial, [101, 11] * (len(initial)//2))
    assert canvas.coords("plate_text")[0] == canvas.winfo_width()/2
    recipe.show_boxes.set(False)
    recipe.draw()
    assert recipe.tk_image is photo and not recipe.view_running
    assert all(canvas.type(item) != "rectangle" for item in canvas.find_all())

    scale = recipe.last_view_scale
    for _ in range(4):
        canvas.event_generate("<MouseWheel>", delta=30)
    assert recipe.zoom == pytest.approx(scale * 1.15)
    # Switch source while the first zoom is in flight. Only the new source
    # may be presented, including intermediate images during a burst.
    seen = []
    present = recipe._present_view

    def record(request, *args):
        seen.append(request["mode"])
        present(request, *args)

    monkeypatch.setattr(recipe, "_present_view", record)
    recipe.preview_style.set("MZ pikselowy")
    recipe._view_mode_changed()
    canvas.event_generate("<MouseWheel>", delta=-120)
    deadline = time.monotonic() + 5
    while recipe.view_running and time.monotonic() < deadline:
        pump(recipe, .02)
    assert seen and set(seen) == {"pixels"}
    assert not recipe.view_running and recipe.view_pending is None
    assert recipe._displayed_view["zoom"] == recipe.zoom
