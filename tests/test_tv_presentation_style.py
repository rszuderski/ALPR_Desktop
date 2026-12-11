"""Local TV palette survives real Desktop style maps; no camera/TV commands."""
from copy import deepcopy
from itertools import product
from types import SimpleNamespace as NS
from unittest.mock import patch
from tkinter import ttk
import pytest
from test_station_window_ux import window,isolated
from auto_annotation_tool.gui import app_style_setup,app_theme_runtime,station_messages as words
from auto_annotation_tool.gui.app_theme_definitions import THEME_DEFINITIONS
from auto_annotation_tool.gui import photo_presentation_layout as ui
from auto_annotation_tool.gui.station_photometry_panel import PhotometryPanel


def host_palette(root,theme):
    app=NS(root=root,style=ttk.Style(root),themes=THEME_DEFINITIONS,current_theme_key=theme,
        _ensure_horizontal_scale_style_assets=lambda **_:None)
    app.get_list_selection_colors=lambda:(app.palette['selection_bg'],app.palette['selection_fg'])
    app._get_scrollbar_colors=lambda **_:(app.palette['scrollbar_track'],app.palette['scrollbar_thumb'],app.palette['scrollbar_thumb_hover'])
    app_style_setup.setup_style(app,theme)
    app_theme_runtime._apply_theme_to_widget_tree(app,root)
    root.update()
    return app


def test_local_control_states_and_popups_survive_light_dark_light(window):
    root,app,station,errors=window
    with patch.object(PhotometryPanel,'start'):
        station.open_photometry();root.update();panel=station.photometry_panel
        panel.toggle_settings();root.update()
        assert panel.focus_button.winfo_width()>=panel.focus_button.winfo_reqwidth()
        for theme in ('light_visual_cs','dark_visual_cs','light_visual_cs'):
            host=host_palette(root,theme);style=host.style
            assert style.lookup('TCheckbutton','background',('disabled',))==host.palette['bg']
            assert style.theme_use()=='clam'
            flags=('selected','disabled','active','focus','pressed','alternate')
            for enabled in product((False,True),repeat=len(flags)):
                state=tuple(k for k,on in zip(flags,enabled) if on)
                assert style.lookup('PhotoShow.TCheckbutton','background',state) in (ui.CARD,ui.BUTTON)
                assert style.lookup('PhotoShow.TCheckbutton','foreground',state) in (ui.TEXT,ui.DISABLED)
                assert style.lookup('PhotoShow.TCheckbutton','indicatorforeground',state) in (ui.ACCENT,ui.DISABLED)
            assert str(panel.ev_box.cget('style'))=='PhotoShow.TSpinbox'
            assert style.lookup('PhotoShow.TSpinbox','fieldbackground',('disabled',))==ui.BUTTON
            assert style.lookup('Station.Treeview','background',('selected',))==ui.SELECTION
            assert style.lookup('PhotoShow.Vertical.TScrollbar','troughcolor')==ui.BG
            for combo in (app.monitor_combo,station.capture_combo,panel.res_combo):
                popup=combo.tk.call('ttk::combobox::PopdownWindow',str(combo))
                assert combo.tk.call(str(popup)+'.f.l','cget','-background')==ui.CARD
            assert str(app.reference_menu.cget('background'))==ui.CARD
            assert str(app.reference_menu.cget('activebackground'))==ui.SELECTION
    assert not errors


def test_palette_switch_preserves_views_image_area_and_research_state(window):
    root,app,station,errors=window
    before=deepcopy(station.doc);original=station.path.read_bytes() if station.path.exists() else None
    with patch.object(PhotometryPanel,'start'):
        station.open_photometry();root.update();panel=station.photometry_panel
        panel.auto_refresh.set(False);station.window.geometry('1500x950');root.update()
        host_palette(root,'light_visual_cs')
        size=(panel.preview.winfo_width(),panel.preview.winfo_height());owner=panel.owner
        host_palette(root,'dark_visual_cs')
        assert (panel.preview.winfo_width(),panel.preview.winfo_height())==size
        assert size[1]>station.window.winfo_height()*.65
        assert panel.owner is owner and not panel.auto_refresh.get()
        assert station.doc==before and (station.path.read_bytes() if station.path.exists() else None)==original
        assert [station.notebook.tab(t,'text') for t in station.notebook.tabs()]==['Pokaz fotografii','Geometria','Obraz i optyka']
    assert not errors


def test_operator_language_keeps_missing_facts_and_denominators():
    doc=dict(status='STALE',actual_measurement={},recording_readiness=dict(status='NO_GO',
        mt_invocation_count=12,mt_final_result_missing_count=1,mt_stopped_before_final_result_count=1,
        dropped_sample_count=0,dropped_telemetry_count=0))
    before=deepcopy(doc);text=words.calibration(doc)+'\n'+words.recording(doc)
    assert 'Podgląd kamery pozostaje dostępny' in text
    assert '1 z 12' in text and 'zatrzymanie analizy' in text and 'Nie można rozpocząć eksperymentu' in text
    assert 'poprawka kończenia sesji' in text and doc==before
    for code in ('H/ROI PASS','VERIFIED','STALE','N/A','TEST_ONLY','NO_GO'):
        message=words.problem(code)
        assert not any(token in message for token in ('H/ROI','VERIFIED','STALE','N/A','TEST_ONLY','NO_GO','niekompletne dowody'))
    for source in ('N/A: brak aktualnego zapisu ROI Androida.','Pole fotografii wychodzi poza ROI telefonu.',
                   'Znaczniki wchodzą do ROI telefonu.','ROI należy do innego rastra CameraX.'):
        assert 'ROI' not in words.problem(source) and 'obszar' in words.problem(source).lower()
    assert 'nie podaje liczby' in words.recording({'recording_readiness':{'status':'NO_GO'}})
