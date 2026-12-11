"""Local preferences, real Tk state transitions, and read-only screen trials."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import json
import tkinter as tk
import pytest

from test_photo_material_workflow import selected
from test_photo_presentation_layout import pump
from test_final180_final_blockers import app_fixture, close_app, plan
from auto_annotation_tool.gui import final180_tv as tv, photo_material_ui as ui
from auto_annotation_tool.gui import mobile_import_preferences as prefs
from auto_annotation_tool.ranking import photo_reference as photo, final180_reference as ref
from auto_annotation_tool.ranking import photo_material as model, final180_markers as markers
from auto_annotation_tool.session import SessionManager
from auto_annotation_tool import config


def hashes(folder):
    return {p.relative_to(folder).as_posix():photo.digest(p) for p in folder.rglob('*') if p.is_file()}


@pytest.fixture
def settings(tmp_path,monkeypatch):
    store=SessionManager(tmp_path/'profile/session.json')
    monkeypatch.setattr(config,'SESSION',store)
    monkeypatch.setattr(prefs,'SESSION',store)
    return store


@pytest.fixture
def gui(selected,tmp_path,monkeypatch):
    root,app,errors=app_fixture(tmp_path,monkeypatch)
    app.use_material(selected)
    pump(root,lambda:app.material_preview.image is not None)
    yield root,app,errors
    close_app(root,app)


def test_independent_context_survives_restart_and_switch_clears_preferences(settings,selected,tmp_path,monkeypatch):
    imported=tmp_path/'imports';exported=tmp_path/'results'
    imported.mkdir();exported.mkdir()
    settings.set('ui','theme','keep')
    prefs.remember_material(selected)
    native=selected.reference(create=True);native.empty(selected.order[0]);prefs.remember_reference(selected)
    prefs.remember_successful_import([imported/'phone.alprsession'])
    prefs.remember_context(export_folder=str(exported),display={'device':'TV','width':1920,'height':1080})
    tv.remember_selection(5,tmp_path/'saved-show')
    assert prefs.saved_presentation()==str(tmp_path/'saved-show')
    prefs.remember_material(selected)
    before=hashes(selected.directory)
    fresh=SessionManager(settings.session_file);monkeypatch.setattr(prefs,'SESSION',fresh)
    assert prefs.last_material().material_id==selected.material_id
    assert prefs.initial_directory(kind='material_folder')==selected.root
    assert prefs.initial_directory()==imported and prefs.initial_directory(kind='export_folder')==exported
    assert prefs.get_context('references')[selected.material_id]==str(native.path)
    assert prefs.get_context('display')['device']=='TV' and prefs.saved_presentation()==''
    assert hashes(selected.directory)==before
    prefs.set_remember_enabled(False)
    prefs.remember_material(selected);prefs.remember_reference(selected);prefs.remember_successful_import([imported/'again.alprsession'])
    assert prefs.last_material() is None and prefs.saved_presentation()==''
    assert prefs.WORKFLOW not in fresh.data and fresh.get('ui','theme')=='keep'
    prefs.set_remember_enabled(True)
    assert prefs.last_material() is None and prefs.get_context('display') is None


def test_missing_or_changed_source_blocks_restoration_and_opens_picker(gui,selected,monkeypatch):
    root,app,errors=gui
    prefs.remember_material(selected)
    path=selected.verify(selected.order[0]);path.rename(path.with_suffix('.gone'))
    selected_calls=[]
    monkeypatch.setattr(app,'choose_photographs',lambda:selected_calls.append(True))
    app.source_material=None;app.prepared=None;app.material=None
    app.restore_material();root.update()
    assert selected_calls==[True] and app._selection_error
    assert str(app.start_btn.cget('state'))=='disabled'
    assert app.run is None and not errors


def test_legacy_material_context_wins_over_old_show_without_writes(settings,selected,tmp_path):
    settings.set('final_presentation','prepared_path',str(tmp_path/'old_saved_show'))
    before=hashes(selected.directory)
    assert prefs.has_material_context() and prefs.saved_presentation()==''
    assert prefs.last_material().material_id==selected.material_id
    assert hashes(selected.directory)==before and not settings.session_file.exists()
    prefs.set_remember_enabled(False);prefs.set_remember_enabled(True)
    assert not prefs.has_material_context() and prefs.saved_presentation()==''


def test_trial_is_transient_uses_same_f3_geometry_and_esc_preserves_context(gui,selected,monkeypatch):
    root,app,errors=gui
    before=hashes(selected.directory);mode=app.mode;status=app.status.get()
    monkeypatch.setattr(model,'prepare_presentation',lambda *a,**k:pytest.fail('Trial prepared a saved show'))
    monkeypatch.setattr(tv,'PresentationRun',lambda *a,**k:pytest.fail('Trial created a PC run'))
    app.dwell.set('7');app.preview_calibration()
    assert app.mode=='CALIBRATION' and app.prepared is None and app.manifest is None and app.run is None
    trial=app.calibration_preview
    assert trial['manifest']['layout']==markers.layout_f3(1920,1080)
    assert trial['identity']['phase']=='T' and trial['identity']['test_binding']['purpose']=='TEST_ONLY'
    assert trial['identity']['test_binding']['entries'][0]['exposure_id'] is None
    assert app.pending_id is None and app.cache is None and app.viewer.bind('<space>')==''
    assert app.calibration_btn.cget('text')=='Zamknij próbę' and str(app.start_btn.cget('state'))=='disabled'
    assert 'PRÓBA' in app.status.get() and hashes(selected.directory)==before
    # Dispatch the actual Tcl binding (no global keyboard/mouse automation).
    command=app.viewer.bind('<Escape>').split('[')[1].split()[0]
    root.tk.call(command,*(['0']*19))
    assert app.viewer is None and app.mode==mode and app.status.get()==status and app.dwell.get()=='7'
    assert hashes(selected.directory)==before and not errors


def test_monitor_loss_resolution_change_and_renumbering_require_real_identity(gui,monkeypatch):
    root,app,errors=gui
    first=dict(name='DISPLAY1',w=1920,h=1080,x=0,y=0,verified=True,primary=True,display_path={'device_path':'INTERNAL'})
    second=dict(first,name='DISPLAY2',x=1920,primary=False,display_path={'device_path':'TV'})
    screens=[first,second];monkeypatch.setattr(tv.monitor_dpi,'final_monitors',lambda:deepcopy(screens))
    app._selected_display=None;app.refresh_monitors();app.screen_choice.set(app.monitor_names[1])
    assert app._current_monitor()['display_path']['device_path']=='TV'
    assert app.screen_choice.get()=='Ekran 2 — 1920 × 1080'
    screens.pop();app.refresh_monitors()
    with pytest.raises(ValueError):app._current_monitor()
    assert str(app.start_btn.cget('state'))=='disabled'
    screens.append(dict(second,name='DISPLAY3'));app.refresh_monitors()
    assert app._monitor_requires_choice  # Reconnection is visible, never a silent switch.
    app.screen_choice.set(app.monitor_names[1]);assert app._current_monitor()['name']=='DISPLAY3'
    screens[1]['w']=1280;app.refresh_monitors()
    with pytest.raises(ValueError):app._current_monitor()
    app.screen_choice.set(app.monitor_names[1]);assert app._current_monitor()['w']==1280
    assert not errors


def test_explicit_profile_trial_and_saved_plan_use_identical_geometry(gui,selected):
    root,app,errors=gui
    app.layout_version=markers.F2_CLEAR_LAYOUT
    app.preview_calibration();board=deepcopy(app.calibration_preview['manifest']['layout'])
    app.close_calibration();app.prepare_material()
    pump(root,lambda:app.mode!='PREPARING')
    assert app.manifest['layout']==board and app.run is None and not errors


def test_gt_action_labels_and_editor_open_do_not_create_gt(gui,selected):
    root,app,errors=gui
    assert app.edit_reference_btn.cget('text')=='Utwórz oznaczenia'
    editor=app.edit_material_reference();root.update()
    assert not selected.default_output.exists()
    assert app.edit_material_reference() is editor
    editor.close();root.update()
    assert not selected.default_output.exists()
    gt=selected.reference(create=True);gt.empty(selected.order[0]);app.refresh_material_reference()
    assert app.edit_reference_btn.cget('text')=='Kontynuuj oznaczanie'
    for key in selected.order:gt.empty(key)
    app.refresh_material_reference();assert app.edit_reference_btn.cget('text')=='Otwórz oznaczenia'
    bad=json.loads(gt.path.read_text('utf-8'));bad['source_manifests']={'wrong':'a'*64}
    gt.path.write_text(json.dumps(bad),encoding='utf-8');before=gt.path.read_bytes()
    app.refresh_material_reference()
    assert str(app.edit_reference_btn.cget('state'))=='disabled' and 'niezgodne' in app.reference_reason.get()
    assert str(app.reference_menu_btn.cget('state'))=='normal' and gt.path.read_bytes()==before
    assert not errors


def test_frozen_gt_can_be_browsed_without_any_writes(gui,selected,tmp_path):
    root,app,errors=gui
    from test_final180_desktop import material as audited_material
    prepared=ref.freeze(audited_material(tmp_path/'frozen_fixture'),tmp_path/'frozen_plan',dwell_seconds=2)
    app.loaded(prepared);app.source_material=None;app.refresh_plan()
    before=hashes(prepared)
    assert app.edit_reference_btn.cget('text')=='Przejrzyj (zamrożone)'
    editor=app.edit_material_reference();root.update()
    assert editor.readonly
    editor.select(editor.session.material.order[1]);editor.source.empty()
    assert not editor.source.commit(lambda:pytest.fail('Frozen edit dispatched'))
    editor.close();root.update()
    assert hashes(prepared)==before and not errors


def test_stop_resume_primary_uses_existing_segment_semantics_and_clears_clock(gui,selected,monkeypatch):
    root,app,errors=gui
    prepared,_=model.prepare_presentation(selected,screen=(1920,1080),dwell_seconds=2)
    app.loaded(prepared)
    clock=NS(value=1000)
    app.run=tv.PresentationRun(prepared,app.manifest,clock=lambda:clock.value)
    app.run.present(0,{},lambda:None);app.mode='RUNNING';app.clock.set('Odliczanie 5')
    app.abort()
    assert app.mode=='STOPPED' and 'Odliczanie' not in app.clock.get()
    assert app.start_btn.cget('text')=='Wznów pokaz'
    directory=app.run.directory
    calls=[];monkeypatch.setattr(app,'begin_countdown',lambda **kw:calls.append(kw))
    app.primary_action();assert calls==[{'resume':directory}]
    resumed=tv.PresentationRun(prepared,app.manifest,resume=directory,clock=lambda:clock.value)
    assert resumed.next_index==1 and resumed.segment==2
    resumed.stop();assert not errors
    app.mode='COMPLETED';app._post_roll_hold=True;app.refresh_plan()
    assert app.show_state.get()=='Zakończony · plansza końcowa'
    app._post_roll_hold=False;app.refresh_plan()
    assert app.start_btn.cget('text')=='Nowy pokaz'
