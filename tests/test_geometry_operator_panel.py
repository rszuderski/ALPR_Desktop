"""Geometry operator flow on isolated Tk/data fixtures; no device commands."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock,patch
import hashlib,io,json,time,tkinter as tk,zipfile
import pytest
from PIL import Image
from test_station_window_ux import window,isolated
from test_final500_station import synthetic_capture,monitor
from auto_annotation_tool.gui.station_photometry_panel import PhotometryPanel
from auto_annotation_tool.gui import final_station as ui
from auto_annotation_tool.ranking import station_geometry as g,station_photometry as phot


def tab_bounds(nb):
    """Native Notebook hit rectangles, in actual Tk/Windows pixel coordinates."""
    def at(x,y):
        try:return int(nb.index(f'@{x},{y}'))
        except tk.TclError:return None
    ys=[y for y in range(90) if at(20,y)==0];assert ys
    middle=(min(ys)+max(ys))//2;xs={i:[] for i in range(len(nb.tabs()))}
    for x in range(nb.winfo_width()):
        index=at(x,middle)
        if index is not None:xs[index].append(x)
    result=[]
    for index,positions in xs.items():
        assert positions
        centre=(min(positions)+max(positions))//2
        heights=[y for y in range(90) if at(centre,y)==index]
        result.append([nb.winfo_rootx()+min(positions),nb.winfo_rooty()+min(heights),
            max(positions)-min(positions)+1,max(heights)-min(heights)+1])
    return result


def prepare(window,monkeypatch,tmp_path):
    root,app,s,errors=window
    capture,ticket=synthetic_capture(tmp_path,monkeypatch,session_state='PARTIAL')
    s.doc.update(captures=[capture],technical_display_sha256=ticket['sha256'],selected_capture=capture['capture_id'])
    s.doc=g.seal(s.doc);s.refresh_captures()
    with patch.object(PhotometryPanel,'start'):p=s.ensure_preview()
    with zipfile.ZipFile(capture['archive_path']) as z:
        image=Image.open(io.BytesIO(z.read(capture['representative']['source_image']['entry']))).convert('RGB')
    png=io.BytesIO();image.save(png,format='PNG')
    meta=dict(frame_id='SYNTHETIC_LIVE_PREVIEW',source_timestamp_nanos=123,
        png_sha256=hashlib.sha256(png.getvalue()).hexdigest(),rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest())
    p.active=True;p.preview_ready=True;p.scene={'profile':deepcopy(s.doc)}
    p.last={'status':'MEASURED','qr':{'pair_verified':True},'chart_content':{'status':'PASS'},'profile_geometry_verified':True}
    p._display_frame(image,meta,live=True)
    monkeypatch.setattr(app,'_select_monitor',monitor)
    return root,app,s,p,capture


def test_fixed_tab_rectangles_shared_header_and_preview_survive_all_views(window):
    root,app,s,errors=window
    from test_tv_presentation_style import host_palette
    with patch.object(PhotometryPanel,'start'):
        p=s.ensure_preview();image=Image.new('RGB',(90,120));p._display_frame(image,{},live=True)
        p.auto_refresh.set(False);host_palette(root,'light_visual_cs');root.update();time.sleep(.05);root.update()
        original=tab_bounds(s.notebook);size=s.window.geometry();tabs=s.notebook.tabs();owner=p.owner
        for page in (app.presentation_page,s.photo_view,s.geometry_view,app.presentation_page,s.geometry_view):
            s.notebook.select(page);root.update();time.sleep(.05);root.update()
            assert tab_bounds(s.notebook)==original
            assert s.window.geometry()==size and s.notebook.tabs()==tabs
            assert s.header.winfo_ismapped() and s.header.winfo_rooty()>=original[0][1]+original[0][3]
            assert p.preview.original_image is image and p.owner is owner and not p.auto_refresh.get()
    assert not errors


def test_archived_optical_image_never_becomes_geometry_live_image(window):
    root,app,s,errors=window
    with patch.object(PhotometryPanel,'start'):
        p=s.ensure_preview();image=Image.new('RGB',(90,120))
        before=s.geometry_info.get();p._display_frame(image,{},live=False);p._tick_age()
        assert s.geometry_preview.original_image is None and s.geometry_info.get()==before
        p._display_frame(image,{'frame_id':'HOST_LIVE'},live=True);p._tick_age()
        assert '90 × 120' in s.geometry_info.get()
        p._display_frame(Image.new('RGB',(40,50)),{},live=False);p._tick_age()
        assert s.geometry_preview.original_image is image and '90 × 120' in s.geometry_info.get()
        assert '40 × 50' not in s.geometry_info.get()
    assert not errors


def test_first_geometry_entry_does_not_resize_viewer(isolated,monkeypatch):
    from test_final180_final_blockers import app_fixture,close_app
    from test_final500_station import synthetic_project
    project,_=synthetic_project(isolated);root,app,errors=app_fixture(isolated,monkeypatch)
    try:
        app.window.deiconify();app.window.geometry('960x800+30+40');root.update();before=app.window.geometry()
        with patch.object(PhotometryPanel,'start'):
            s=ui.StationWindow(app,*ui.read_context(project));app.station_window=s;s.show_view('geometry');root.update()
        assert app.window.geometry()==before
        assert not errors
    finally:close_app(root,app)


def test_archive_is_readonly_and_cannot_replace_latest_failed_measurement(window,monkeypatch,tmp_path):
    root,app,s,p,old=prepare(window,monkeypatch,tmp_path)
    try:
        bad=deepcopy(old);bad.update(capture_id='LATEST_FAILURE',status='NOT_VERIFIED',qualified_frames=0)
        s.doc['captures'].append(bad);s.doc=g.seal(s.doc);s.refresh_captures()
        before=deepcopy(s.doc);distance=s.distance.get()
        assert s.capture()['capture_id']==bad['capture_id'] and not s.can_accept_geometry()
        assert not s.capture_combo.winfo_ismapped()
        assert all(not hasattr(s,name) for name in ('overscan','focus','position'))
        s.measurement_details.set(True);root.update()
        s.capture_choice.set(next(k for k,v in s.capture_labels.items() if v==old['capture_id']))
        s.select_capture();root.update()
        assert not s.geometry_live and s.capture()['capture_id']=='LATEST_FAILURE'
        assert not s.can_accept_geometry() and s.doc==before and s.distance.get()==distance
        assert old['capture_id'] in s.archive_description.get() and old['session_id'] in s.archive_description.get()
        assert 'archiwalny' in s.archive_description.get() and s.capture_combo.winfo_ismapped()
        label=s.archive_label;canvas=s.geometry_side.canvas
        assert label.winfo_rooty()>=canvas.winfo_rooty()
        assert label.winfo_rooty()+label.winfo_height()<=canvas.winfo_rooty()+canvas.winfo_height()
        s.prepare_live_view()
        root.update();assert not s.capture_combo.winfo_ismapped()
        assert s.message.get().startswith('Bieżący podgląd:')
        assert s.geometry_live and s.geometry_preview.original_image is None and not s.can_accept_geometry()
    finally:p.active=False;p.busy=False


def test_geometry_reference_does_not_change_usb_scene_identity(window,monkeypatch,tmp_path):
    root,app,s,p,capture=prepare(window,monkeypatch,tmp_path)
    p.owner.controller.channel=Mock(connection_id='HOST_ONLY');p.owner.controller.state['connected']=True
    try:
        acquisition=p.scene;reference=dict(acquisition,profile={'sha256':'NEW_REFERENCE_ONLY'})
        request=Mock(return_value=({'frame_id':'HOST_FRAME'},b'host-bytes',Image.new('RGB',(16,16))))
        measure=Mock(side_effect=lambda *args:dict(status='MEASURED'))
        monkeypatch.setattr(phot,'request_frame',request);monkeypatch.setattr(phot,'measure',measure)
        monkeypatch.setattr(phot,'save_measurement',Mock());monkeypatch.setattr(p.owner,'post',Mock())
        rows=p._measure_three('',None,p.menu_epoch,scene=reference)
        assert len(rows)==3 and request.call_count==3 and measure.call_count==3
        assert all(call.args[1] is acquisition for call in request.call_args_list)
        assert all(call.args[2] is reference for call in measure.call_args_list)
    finally:p.active=False;p.busy=False;p.owner.controller.channel=None;p.owner.controller.state['connected']=False


@pytest.mark.parametrize('outcome',['ok','newer_recording','roi_failure','archive_changed','view_changed'])
def test_one_click_acceptance_rechecks_native_source_and_current_frames(window,monkeypatch,tmp_path,outcome):
    root,app,s,p,capture=prepare(window,monkeypatch,tmp_path)
    try:
        if outcome=='newer_recording':
            s.doc['recording_readiness']={'status':'NOT_VERIFIED','session_id':'LATER_INDEPENDENT_RECORDING'};s.doc=g.seal(s.doc)
        assert s.can_accept_geometry();before=deepcopy(s.doc);jobs=[];results=[]
        def enqueue(work,done=None,on_error=None):p.busy=True;jobs.append((work,done,on_error));return True
        monkeypatch.setattr(p,'run',enqueue)
        def rows(note,acceptance,epoch,*,scene):
            assert scene['profile']['status']=='AWAITING_VERIFICATION'
            assert scene['profile']['operator_checks']=={}
            result=[]
            for i in range(3):
                path=tmp_path/f'measured_{i}';path.mkdir()
                row=dict(source_frame_id=f'HOST_{i}',chart_content={'status':'PASS'})
                (path/'measurement.json').write_text(json.dumps(row),encoding='utf-8');result.append((path,row))
            if outcome=='view_changed':p.menu_epoch+=1
            return result
        monkeypatch.setattr(p,'_measure_three',Mock(side_effect=rows))
        monkeypatch.setattr(phot,'camera_command',Mock(return_value={'photometry':{'requested':{'same':True}}}))
        recheck=Mock(side_effect=ValueError('ROI telefonu różni się od zatwierdzonego profilu') if outcome=='roi_failure' else None,
            return_value={'status':'PASS_SPATIAL_REVALIDATION'})
        monkeypatch.setattr(phot,'revalidate_geometry',recheck)
        if outcome=='archive_changed':
            changed=deepcopy(capture);changed['archive_sha256']='0'*64
            monkeypatch.setattr(g,'read_android_capture',Mock(return_value=changed))
        save=Mock(side_effect=lambda path,doc:results.append(doc) or doc);monkeypatch.setattr(ui,'save_context',save)
        s.confirm();s.confirm();assert len(jobs)==1
        work,done,fail=jobs.pop()
        try:result=work()
        except Exception as exc:fail(exc)
        else:done(result)
        if outcome in ('ok','newer_recording'):
            save.assert_called_once();p._measure_three.assert_called_once();recheck.assert_called_once()
            final=results[0];checks=final['operator_checks']
            assert final['recording_readiness']==before['recording_readiness'] if outcome=='newer_recording' else final['recording_readiness']['status']=='NO_GO'
            assert final['actual_measurement']['measured_distance_mm'] is None
            assert checks['source']=='CALIBRATION_ACCEPT_BUTTON' and checks['physical_measurements_performed_by_program'] is False
            assert checks['distance_source']=='NO_NEW_DISTANCE_REPORTED'
            assert checks['basis']['position_unchanged']=='AUTOMATIC_CURRENT_GEOMETRY_REVALIDATION'
            assert len(final['geometry_current_view_verification']['measurements'])==3
            assert checks['operator_acceptance']['displayed_frame']['frame_id']=='SYNTHETIC_LIVE_PREVIEW'
        else:save.assert_not_called();assert s.doc==before
        with patch.object(p,'refresh_preview'),patch.object(p,'_schedule_preview'):
            p.idle()  # production releases controls only after the worker's idle callback
        assert not s.geometry_accepting and not s.board_button.instate(['disabled'])
    finally:p.active=False;p.busy=False
