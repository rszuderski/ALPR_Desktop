"""Five bounded acceptance groups; synthetic fixtures never certify the A12/TV."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib,importlib.util,io,json,os,sys,time,zipfile
import numpy as np
import pytest
from PIL import Image
from auto_annotation_tool.ranking import station_geometry as g,final180_markers as mk,presentation_profile as pp
from auto_annotation_tool.ranking import sorter_bridge,photo_material,photo_reference as photo
from auto_annotation_tool.gui.final_station import save_context

ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT.parent/'menadzer_obrazow'


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    from auto_annotation_tool import config
    from auto_annotation_tool.session import SessionManager
    monkeypatch.setattr(config,'SESSION',SessionManager(tmp_path/'desktop_preferences.json'))
    monkeypatch.setenv('ALPR_MATERIALS_DIR',str(tmp_path/'materials'))
    monkeypatch.setenv('ALPR_STATIONS_DIR',str(tmp_path/'stations'))
    monkeypatch.setenv('ALPR_SORTER_PROJECT_HOME',str(tmp_path/'sorter_home'))
    monkeypatch.syspath_prepend(str(STAGE))
    return tmp_path


def camera(width=1280,height=720,rotation=0):
    return dict(camera_id='SYNTHETIC_CAMERA',source_image_width=width,source_image_height=height,
        buffer_width=width,buffer_height=height,crop_rect_px=[0,0,width,height],rotation_degrees=rotation,
        zoom_ratio=1.,display_rotation_degrees=0)


def monitor():
    return dict(name='SYNTHETIC_MONITOR',w=1920,h=1080,signal_size=[1920,1080],verified=True,
        dpi=dict(scale_percent=100),display_path=dict(device_path='SYNTHETIC_MONITOR',rotation=1))


def synthetic_capture(tmp_path,monkeypatch,*,count=3,scene_only=0,session_state=None):
    from auto_annotation_tool.gui.final180_tv import calibration_frame
    from auto_annotation_tool.ranking import mobile_package_experiments as importer
    import cv2
    manifest=dict(layout=mk.layout_f3(1920,1080),exposures=[])
    image,identity=calibration_frame(manifest,g.fingerprint(manifest),'f'*32)
    ticket=g.technical_record(manifest,identity,monitor(),dict(domain='PHYSICAL_PIXELS',canvas_verified=True))
    pixels=cv2.warpPerspective(np.asarray(image),np.array([[.5,0,160],[0,.5,90],[0,0,1.]]),(1280,720))
    stream=io.BytesIO();Image.fromarray(pixels).save(stream,format='JPEG',quality=96);raw=stream.getvalue()
    path=tmp_path/'SYNTHETIC-calibration.alprsession';rows=[]
    with zipfile.ZipFile(path,'w') as z:
        for i in range(count):
            entry=f'frames/{i}.jpg';z.writestr(entry,raw)
            rows.append(dict(frame_key=str(i),source_stamp=dict(session_id='SYNTHETIC',source_timestamp_nanos=i+1),
                source_image=dict(status='WRITTEN',entry=entry,sha256=hashlib.sha256(raw).hexdigest())))
    for i in range(scene_only):
        extra=deepcopy(rows[0]);extra['frame_key']='scene-only-'+str(i)
        extra['source_stamp']['source_timestamp_nanos']=count+i+1
        rows.insert(0,extra)
    bundle=NS(validation=NS(ok=True),tv_bbox_evidence=dict(available=True,descriptor=dict(source_geometry=camera()),rows=rows),
        f6_evidence=dict(photo_roi=dict(photo_roi_camera_xy=dict(left=309,top=139,right=971,bottom=581)),
            frames={str(i):dict(mt_invocation_ids=[str(i)]) for i in range(count)},
            mt_invocations={str(i):dict(inputs=[dict(status='WRITTEN',roi_camera_xy=[309,139,971,581])]) for i in range(count)}),
        source_archive_sha256=photo.digest(path),collection_session=dict(session_id='SYNTHETIC_HOST_TEST',state=session_state,
            dropped_sample_count=2 if session_state=='PARTIAL' else None,dropped_telemetry_count=0 if session_state=='PARTIAL' else None),
        report_payload=dict(device=dict(model='SYNTHETIC_HOST_TEST')))
    monkeypatch.setattr(importer,'read_mobile_report_bundle',lambda _:bundle)
    return g.read_android_capture(path,ticket),ticket


def synthetic_project(tmp_path):
    pytest.importorskip('alpr_eval_sorter.session', reason='Sibling Sortownia sources required for integration fixture')
    if not (STAGE/'tests/conftest.py').is_file():pytest.skip('Sibling Sortownia test fixtures required')
    from alpr_eval_sorter.session import SortingSession
    from alpr_eval_sorter.project import Project,session_metadata
    spec=importlib.util.spec_from_file_location('station_sorter_fixtures',STAGE/'tests/conftest.py')
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    source=tmp_path/'photos';fixture.image(source/'one.png','red');fixture.image(source/'two.png','blue')
    package=fixture.read_package(fixture.model_package(tmp_path/'model.alprmodel',{'a'*64:['train']}))
    s=SortingSession.scan(source,tmp_path/'selection',[package],experiment_contract=fixture.experiment_contract(package),selection_mode='multilabel',selection_target=2)
    s.toggle_selection();s.toggle_tag(s.classification_names[0]);s.toggle_tag(s.classification_names[1]);s.navigate(1);s.toggle_selection();s.flush();s.close()
    setup,binding=session_metadata(tmp_path/'selection');path=tmp_path/'project.sortownia.json'
    p=Project.create(path,lambda *_:None,setup=setup,binding=binding);identity=p.data['project_id'];p.close()
    profile=save_context(tmp_path/'station/station_geometry.json',g.new_profile(path,identity))
    return path,tmp_path/'station/station_geometry.json'


def test_G1_geometry_distance_principal_point_focus_and_missing_metric():
    K=[[1500,0,540],[0,1500,720],[0,0,1]];tv=[708.4,398.5];size=[1080,1440]
    result=g.from_intrinsics(K,size,tv)
    assert result['distance_mm']==pytest.approx(1500*tv[0]/972)
    assert result['limiting_constraint']=='szerokość' and result['physical_status']=='NOT_VERIFIED'
    shifted=deepcopy(K);shifted[0][2]=400
    assert g.from_intrinsics(shifted,size,tv)['distance_mm']==pytest.approx(1500*tv[0]/692)
    focus=g.from_intrinsics(K,size,tv,focus_mm=2000);assert focus['distance_mm']==2000 and focus['limiting_constraint']=='ostrość'
    reference_H=np.asarray(K)@np.diag([1/1400,1/1400,1])@g.metric_tv_matrix(tv)
    measured=g.from_reference(reference_H,size,distance_mm=1400)
    assert measured['distance_mm']==pytest.approx(result['distance_mm'])
    relative=g.from_reference(reference_H,size);assert relative['distance_cm'] is None and relative['distance_ratio']==pytest.approx(result['distance_mm']/1400)
    for bad in ([0,1440],[-5,1440],[float('nan'),1440]):
        with pytest.raises(ValueError):g.from_intrinsics(K,bad,tv)
    with pytest.raises(ValueError):g.from_intrinsics(K,size,tv,margins=(.5,.05))
    with pytest.raises(ValueError,match='Dystorsja'):g.from_intrinsics(K,size,tv,distortion=[.1,0,0,0])
    tilted=reference_H.copy();tilted[2,0]=.001
    with pytest.raises(ValueError,match='perspektywa'):g.from_reference(tilted,size,distance_mm=1400)
    portrait=dict(camera=g.camera_identity(camera(1080,1440)),recommendation=result)
    landscape=dict(camera=g.camera_identity(camera(1440,1080)),recommendation=g.from_intrinsics([[1500,0,720],[0,1500,540],[0,0,1]],[1440,1080],tv))
    assert g.choose_configuration([portrait,landscape]) is landscape


def test_G2_contract_native_pixels_redundancy_and_staleness(isolated,monkeypatch):
    capture,ticket=synthetic_capture(isolated,monkeypatch)
    assert capture['status']=='PASS' and capture['qualified_frames']==3 and capture['physical_status']=='NOT_VERIFIED'
    assert all(r['geometry']['leave_one_marker_out_max_px']<=mk.GEOMETRY_POLICY['max_leave_one_marker_out_px'] for r in capture['frames'])
    profile=g.new_profile(isolated/'p.sortownia.json','a'*32);profile['technical_display_sha256']=ticket['sha256'];profile=g.seal(profile)
    with pytest.raises(ValueError):g.confirm_measurement(profile,capture,monitor(),overscan_checked=False,focus_checked=True,position_unchanged=True)
    confirmed=g.confirm_measurement(profile,capture,monitor(),overscan_checked=True,focus_checked=True,position_unchanged=True)
    assert confirmed['actual_measurement']['measured_distance_mm'] is None
    assert g.current_status(confirmed,monitor=monitor(),camera=camera())['ok']
    changed=monitor();changed['dpi']['scale_percent']=125
    assert g.current_status(confirmed,monitor=changed)['status']=='STALE'
    changed_camera=camera();changed_camera['zoom_ratio']=1.2
    assert g.current_status(confirmed,camera=changed_camera)['status']=='STALE'
    wrong=camera();wrong['source_image_width']=640
    with pytest.raises(ValueError):g.camera_identity(wrong)
    single,_=synthetic_capture(isolated,monkeypatch,count=1);assert single['status']=='NOT_VERIFIED'
    with pytest.raises(ValueError):g.confirm_measurement(profile,single,monitor(),overscan_checked=True,focus_checked=True,position_unchanged=True)
    sparse,_=synthetic_capture(isolated,monkeypatch,scene_only=45)
    assert sparse['status']=='PASS' and sparse['qualified_frames']==3
    assert sparse['examined_frames']==3 and sparse['source_frames_written']==48
    assert sparse['scene_only_frames_not_sampled']==45
    partial,_=synthetic_capture(isolated,monkeypatch,session_state='PARTIAL')
    assert partial['status']=='PASS' and partial['recording_readiness']['status']=='NO_GO'
    profile['technical_display_sha256']=partial['ticket_sha256'];profile=g.seal(profile)
    checked=g.confirm_measurement(profile,partial,monitor(),overscan_checked=True,focus_checked=True,position_unchanged=True)
    assert checked['status']=='VERIFIED' and checked['recording_readiness']['status']=='NO_GO'
    path=isolated/'partial_station.json';g.save(path,checked)
    from auto_annotation_tool.gui.final_station import StationActions
    with pytest.raises(ValueError,match='Nie można rozpocząć eksperymentu'):
        StationActions().station_start_gate(dict(configuration=dict(station_geometry=g.binding(path))),monitor())


@pytest.mark.skipif(not (STAGE/'tests/conftest.py').is_file(), reason='Sibling Sortownia sources required for integration test')
def test_G3_project_resume_return_material_and_no_navigation_IO(isolated,monkeypatch):
    from alpr_eval_sorter import desktop_bridge,project as p,exclusions
    from alpr_eval_sorter.session import SortingSession
    project_path,station_path=synthetic_project(isolated)
    meta=sorter_bridge.inspect_project(project_path);before=deepcopy(meta['draft']);scan_sha=photo.digest(Path(meta['output'])/'sorting_session.json')
    monkeypatch.setattr(SortingSession,'scan',lambda *_a,**_k:pytest.fail('No candidate rescan is allowed'))
    desktop_bridge.configure_launch(project_path,station_path)
    current=p.ProjectStore().restore(lambda *_:None)
    setup,error=current.configuration();assert not error and setup['station_geometry']==g.binding(station_path);current.close()
    s=SortingSession.resume(meta['output'])
    try:
        s.set_station(setup['station_geometry']);assert s.draft['labels']==before['labels'] and s.draft['tags']==before['tags'] and s.draft['history']==before['history']
        render=desktop_bridge.renderer(setup['station_geometry']);image=Image.new('RGB',(301,199),'white');composed=render(image)
        assert composed.size==(1920,1080) and composed.info['alpr_presentation']['presentation_profile']==pp.descriptor()
        with monkeypatch.context() as m:
            m.setattr(exclusions,'stamp',lambda *_:pytest.fail('Folder I/O during selection'))
            m.setattr(desktop_bridge,'verify_binding',lambda *_a,**_k:pytest.fail('Station I/O during selection'))
            s.toggle_tag(s.classification_names[0]);s.undo();s.navigate(-1);s.counts();s.flush()
        s.copy_labeled();assert len(s.draft['exports'])==2
        assert all((s.output/v['relative']).stat().st_nlink==1 for v in s.draft['exports'].values())
    finally:s.close()
    material=sorter_bridge.approved_material(project_path,station_path)
    assert len(material.order)==2 and material.data['presentation']['station_geometry']==g.binding(station_path)
    assert photo.digest(Path(meta['output'])/'sorting_session.json')==scan_sha
    reference=material.reference(create=True);key=material.order[0]
    oid=reference.add(key,[[10,10],[100,10],[100,50],[10,50]]);reference.edit(key,oid,text='TEST123')
    before_gt=photo.digest(material.default_output)
    assert sorter_bridge.write_gt_preview(material,station_path)
    sizes=desktop_bridge.gt_sizes(g.binding(station_path))
    described=sizes[material.images[key]['source_file_sha256']][0]
    assert described['original']['width_px']==pytest.approx(90) and described['camera_forecast']['status']=='N/A'
    assert photo.digest(material.default_output)==before_gt
    stale=g.load(station_path);stale['status']='STALE';g.save(station_path,g.seal(stale),expected_sha=g.load(station_path)['sha256'])
    s=SortingSession.resume(meta['output'])
    try:
        with pytest.raises(ValueError,match='Stanowisko'):s.copy_labeled()
        assert s.draft['labels']==before['labels']
    finally:s.close()


def test_G4_exact_EXIF_projection_ROI_MT_and_NA():
    board=mk.layout_f3(1920,1080)
    for orientation in range(1,9):
        raw=[800,400];transform=pp.transformation(raw,orientation);size=transform['source_size']
        quad=[[100,100],[300,100],[300,150],[100,150]]
        metadata=dict(width=size[0],height=size[1],raw_size=raw,exif_orientation=orientation,coordinate_space='raw_file_pixels')
        state=dict(objects=[dict(object_id='p',quad=quad)])
        row=mk.plate_pixel_sizes(state,metadata,board)[0]
        assert row['original']['width_px']==pytest.approx(200) and row['original']['height_px']==pytest.approx(50)
        assert np.allclose(row['tv']['quad'],mk.project(quad,transform['original_photo_to_tv']))
        assert row['camera']['status']=='N/A' and row['mt_tensor']['status']=='N/A'
        oriented=dict(metadata,coordinate_space='exif_transposed_source_pixels')
        state2=dict(objects=[dict(object_id='p',quad=mk.project(quad,transform['original_photo_to_oriented']).tolist())])
        assert np.allclose(mk.plate_pixel_sizes(state2,oriented,board)[0]['tv']['quad'],row['tv']['quad'])
    frame=dict(frame_key='synthetic',exposure_id='e',identity_status='PASS',geometry_status='PASS',image_size=[1920,1080],input_region=[500,0,1500,1000],
        marker_decoding=dict(status='PASS',exposure_id='e',source_image_size=[1920,1080],matrix_tv_to_camera=np.eye(3).tolist()))
    metadata=dict(width=800,height=400,raw_size=[800,400],exif_orientation=1)
    state=dict(objects=[dict(object_id='p',quad=[[100,100],[300,100],[300,150],[100,150]])])
    record=dict(status='WRITTEN',roi_camera_xy=frame['input_region'],input_width=500,input_height=500,input_scale=.5,input_pad_x=0.,input_pad_y=0.,
        input_geometry=dict(schema='alpr.mt_preprocess_geometry.v1',method='ANDROID_CANVAS_RECTF_LETTERBOX',arithmetic='JAVA_FLOAT32',padding_rgb=114,
            source_width=1000,source_height=1000,source_rect_px=[0,0,1000,1000],tensor_width=500,tensor_height=500,destination_rect_px=[0,0,500,500]))
    frame['actual_mt_inputs']=[record]
    row=mk.plate_pixel_sizes(state,metadata,board,frame=frame,exposure_id='e')[0]
    assert row['mt_tensor']['width_px']==pytest.approx(row['camera']['width_px']*.5)
    assert row['roi_visibility']['clipped'] and 0<row['roi_visibility']['visible_fraction']<1
    old=deepcopy(frame);old['actual_mt_inputs'][0].pop('input_geometry')
    assert mk.plate_pixel_sizes(state,metadata,board,frame=old,exposure_id='e')[0]['mt_tensor']['status']=='N/A'
    corrupt=deepcopy(record);corrupt['input_geometry']['destination_rect_px'][2]=499
    with pytest.raises(ValueError):g.validate_mt_preprocessing(corrupt)
    state['objects'][0]['quad']=None
    assert all(mk.plate_pixel_sizes(state,metadata,board)[0][k]['status']=='N/A' for k in ('original','tv','camera','mt_tensor'))


@pytest.mark.skipif(not (STAGE/'tests/conftest.py').is_file(), reason='Sibling Sortownia sources required for integration test')
def test_G5_native_Tk_station_entry_and_missing_device_not_accepted(isolated,monkeypatch):
    from test_final180_final_blockers import app_fixture,close_app
    from auto_annotation_tool.gui.final_station import StationWindow,read_context
    project_path,station_path=synthetic_project(isolated)
    root,app,errors=app_fixture(isolated,monkeypatch)
    try:
        panel=StationWindow(app,*read_context(project_path));app.station_window=panel;root.update()
        assert app.station_btn.cget('text')=='Ustaw stanowisko…' and 'Sortownia' in app.sorter_btn.cget('text')
        assert 'N/A' in panel.details.get('1.0','end') and panel.doc['status']=='NOT_VERIFIED'
        panel.distance.set('100');panel.autosave();assert g.load(panel.path)['reference_distance']['value_mm']==1000
        panel.confirm();assert panel.doc['status']!='VERIFIED'
        final_capture,_=synthetic_capture(isolated,monkeypatch,session_state='PARTIAL')
        final_capture['measured_distance_mm']=800
        panel.doc['captures']=[final_capture];panel.doc['selected_capture']=final_capture['capture_id']
        panel.doc=g.seal(panel.doc);panel.refresh_captures();panel.select_capture()
        assert panel.distance.get()=='100'  # final measurement must not erase d0
        assert '80.0 cm' in panel.details.get('1.0','end') and 'Nie można rozpocząć eksperymentu' in panel.details.get('1.0','end')
        panel.autosave()
        before=g.load(panel.path)['sha256'];panel.close();assert g.load(panel.path)['sha256']==before
        assert not errors
    finally:close_app(root,app)
