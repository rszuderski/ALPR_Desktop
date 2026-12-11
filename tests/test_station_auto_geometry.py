"""Metric geometry uses known independent intrinsics, never the reference distance."""
from copy import deepcopy
import cv2
import numpy as np
import pytest
from auto_annotation_tool.ranking import station_geometry as station,final180_markers as markers
from test_station_window_ux import window,isolated


def pose_fixture(rotation=90,crop=(0,0,4000,3000)):
    layout=markers.layout_f3(1920,1080)
    board=np.vstack([markers.rect_points(a['rect'],pixel_corners=True) for a in sorted(layout['aruco'],key=lambda a:a['id'])])
    obj=np.c_[(board+.5)*[695/1920,390/1080]-[695/2,390/2],np.zeros(16)]
    K=np.array([[2875,0,2000],[0,2875,1500],[0,0,1.]],float)
    l,t,r,b=crop;affine=np.array([[1440/(r-l),0,-l*1440/(r-l)],[0,1080/(b-t),-t*1080/(b-t)],[0,0,1.]])
    rotations={0:np.eye(3),90:np.array([[0,-1,1080],[1,0,0],[0,0,1.]]),180:np.array([[-1,0,1440],[0,-1,1080],[0,0,1.]]),270:np.array([[0,1,0],[-1,0,1440],[0,0,1.]])}
    transform=rotations[rotation]@affine
    rv=np.array([.08,-.13,.03]);translation=np.array([25.,10.,840.])
    sensor=cv2.projectPoints(obj,rv,translation,K,np.zeros(5))[0].reshape(-1,2)
    points=station.project(sensor,transform)-.5
    size=[1080,1440] if rotation in (90,270) else [1440,1080]
    meta=dict(source_timestamp_nanos=123,width=size[0],height=size[1],source_geometry=dict(camera_id='0'),
        camera_metrology=dict(status='MAPPED',source_timestamp_nanos=123,camera_id='0',source_size_px=size,mirrored=False,sensor_to_bitmap_matrix=transform.ravel().tolist()),
        photometry=dict(status='MATCHED_SENSOR_TIMESTAMP',observed=dict(sensor_timestamp_ns=123,video_stabilization_mode=0,optical_stabilization_mode=0,focus_distance_diopters=9.9),
            camera_calibration=dict(intrinsic_calibration=[2875,2875,2000,1500,0],lens_distortion=[0]*5,active_array_rect_px=[0,0,4000,3000],pre_correction_active_array_rect_px=[0,0,4000,3000])))
    tv=dict(active_size_mm=[695,390],dimensions_source='OPERATOR_MEASURED_ACTIVE_AREA_MM')
    return dict(marker_corners_camera=points.tolist()),layout,meta,tv,abs(float((-cv2.Rodrigues(rv)[0].T@translation)[2]))


@pytest.mark.parametrize('rotation',[0,90,180,270])
def test_all_16_points_crop_rotation_and_independent_metric_distance(rotation):
    measured,layout,meta,tv,expected=pose_fixture(rotation,(100,75,3900,2925))
    out=station.camera_pose_from_markers(measured,layout,meta,tv)
    assert out['status']=='ESTIMATED' and out['point_count']==16
    assert out['distance_mm']==pytest.approx(expected,abs=1e-5)
    assert not out['reference_distance_used'] and not out['focus_used_for_distance']
    assert len(out['candidates'])==2 and out['reprojection_max_px']<1e-5


@pytest.mark.parametrize('missing',['intrinsic_calibration','lens_distortion'])
def test_missing_camera_values_are_unavailable_not_zero_or_historical_distance(missing):
    measured,layout,meta,tv,_=pose_fixture();meta['photometry']['camera_calibration'][missing]=None
    out=station.camera_pose_from_markers(measured,layout,meta,tv)
    assert out['status']=='N/A' and out['distance_mm'] is None


def test_wrong_frame_stabilization_and_bad_fit_do_not_grant_metric_result():
    measured,layout,meta,tv,_=pose_fixture()
    for changed in ('timestamp','stabilization','fit'):
        m=deepcopy(meta);g=deepcopy(measured)
        if changed=='timestamp':m['camera_metrology']['source_timestamp_nanos']=124
        if changed=='stabilization':m['photometry']['observed']['video_stabilization_mode']=1
        if changed=='fit':g['marker_corners_camera'][0][0]+=40
        out=station.camera_pose_from_markers(g,layout,m,tv)
        assert out['status']=='N/A' and out['distance_mm'] is None


def test_nominal_tv_is_identified_and_never_uses_focus_distance():
    measured,layout,meta,tv,_=pose_fixture();tv['dimensions_source']='NOMINAL_32_IN'
    first=station.camera_pose_from_markers(measured,layout,meta,tv)
    meta['photometry']['observed']['focus_distance_diopters']=.001
    second=station.camera_pose_from_markers(measured,layout,meta,tv)
    assert first['distance_mm']==second['distance_mm']
    assert second['tv_dimensions_source']=='NOMINAL_32_IN'


def test_automatic_2d_keeps_valid_existing_roi_without_metric_metadata():
    from PIL import Image
    from auto_annotation_tool.ranking import presentation_profile,station_usb
    from test_usb_preview import fixture_profile
    profile=fixture_profile();layout=markers.layout_f3(1920,1080)
    board,_=markers.render(None,layout,markers.payload(dict(layout=layout),'a'*64,'b'*32,'TEST_ONLY','T',test_only=True))
    image=presentation_profile.camera_preview(board,profile['actual_measurement']['H_TV_to_camera'],(1080,1440))
    profile.update(optimization=dict(margin_fraction=[.05,.05]),tv=dict(active_size_mm=[695,390],dimensions_source='OPERATOR_MEASURED_ACTIVE_AREA_MM'))
    frames=[]
    for i in range(3):
        frames.append((dict(connection_id='HOST_ONLY',frame_id=str(i+1),source_sequence=i+1,source_timestamp_nanos=i+1,
            source_geometry=profile['actual_measurement']['camera'],width=1080,height=1440),image))
    existing=[210,498,852,942]
    result=station.automatic_geometry(frames,layout,profile,existing_roi=existing)
    assert result['applied_roi_camera_xy']==existing and result['roi_selection']=='REUSED_EXISTING_VERIFIED_BOUNDS'
    assert result['distance']['status']=='N/A' and result['distance']['distance_mm'] is None
    assert len(result['frames'][0]['geometry']['marker_corners_camera'])==16
    duplicate=[frames[0],frames[0],frames[0]]
    with pytest.raises(station.StationNotReady,match='Powtórzona'):station.automatic_geometry(duplicate,layout,profile)


def intrinsic_views(monkeypatch,*,flat=False):
    from PIL import Image
    from test_usb_preview import fixture_profile
    layout=markers.layout_f3(1920,1080)
    board=np.vstack([markers.rect_points(a['rect'],pixel_corners=True) for a in sorted(layout['aruco'],key=lambda a:a['id'])])
    objects=np.c_[(board+.5)*[695/1920,390/1080]-[695/2,390/2],np.zeros(16)]
    K=np.array([[950.,0,540],[0,955.,720],[0,0,1.]])
    frames=[];geometry={}
    rotations=[[-.3,-.25,0],[.3,-.2,.1],[-.2,.35,-.1],[.3,.3,.2],[-.35,.1,.1],[.15,-.35,-.2],[.2,.2,0],[-.2,-.15,.1]]
    for i,rotation in enumerate(rotations):
        rv=np.array([.1,.1,0] if flat else rotation,dtype=float);t=np.array([i*5.-15,10.,900+i*10.])
        points=cv2.projectPoints(objects,rv,t,K,np.zeros(5))[0].reshape(-1,2)
        image=Image.new('RGB',(1080,1440));h=cv2.findHomography(board,points,0)[0]
        geometry[id(image)]=dict(status='PASS',marker_corners_camera=points.tolist(),matrix_tv_to_camera=h.tolist())
        source=fixture_profile()['actual_measurement']['camera']
        meta=dict(frame_id=str(i+1),source_timestamp_nanos=i+1,width=1080,height=1440,purpose='TECHNICAL_PREVIEW_NOT_RESEARCH',source_geometry=source,
            photometry=dict(status='MATCHED_SENSOR_TIMESTAMP',observed=dict(sensor_timestamp_ns=i+1,focus_distance_diopters=1.4,
                optical_stabilization_mode=0,video_stabilization_mode=0)))
        frames.append((meta,image))
    monkeypatch.setattr(markers,'geometry',lambda image,layout:geometry[id(image)])
    return frames,layout,dict(active_size_mm=[695,390],dimensions_source='OPERATOR_MEASURED_ACTIVE_AREA_MM'),K,geometry


def test_optional_intrinsics_are_fitted_without_distance_and_checked_on_heldout_views(monkeypatch):
    frames,layout,tv,K,measured=intrinsic_views(monkeypatch)
    calibrated=station.calibrate_camera_intrinsics(frames,layout,tv)
    assert calibrated['fit_frames']==6 and calibrated['heldout_frames']==2 and not calibrated['manual_distance_used']
    np.testing.assert_allclose(calibrated['camera_matrix'],K,atol=.02)
    assert max(calibrated['heldout_max_errors_px'])<.01
    metadata,image=frames[-1]
    pose=station.camera_pose_with_profile(measured[id(image)],layout,metadata,tv,calibrated)
    assert pose['status']=='ESTIMATED' and pose['camera_model_domain']=='ACTUAL_CAMERAX_PROCESSED_BITMAP'
    assert 'K_sensor' not in pose and 'K_camerax' in pose
    changed=deepcopy(metadata);changed['photometry']['observed']['focus_distance_diopters']=1.5
    assert station.camera_pose_with_profile(measured[id(image)],layout,changed,tv,calibrated)['status']=='N/A'


def test_same_plane_orientation_does_not_create_false_intrinsic_calibration(monkeypatch):
    frames,layout,tv,_,_=intrinsic_views(monkeypatch,flat=True)
    with pytest.raises(ValueError,match='pochyleń'):station.calibrate_camera_intrinsics(frames,layout,tv)


def test_intrinsic_calibration_rejects_mixed_focus_and_unknown_stabilization(monkeypatch):
    frames,layout,tv,_,_=intrinsic_views(monkeypatch)
    frames[-1][0]['photometry']['observed']['focus_distance_diopters']=2
    with pytest.raises(ValueError,match='ostrość'):station.calibrate_camera_intrinsics(frames,layout,tv)
    frames[-1][0]['photometry']['observed']['focus_distance_diopters']=1.4
    frames[0][0]['photometry']['observed']['video_stabilization_mode']=None
    with pytest.raises(ValueError,match='stabilizacji'):station.calibrate_camera_intrinsics(frames,layout,tv)


def test_existing_station_uses_one_automatic_action_and_keeps_manual_settings(window,monkeypatch):
    from unittest.mock import Mock
    from auto_annotation_tool.gui.phone_connection import owner_for
    root,app,s,errors=window
    owner=owner_for(root);owner.controller.state['connected']=True
    call=Mock();monkeypatch.setattr(s,'calibrate_automatically',call)
    s.update_accept();root.update()
    assert s.accept_button.cget('text')=='Kalibruj automatycznie' and not s.accept_button.instate(['disabled'])
    assert not s.board_button.winfo_ismapped()
    s.accept_button.invoke();call.assert_called_once()
    # Completing calculations changes the same action, without accepting the image.
    approve=Mock();monkeypatch.setattr(s,'approve_current',approve)
    s.auto_geometry_completed=True;monkeypatch.setattr(s,'can_accept_geometry',lambda:True)
    s.update_accept();s.accept_button.invoke();approve.assert_called_once()
    assert not errors
    owner.controller.state['connected']=False


def test_native_automatic_origin_keeps_legacy_crop_and_requires_provenance():
    import json,zipfile
    from test_f5a21_tv_bbox import original
    from auto_annotation_tool.ranking import mobile_tv_bbox_evidence as tv
    with zipfile.ZipFile(original('tv-valid-for-negatives')) as archive:
        legacy=json.loads(archive.read('session.json'))['tv_bbox_crop']
    tv.validate_descriptor(legacy)
    auto=deepcopy(legacy);cal=auto['calibration_snapshot'];cal['calibration_source']='aruco_f3_automatic'
    def reseal():
        cal['digest_sha256']=tv.digest(cal);auto['calibration_digest_sha256']=cal['digest_sha256'];auto['digest_sha256']=tv.digest(auto)
    reseal()
    with pytest.raises(ValueError,match='provenance'):tv.validate_descriptor(auto)
    cal['automatic_geometry']=dict(schema='alpr.native_auto_geometry.v1',point_count=16,measurement_sha256='a'*64,source_frame_id='HOST_ONLY')
    reseal();tv.validate_descriptor(auto)
    for key in ('processing_transform','H_TV','tv_bbox_px','input_width_px','input_height_px'):
        assert auto[key]==legacy[key]


@pytest.mark.parametrize('change',[None,'source','roi'])
def test_reused_mt_requires_identical_verified_native_roi(tmp_path,monkeypatch,change):
    import json,hashlib
    from test_final500_station import synthetic_capture,monitor
    from auto_annotation_tool.ranking.mobile_tv_bbox_evidence import digest
    capture,ticket=synthetic_capture(tmp_path,monkeypatch)
    capture['photo_roi'].update(schema='alpr.f6_photo_roi.v1',coordinate_space='camera_full_bitmap_xy',source_width_px=1280,source_height_px=720,
        corners_norm=[dict(x=x/1280,y=y/720) for x,y in [(309,139),(971,139),(971,581),(309,581)]],tv_bbox_crop_digest_sha256='1'*64)
    capture['photo_roi']['digest_sha256']=digest(capture['photo_roi'])
    before=deepcopy(capture)
    current=deepcopy(capture['photo_roi']);current['tv_bbox_crop_digest_sha256']='2'*64;current['digest_sha256']=digest(current)
    path=tmp_path/'camera_after.json';path.write_text(json.dumps({'photo_roi_record':json.dumps(current)}),encoding='utf-8')
    capture['native_roi_revalidation']=dict(source_path=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if change=='source':path.write_bytes(path.read_bytes()+b' ')
    if change=='roi':capture['photo_roi']['photo_roi_camera_xy']['left']+=1
    profile=station.new_profile(tmp_path/'p.sortownia.json','a'*32);profile['technical_display_sha256']=ticket['sha256'];profile=station.seal(profile)
    def confirm():return station.confirm_measurement(profile,capture,monitor(),overscan_checked=True,focus_checked=True,position_unchanged=True)
    if change:
        with pytest.raises(ValueError,match='ROI'):confirm()
    else:
        result=confirm()['actual_measurement']
        assert result['native_roi_sha256']==current['digest_sha256'] and result['session_roi_sha256']==before['photo_roi']['digest_sha256']
        assert capture['photo_roi']==before['photo_roi']
