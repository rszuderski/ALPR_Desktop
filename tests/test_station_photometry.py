import copy
import hashlib
import io
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import cv2
from PIL import Image
from auto_annotation_tool.ranking import station_photometry as p, final180_markers as m, station_geometry as station

def scene():
    image,raw,chart=p.chart();layout=m.layout_f3(1920,1080);manifest=dict(layout=layout,exposures=[])
    sha=hashlib.sha256(raw).hexdigest();run='a'*32;tokens=m.payload(manifest,sha,run,'TEST_ONLY','T',test_only=True)
    board,_=m.render(None,layout,tokens);board.paste(image,tuple(layout['photo_rect'][:2]))
    h=np.array([[.55,0,90],[0,.55,130],[0,0,1]])
    camera=dict(camera_id='0',physical_camera_id=None,source_image_width=1240,source_image_height=900,
        buffer_width=1240,buffer_height=900,crop_rect_px=[0,0,1240,900],rotation_degrees=0,display_rotation_degrees=0,zoom_ratio=1,mirrored=False)
    value=dict(manifest=manifest,manifest_sha=sha,run_id=run,tokens=tokens,chart=chart,chart_offset=layout['photo_rect'][:2],
        profile=dict(revision=4,sha256='b'*64,actual_measurement=dict(camera=camera,H_TV_to_camera=h.tolist())),
        context=dict(binding=m.f3_binding(manifest,sha,run),technical_tokens=[tokens],observed_tokens=[]))
    metadata=dict(frame_id='test:1',source_timestamp_nanos=123,source_geometry=camera,png_sha256='c'*64,rgb_sha256='d'*64)
    captured=Image.fromarray(cv2.warpPerspective(np.asarray(board),h,(1240,900)))
    return captured,metadata,value

class PhotometryTests(unittest.TestCase):
    def test_chart_neutral_raster_and_fixed_f3(self):
        image,raw,d=p.chart();self.assertEqual(image.size,(1320,880))
        self.assertEqual(hashlib.sha256(raw).hexdigest(),d['source_sha256'])
        self.assertEqual([a['target_size_tv_px'] for a in d['patches'] if a['kind']=='plate'],[[520,112],[260,56],[130,28]])
        for a in d['patches']:
            if a['kind']=='gray':
                x,y,_,_=a['rect'];self.assertEqual(image.getpixel((x+20,y+20)),tuple(a['rgb']))
                self.assertEqual(len(set(a['rgb'])),1)
    def test_actual_pixels_measured_with_separate_candidate_geometry(self):
        image,meta,value=scene();before=copy.deepcopy(value['profile']);result=p.measure(image,meta,value)
        self.assertEqual(result['status'],'MEASURED');self.assertEqual(value['profile'],before)
        gray=next(a for a in result['patches'] if a['name']=='gray_128')
        self.assertTrue(np.allclose(gray['mean_rgb'],[128]*3,atol=1));self.assertAlmostEqual(gray['blue_red_ratio'],1)
        self.assertIsNone(result['timing']['mt_mz_runtime_ms'])
        glyph=result['glyph_contrast']['targets'][0]
        self.assertGreater(glyph['background_luma_code'],glyph['foreground_luma_code'])
        self.assertGreater(glyph['weber_contrast'],0)
        with self.assertRaisesRegex(ValueError,'Zmieniono raster'):
            p.glyph_contrast(image,result,Image.new('RGB',(1320,880)))
    def test_wrong_qr_is_not_accepted(self):
        image,meta,value=scene();value['tokens']=['foreign','pair']
        self.assertEqual(p.measure(image,meta,value)['reason'],'CURRENT_TECHNICAL_CHART_QR_NOT_CONFIRMED')
    def test_missing_markers_produces_na(self):
        image,meta,value=scene();image.paste((100,100,100),(0,0,*image.size))
        r=p.measure(image,meta,value);self.assertEqual(r['status'],'N/A');self.assertNotIn('patches',r)
    def test_color_conversion_detects_rb_swap(self):
        probe=dict(status='SAMPLED_SAME_IMAGE_PROXY',samples=[dict(yuv=[81,90,240],rgb=[254,0,0]),dict(yuv=[41,240,110],rgb=[0,0,255])])
        r=p.yuv_comparison(probe)['hypotheses'];self.assertLess(r['BT601_LIMITED']['mean_absolute_rgb_error'],2)
        self.assertGreater(r['BT601_LIMITED_SWAPPED_RB']['mean_absolute_rgb_error'],100)
    def test_control_pauses_and_always_resumes_without_inventing_ack(self):
        from unittest.mock import Mock
        channel=Mock();channel.request_json.side_effect=ValueError('UNSUPPORTED')
        with self.assertRaises(ValueError):p.camera_command(channel,'apply',settings={'awb_mode':5})
        channel.pause_images.assert_called_once();channel.resume_images.assert_called_once()
        channel.reset_mock();channel.request_json.side_effect=None
        p.camera_command(channel,'status');channel.pause_images.assert_not_called()

    def test_apply_requires_three_real_matching_observations(self):
        from unittest.mock import Mock
        channel=Mock()
        def state(n,match):return dict(camera_ready=True,photometry=dict(status='OBSERVED_MATCH' if match else 'REQUEST_PENDING',
            request_pending=not match,observed=dict(sensor_timestamp_ns=n)))
        channel.request_json.side_effect=[state(1,False),state(2,True),state(3,True),state(4,True)]
        with patch.object(p.time,'sleep'):
            r=p.camera_command(channel,'apply',settings={'ae_compensation':-1})
        self.assertEqual(r['photometry']['observed']['sensor_timestamp_ns'],4)
        self.assertEqual(channel.request_json.call_count,4)

    def test_frozen_locks_are_not_falsely_restored_after_restart(self):
        from unittest.mock import Mock
        channel=Mock();profile=dict(photometry=dict(camera_settings=dict(ae_lock=True)))
        with self.assertRaisesRegex(ValueError,'blokady'):p.restore_camera(channel,profile)
        channel.pause_images.assert_not_called()

    def test_frame_retry_only_refreshes_native_readiness_never_integrity(self):
        from unittest.mock import Mock
        from auto_annotation_tool.ranking.usb_phone import PhoneError
        channel=Mock();channel.request_json.return_value={'camera_ready':True}
        channel.frame.side_effect=[PhoneError('CAMERA_CONFIGURATION_NOT_READY'),({},b'raw','image')]
        value=dict(run_id='test',source_sha256='a'*64,profile=dict(station_id='station',sha256='b'*64))
        metadata,png,image=p.request_frame(channel,value)
        self.assertEqual(png,b'raw');self.assertEqual(len(metadata['preparation_request_failures']),1)
        self.assertNotEqual(channel.frame.call_args_list[0].args[0]['request_id'],channel.frame.call_args_list[1].args[0]['request_id'])
        channel.frame.reset_mock();channel.frame.side_effect=PhoneError('Niezgodny SHA')
        with self.assertRaisesRegex(PhoneError,'SHA'):p.request_frame(channel,value)
        self.assertEqual(channel.frame.call_count,1)

    def test_missing_ack_is_station_na_with_observed_reason(self):
        from unittest.mock import Mock
        channel=Mock();channel.request_json.return_value=dict(camera_ready=False,camera_reason='NO_FRESH_CAMERA_FRAME',
            photometry=dict(status='NOT_VERIFIED',request_pending=False,observed={'sensor_timestamp_ns':10}))
        with patch.object(p.time,'monotonic',side_effect=[0,0,13]),patch.object(p.time,'sleep'):
            with self.assertRaises(p.CameraCommandError) as found:p.camera_command(channel,'apply',settings={'ae_compensation':-7})
        self.assertIsInstance(found.exception,station.StationNotReady)
        self.assertEqual(found.exception.action,'apply')
        self.assertEqual(found.exception.observations[0]['camera_reason'],'NO_FRESH_CAMERA_FRAME')

    def test_retry_rechecks_camera_before_releasing_preview(self):
        from unittest.mock import Mock
        from types import SimpleNamespace as NS
        from auto_annotation_tool.gui.phone_connection import PhoneConnection
        order=[];controller=NS(snapshot=lambda:{'controlled':False},photometry_verified=False,retry=lambda:order.append('preview'))
        owner=NS(controller=controller,_background=lambda work:work(),restore_station_camera=lambda:order.append('camera'))
        PhoneConnection.action(owner,'retry');self.assertEqual(order,['camera','preview'])
        order.clear();owner.restore_station_camera=Mock(side_effect=station.StationNotReady('N/A'))
        with self.assertRaises(station.StationNotReady):PhoneConnection.action(owner,'retry')
        self.assertEqual(order,[])

    def test_station_measurement_reserves_shared_channel_and_releases(self):
        from unittest.mock import Mock
        from auto_annotation_tool.ranking.usb_preview import PreviewController
        c=PreviewController(lambda *_:None,lambda:None);channel=Mock()
        channel.pause_images.return_value=dict(active=True,drained=True,preview_enabled=False)
        c.channel=channel;c.state['connected']=True
        try:
            c.pause_for_station_measurement();self.assertTrue(c.blocked);self.assertTrue(c.state['controlled'])
            self.assertIs(c.channel,channel);channel.disconnect.assert_not_called()
            with self.assertRaises(ValueError):c.pause_for_station_measurement()
            c.finish_station_measurement();self.assertFalse(c.blocked);self.assertFalse(c.state['controlled'])
        finally:
            channel.disconnect.return_value=dict(drained=True);c.close()

    def test_acceptance_revalidates_roi_preserves_h_and_no_go_versions_history(self):
        image,meta,value=scene();r=p.measure(image,meta,value)
        doc=station.new_profile('HOST_ONLY','host')
        doc.update(status='VERIFIED',revision=4,technical_display_sha256='e'*64,
            verification_scope='HOST_TEST',operator_checks=dict(overscan_absent=True,technical_target_sharp=True,position_unchanged=True),
            recording_readiness=dict(status='NO_GO',dropped_samples=9),
            actual_measurement=dict(value['profile']['actual_measurement'],direction='TV_BOARD_PIXELS_TO_ACTUAL_CAMERA_BITMAP',
                frame_size=[1240,900],ticket_sha256='e'*64,source_stamp={'host':True},archive_sha256='a'*64,
                source_image={'sha256':'b'*64},native_roi_sha256='f'*64))
        doc=station.seal(doc);r['station_sha256']=doc['sha256'];r['tv_operator_note']='HOST TEST'
        request=dict(ae_compensation=-7,awb_mode=5,ae_lock=False,awb_lock=False)
        roi=dict(schema='alpr.f6_photo_roi.v1',digest_sha256='f'*64,source_width_px=1240,source_height_px=900,
            photo_roi_camera_xy=dict(left=250,top=180,right=990,bottom=675))
        meter=dict(x=600,y=450,flags=7,size=.3)
        state=dict(camera_ready=True,photo_roi_enabled=True,photo_roi_record=json.dumps(roi),photometry={'requested':request,'status':'OBSERVED_MATCH'},
            camera_observation=dict(focus={'status':'HELD','point_source_xy':[600,450]},analysis={'buffer_width_px':1240,'buffer_height_px':900}))
        with tempfile.TemporaryDirectory() as temp:
            paths=[];buffer=io.BytesIO();image.save(buffer,format='PNG');raw=buffer.getvalue();sha=hashlib.sha256(raw).hexdigest()
            for n in range(3):
                folder=Path(temp)/str(n);folder.mkdir();row=copy.deepcopy(r)
                row.update(source_frame_id=f'host:{n}',source_timestamp_nanos=100+n,png_sha256=sha,
                    photometry=dict(status='MATCHED_SENSOR_TIMESTAMP',requested=request,comparison={'matches':True},
                        observed=dict(sensor_timestamp_ns=100+n,af_mode=1,af_state=4,ae_state=2,awb_mode=5,awb_state=0)))
                row['rgb_sha256']=hashlib.sha256(image.tobytes()).hexdigest()
                p.qualify_final_frame(row,menu_open=False)
                (folder/'camera.png').write_bytes(raw);(folder/'frame.json').write_text(json.dumps({'png_sha256':sha}))
                path=folder/'measurement.json';path.write_text(json.dumps(row));paths.append(path)
            accepted=p.accepted_revision(doc,paths,state,tv_note='HOST TEST',meter_request=meter,operator_source='OPERATOR_GUI_ACCEPT')
            self.assertEqual(accepted['actual_measurement'],doc['actual_measurement'])
            self.assertEqual(accepted['recording_readiness'],doc['recording_readiness'])
            target=Path(temp)/'station_geometry.json';target.write_text(json.dumps(doc))
            saved=station.save(target,accepted,expected_sha=doc['sha256']);self.assertEqual(saved['revision'],5)
            self.assertTrue((target.parent/'history'/f"{doc['sha256']}.json").exists())
            changed=copy.deepcopy(state);roi['digest_sha256']='0'*64;changed['photo_roi_record']=json.dumps(roi)
            with self.assertRaisesRegex(ValueError,'ROI telefonu różni'):
                p.accepted_revision(doc,paths,changed,tv_note='HOST TEST',meter_request=meter,operator_source='OPERATOR_GUI_ACCEPT')
            with self.assertRaisesRegex(ValueError,'Powtórzona klatka'):
                p.accepted_revision(doc,[paths[0]]*3,state,tv_note='HOST TEST',meter_request=meter,operator_source='OPERATOR_GUI_ACCEPT')
            # Button acceptance records what was on screen, without inventing
            # a new distance, sharpness observation or manual menu declaration.
            action=dict(action='ACCEPT_DISPLAYED_IMAGE',source='CALIBRATION_ACCEPT_BUTTON',action_id='host-click',
                clicked_at=station.utc(),station_sha256=doc['sha256'],
                displayed_frame=dict(frame_id='host:preview',source_timestamp_nanos=90,png_sha256=sha,rgb_sha256=row['rgb_sha256']),
                scope='VISUAL_ACCEPTANCE_ONLY_NO_NEW_PHYSICAL_MEASUREMENTS')
            for path in paths:
                row=json.loads(path.read_bytes());p.qualify_final_frame(row,operator_acceptance=action);path.write_text(json.dumps(row))
            def accept_button(camera=state):return p.accepted_revision(doc,paths,camera,tv_note='HOST TEST',meter_request=meter,
                operator_source='OPERATOR_GUI_ACCEPT',operator_acceptance=action)
            clicked=accept_button()
            self.assertEqual(clicked['photometry']['operator_acceptance'],action)
            self.assertNotIn('declaration',clicked['photometry']['tv_menu_exclusion'])
            for key in ('actual_measurement','operator_checks','reference_distance','recording_readiness'):
                self.assertEqual(clicked[key],doc[key])
            with self.assertRaisesRegex(ValueError,'ROI telefonu różni'):accept_button(changed)
            original=paths[0].read_bytes();bad=json.loads(original);bad['operator_acceptance']['action_id']='another-click'
            paths[0].write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'innego zatwierdzenia'):accept_button()
            bad=json.loads(original);bad['qr']['pair_verified']=False;paths[0].write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'Brak zgodnych dowodów F3'):accept_button()
            bad=json.loads(original);bad['chart_content']['status']='N/A';paths[0].write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError,'odsłoniętej planszy'):accept_button()
            paths[0].write_bytes(original);(paths[0].parent/'camera.png').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'integralność'):accept_button()

if __name__=='__main__':unittest.main()
