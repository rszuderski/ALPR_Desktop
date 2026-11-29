"""Targeted software geometry checks; never a physical FINAL500/A12 experiment."""
from copy import deepcopy
from pathlib import Path
import json
import os
import time
import numpy as np
from PIL import Image, ImageOps
import pytest
from auto_annotation_tool.ranking import presentation_profile as profile
from auto_annotation_tool.ranking import final180_markers as markers
from auto_annotation_tool.ranking import final180_reference as ref, final180_timeline as timeline
from auto_annotation_tool.ranking import final180_mobile as mobile, photo_reference as photo
from auto_annotation_tool.gui import final180_tv as tv


def test_shared_file_fixed_F3_fit_EXIF_and_pixels():
    mirror=Path(os.environ.get('SORTOWNIA_PROFILE_UNDER_TEST',str(Path(__file__).resolve().parents[2]/'menadzer_obrazow/alpr_eval_sorter/presentation_profile.py')))
    assert mirror.read_bytes()==Path(profile.__file__).read_bytes()
    board=markers.layout_f3(1920,1080)
    assert board['photo_rect']==[300,100,1620,980] and board['image_inset_px']==16
    assert profile.descriptor(board)==profile.descriptor()
    expected={(1920,1080):[316,178,1604,902],(1080,1920):[721,116,1198,964],(800,400):[316,218,1604,862]}
    for size,rect in expected.items():assert profile.photo_placement(size)['rect']==rect
    im=Image.new('RGB',(103,67),'white')
    for y in range(im.height):
        for x in range(im.width):im.putpixel((x,y),(x*2,y*3,(x+y)%256))
    for orientation in range(1,9):
        original=im.copy();original.getexif()[274]=orientation
        oriented=ImageOps.exif_transpose(original).convert('RGB')
        preview=profile.preview(original);fit=preview.info['alpr_presentation']
        actual,rendered=markers.render(original,board,['LABCD23456','R001P23456'])
        l,t,r,b=fit['rect']
        expected_pixels=oriented.resize((r-l,b-t),Image.Resampling.LANCZOS)
        assert actual.crop((l,t,r,b)).tobytes()==preview.crop((l,t,r,b)).tobytes()==expected_pixels.tobytes()
        assert rendered['original_photo_to_tv']==fit['original_photo_to_tv']
        raw_edges=[[0,0],[103,0],[103,67],[0,67]]
        transformed=markers.project(raw_edges,fit['original_photo_to_tv'])
        assert np.allclose(transformed.min(axis=0),[l,t]) and np.allclose(transformed.max(axis=0),[r,b])
        assert preview.getpixel((l-1,t))==(0,0,0)


def test_numeric_sizes_no_threshold_and_camera_only_with_qualified_frame():
    meta=dict(width=800,height=400,raw_size=[400,800],exif_orientation=6,source_file_sha256='a'*64)
    state=dict(objects=[dict(object_id='p1',quad=[[100,100],[300,100],[300,150],[100,150]],gt_text='')])
    frame=dict(frame_key='synthetic',exposure_id='e1',identity_status='PASS',geometry_status='PASS',image_size=[960,540],
        marker_decoding=dict(status='PASS',exposure_id='e1',source_image_size=[960,540],matrix_tv_to_camera=[[.5,0,0],[0,.5,0],[0,0,1]],policy='SYNTHETIC_TEST_ONLY'))
    measured=markers.plate_pixel_sizes(state,meta,markers.layout_f3(1920,1080),frame=frame,exposure_id='e1')[0]
    for space,size in [('original',(200,50)),('tv',(322,80.5)),('camera',(161,40.25))]:
        assert (measured[space]['width_px'],measured[space]['height_px'])==pytest.approx(size)
        assert measured[space]['area_px2']==pytest.approx(size[0]*size[1])
    for changed in (None,dict(frame,identity_status='N/A'),dict(frame,exposure_id='foreign'),
                    dict(frame,marker_decoding=dict(frame['marker_decoding'],status='N/A',reason='CALIBRATION_FAILED')),
                    dict(frame,marker_decoding=dict(frame['marker_decoding'],source_image_size=[100,100]))):
        value=markers.plate_pixel_sizes(state,meta,markers.layout_f3(1920,1080),frame=changed,exposure_id='e1')[0]
        assert value['camera']['status']=='N/A' and 'width_px' not in value['camera']
        assert value['tv']['status']=='MEASURED' and value['original']['status']=='MEASURED'
    outside_mt=dict(frame,geometry_status='N/A',geometry_reason='PHOTOGRAPH_NOT_FULLY_COVERED_BY_MODEL_INPUT')
    assert markers.plate_pixel_sizes(state,meta,markers.layout_f3(1920,1080),frame=outside_mt,exposure_id='e1')[0]['camera']['status']=='MEASURED'
    state['objects'][0]['quad']=[[100,100],[300,150],[300,100],[100,150]]
    invalid=markers.plate_pixel_sizes(state,meta,markers.layout_f3(1920,1080),frame=frame,exposure_id='e1')[0]
    assert all(invalid[k]['status']=='N/A' for k in ('original','source','tv','camera'))


def test_500_distinct_scenes_5_seconds_software_schedule_only(tmp_path):
    src=tmp_path/'synthetic_photos';src.mkdir()
    for i in range(500):Image.new('RGB',(32,20),(i%256,i//256,120)).save(src/f'{i:04d}.png')
    before={p.name:photo.digest(p) for p in src.iterdir()}
    d=ref.freeze_photographs(src,tmp_path/'plans',technical=True,screen=(1920,1080),layout_version=markers.F3_LAYOUT,dwell_seconds=5)
    m,mat,_=ref.load(d)
    assert len(m['exposures'])==500 and len({e['photo_sha256'] for e in m['exposures']})==500
    assert m['presentation_profile']==profile.descriptor()
    assert m['planned_photo_seconds']==2500 and ref.plan_times(500,5)['planned_total_seconds']==2754.5
    assert all(e['original_photo_to_tv']['presentation_profile']==profile.descriptor() for e in m['exposures'])
    now=[5_000_000_000];run=tv.PresentationRun(d,m,clock=lambda:now[0]);run.plan_origin_ns=0
    for i in range(500):
        run.present(i,{},lambda:None);now[0]+=5_000_000_000;run.end_photo()
        if i==499:run.complete(lambda:None)
        else:run.replace(lambda:None);now[0]+=500_000_000
    rows=timeline.project(m,run.events)
    assert len(rows)==500 and all(r['status']=='COMPLETED' and r['duration_pc_s']==5 for r in rows)
    assert now[0]==2_754_500_000_000
    assert all(photo.digest(src/name)==digest for name,digest in before.items())
    # Legacy manifests lack the new evidence keys; their geometry still loads.
    old=deepcopy(m);old.pop('presentation_profile')
    for e in old['exposures']:e.pop('original_photo_to_tv')
    ref._write_plan(d,old)
    loaded,_,_=ref.load(d);assert loaded==old


def test_sizes_export_and_native_existing_Z4_details(tmp_path):
    from test_final180_reference_aware import scored_report
    import tkinter as tk
    d,report=scored_report(tmp_path/'fixture')
    manifest,mat,reference=ref.load(d);before=deepcopy(report)
    updated=mobile.reference_report(report,report['reference_preflight'],d,material=mat,reference=reference)
    assert updated['summary']==before['summary'] and updated['rows']==before['rows']
    assert len(updated['plate_pixel_sizes'])==2
    assert all(r['camera']['status']=='N/A' for r in updated['plate_pixel_sizes'])
    target=mobile.export_report(updated,tmp_path/'reports')
    assert (target/'plate_pixel_sizes.csv').is_file() and (target/'plate_pixel_sizes.json').is_file()
    root=tk.Tk();root.withdraw()
    try:
        view=tv.FinalResultsWindow(root,target);root.update()
        text=view.details.get('1.0','end')
        assert 'Rozmiar GT w pikselach' in text and 'TV:' in text and 'Kamera: N/A' in text
    finally:root.destroy()


def test_sorter_profile_import_blocks_unapproved_set_and_wrong_screen(tmp_path):
    from auto_annotation_tool.ranking import photo_material
    root=tmp_path/'sorted';images=root/'fotografie';images.mkdir(parents=True)
    Image.new('RGB',(60,100),'blue').save(images/'one.png')
    saved=dict(schema='alpr.eval_sorting_manifest.v2',copy_status='interrupted',
        selected_image_sha256=[photo.digest(images/'one.png')],presentation_profile=profile.descriptor())
    path=root/'sorting_manifest.json';path.write_text(json.dumps(saved),encoding='utf-8')
    with pytest.raises(ValueError,match='zatwierdzony'):
        photo_material.DirectoryMaterial.select(images,store=tmp_path/'materials',remember_recent=False)
    saved['copy_status']='completed';path.write_text(json.dumps(saved),encoding='utf-8')
    material=photo_material.DirectoryMaterial.select(images,store=tmp_path/'materials',remember_recent=False)
    assert material.data['presentation']['profile']==profile.descriptor()
    with pytest.raises(ValueError,match='1920'):
        photo_material.prepare_presentation(material,screen=(1280,720),dwell_seconds=5,root=tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
    prepared,_=photo_material.prepare_presentation(material,screen=(1920,1080),dwell_seconds=5,root=tmp_path/'good')
    manifest,_,_=ref.load(prepared)
    assert manifest['presentation_profile']==saved['presentation_profile']
