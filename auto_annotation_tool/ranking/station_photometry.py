"""Technical F3 chart and measurements of unchanged, full CameraX RGB pixels.

This is part of station setup, not an ALPR scorer. All measurements are display
code values (not luminance/colorimetry). A candidate H never replaces a profile.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import io
import json
import time
import uuid

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import final180_markers as markers, station_geometry as station
from .usb_preview import technical_scene
from .usb_phone import PhoneError

SCHEMA='alpr.station_photometry.v1'
CHART='f3_photometry_optics_v1'
FINAL_FRAME='FINAL_CALIBRATION_NO_TV_MENU'


def chart_content_check(image,measurement):
    """Conservative structure check, not a semantic proof that an OSD is absent.

    QR/ArUco alone can survive a menu covering the centre. Inspect known flat
    fields too; final acceptance additionally requires the declared menu state.
    No correction of source pixels and no change to H/ROI acceptance limits.
    """
    policy=dict(id='technical_chart_unobscured_v1',minimum_gray_span=48,
        gray_order_tolerance=12,core_inset_fraction=.20,
        maximum_core_spread_floor=12,maximum_core_spread_fraction=.12)
    result=dict(status='N/A',policy=policy,scope='STRUCTURE_ONLY; MENU_ABSENCE_ALSO_REQUIRES_OPERATOR_CONFIRMATION')
    if measurement.get('status')!='MEASURED':return dict(result,reason='QR_OR_GEOMETRY_NOT_QUALIFIED')
    rgb=np.asarray(image.convert('RGB'));values={};ranges={}
    for patch in measurement['patches']:
        if patch['kind'] not in ('gray','color'):continue
        quad=np.asarray(patch['polygon_camera_px'],float);center=quad.mean(axis=0)
        core=center+(quad-center)*(1-2*policy['core_inset_fraction'])
        pixels,_=_samples(rgb,core,inset=1)
        if len(pixels)<16:return dict(result,reason='INSUFFICIENT_UNOBSCURED_PATCH_PIXELS')
        values[patch['name']]=float(np.median(_luma(pixels)))
        ranges[patch['name']]=float(np.max(np.percentile(pixels,95,axis=0)-np.percentile(pixels,5,axis=0)))
    names=[f'gray_{n}' for n in (0,16,32,64,96,128,160,192,224,240,255)]
    if any(k not in values for k in names):return dict(result,reason='TECHNICAL_GRAY_FIELDS_MISSING')
    span=values[names[-1]]-values[names[0]]
    threshold=max(policy['maximum_core_spread_floor'],policy['maximum_core_spread_fraction']*span)
    textured=[name for name,value in ranges.items() if value>threshold]
    reversed_fields=[b for a,b in zip(names,names[1:]) if values[b]+policy['gray_order_tolerance']<values[a]]
    result.update(gray_span=span,core_spread_limit=threshold,core_spread_by_patch=ranges,
        suspect_fields=textured,gray_order_conflicts=reversed_fields)
    result.update(status='PASS' if span>=policy['minimum_gray_span'] and not textured and not reversed_fields else 'N/A',
        reason='' if span>=policy['minimum_gray_span'] and not textured and not reversed_fields else 'CHART_OBSCURED_OR_CONTENT_UNPROVEN')
    return result


def frame_age(metadata,received_monotonic_ns,*,now_ns=None):
    """Receipt age and request duration; never substitute these for sensor time.

    CameraX may deliver an exposure already in flight when a request arrived.
    Request duration is therefore not a rigorous sensor-age upper bound.
    """
    elapsed=max(0,((time.monotonic_ns() if now_ns is None else now_ns)-received_monotonic_ns)/1e9)
    trip=metadata.get('host_roundtrip_ms')
    return dict(since_received_seconds=elapsed,request_duration_seconds=trip/1000 if isinstance(trip,(int,float)) and trip>=0 else None,
        sensor_age_seconds=None,basis='AGE_SINCE_HOST_RECEIPT; SENSOR_CLOCK_MAPPING_NOT_PROVEN')


def qualify_final_frame(measurement,*,menu_open=None,operator_acceptance=None):
    if operator_acceptance is not None and menu_open is not True:
        measurement['operator_acceptance']=deepcopy(operator_acceptance)
        measurement['tv_menu_state']='IMAGE_ACCEPTED_PENDING_CONTENT_CHECK'
        measurement['capture_purpose']=FINAL_FRAME
    else:
        measurement.pop('operator_acceptance',None)
        # Retain historical explicit declarations; a diagnostic capture no
        # longer pretends the operator reported an open/closed TV menu.
        measurement['tv_menu_state']='NOT_DECLARED' if menu_open is None else 'OPEN' if menu_open else 'DECLARED_CLOSED'
        measurement['capture_purpose']=FINAL_FRAME if menu_open is False else 'DIAGNOSTIC_ONLY'
    return measurement


def baseline_camera_matches(baseline,current):
    """Closing an unchanged preview must not unnecessarily rebind/reset AF."""
    before=baseline.get('photometry') or {};after=current.get('photometry') or {}
    if current.get('camera_ready') is not True or after.get('status')!='OBSERVED_MATCH':return False
    if not before.get('requested') or before['requested']!=after.get('requested'):return False
    if baseline.get('analysis_override')!=current.get('analysis_override'):return False
    old=(baseline.get('camera_observation') or {}).get('focus') or {}
    new=(current.get('camera_observation') or {}).get('focus') or {}
    if old.get('status')=='HELD':
        return new.get('status')=='HELD' and new.get('point_source_xy')==old.get('point_source_xy') and after.get('observed',{}).get('af_state')==4
    return old.get('status')==new.get('status')


class CameraCommandError(station.StationNotReady):
    def __init__(self,action,observations):
        last=observations[-1] if observations else {}
        if last.get('calibration_issues'):
            message=camera_issue_message(last['calibration_issues'][0])
        elif action=='meter':
            message='Aparat nie potwierdził utrzymania ostrości w wymaganym czasie. '+str(last.get('focus_reason') or '')+' Użyj „Ustaw ostrość na planszy” i sprawdź nowy obraz.'
        elif not last.get('camera_ready'):
            message=('Brakuje świeżego potwierdzenia nastaw aparatu. Poczekaj na obraz i ponów ustawienie.'
                if str(last.get('camera_reason','')).startswith('NO_FRESH_CAMERA_FRAME') else
                'Telefon nie potwierdził gotowości kamery po zmianie ustawień. Odśwież obraz i ponów ustawienie.')
        elif last.get('request_pending'):
            message='Aparat nadal stosuje żądane ustawienie. Poczekaj na aktualny obraz i ponów operację.'
        else:message='Aparat nie potwierdził stabilnych, zgodnych nastaw. Sprawdź wartości w sekcji „Aparat” i ponów operację.'
        super().__init__(message)
        self.action=action;self.observations=observations


def sensor_state_issues(actual,requested):
    """The existing final-frame conditions, exposed separately for preparation."""
    issues=[]
    if actual.get('af_mode')!=1:issues.append('FOCUS_NOT_HELD')
    elif actual.get('af_state')!=4:issues.append('FOCUS_NOT_CONFIRMED')
    if actual.get('ae_state') not in ((0,) if requested.get('manual_exposure') else (2,3)):issues.append('EXPOSURE_NOT_STABLE')
    if actual.get('awb_state') not in ((0,2,3) if actual.get('awb_mode')!=1 else (2,3)):issues.append('WHITE_BALANCE_NOT_STABLE')
    return issues


def frame_camera_issues(photometry,source_timestamp):
    actual=photometry.get('observed') or {}
    if photometry.get('status')!='MATCHED_SENSOR_TIMESTAMP':return ['FRAME_CAMERA_SETTINGS_MISSING']
    if actual.get('sensor_timestamp_ns')!=source_timestamp:return ['FRAME_CAMERA_TIMESTAMP_MISMATCH']
    if not photometry.get('comparison',{}).get('matches'):return ['FRAME_CAMERA_SETTINGS_MISMATCH']
    return sensor_state_issues(actual,photometry.get('requested') or {})


def camera_issue_message(reason):
    return {
        'FRAME_CAMERA_SETTINGS_MISSING':'Telefon nie zapisał nastaw aparatu odpowiadających tej klatce. Odśwież obraz i ponów zatwierdzenie.',
        'FRAME_CAMERA_TIMESTAMP_MISMATCH':'Nastawy aparatu dotyczą innej klatki niż odebrany obraz. Nie zatwierdzono kalibracji; odśwież podgląd i ponów pomiar.',
        'FRAME_CAMERA_SETTINGS_MISMATCH':'Nastawy zastosowane przy klatce różnią się od żądanych. Zastosuj ustawienia w sekcji „Aparat” i sprawdź nowy obraz.',
        'FOCUS_NOT_HELD':'Aparat nie utrzymuje ustawionej ostrości. Użyj „Ustaw ostrość na planszy”, sprawdź nowy obraz i ponów zatwierdzenie.',
        'FOCUS_NOT_CONFIRMED':'Aparat nie potwierdził prawidłowej ostrości. Użyj „Ustaw ostrość na planszy” i ponów zatwierdzenie po uzyskaniu wyraźnego obrazu.',
        'EXPOSURE_NOT_STABLE':'Aparat nadal reguluje ekspozycję. Poczekaj na stabilną jasność obrazu i ponów zatwierdzenie.',
        'WHITE_BALANCE_NOT_STABLE':'Aparat nadal reguluje balans bieli. Poczekaj na stabilne barwy i ponów zatwierdzenie.',
    }[reason]


def chart():
    """1320 x 880 raster pasted 1:1 into the established F3 photograph field."""
    image=Image.new('RGB',(1320,880),(96,96,96));draw=ImageDraw.Draw(image)
    font_path=Path('C:/Windows/Fonts/arial.ttf')
    font=ImageFont.truetype(str(font_path),20) if font_path.exists() else ImageFont.load_default()
    patches=[]
    def patch(name,rect,color,kind='color',**extra):
        draw.rectangle((rect[0],rect[1],rect[2]-1,rect[3]-1),fill=color)
        patches.append(dict(name=name,kind=kind,rect=rect,rgb=list(color),**extra))
    draw.text((20,10),'TECHNICAL ONLY | neutral RGB, color, raster detail | NOT FINAL500',font=font,fill='white')
    for i,n in enumerate([0,16,32,64,96,128,160,192,224,240,255]):
        x=20+116*i;patch(f'gray_{n}',[x,50,x+106,160],(n,n,n),'gray')
        draw.text((x,164),str(n),font=font,fill='white')
    for i,(name,rgb) in enumerate([('red',(192,0,0)),('green',(0,192,0)),('blue',(0,0,192)),('cyan',(0,192,192)),('magenta',(192,0,192)),('yellow',(192,192,0)),('neutral',(160,160,160)),('warm',(192,128,96))]):
        x=20+160*i;patch(name,[x,205,x+148,320],rgb)
        draw.text((x,324),name,font=font,fill='white')
    for i,width in enumerate([1,2,3,4,6,8]):
        x=20+i*116;r=[x,380,x+106,495];patch(f'bars_{width}px',r,(224,224,224),'bars',bar_width_tv_px=width)
        for xx in range(x,r[2],2*width):draw.rectangle((xx,r[1],min(xx+width,r[2])-1,r[3]-1),fill=(32,32,32))
        draw.text((x,500),f'{width} px',font=font,fill='white')
    edge=[750,380,970,620];patch('slanted_edge',edge,(224,224,224),'edge')
    # 5 degree slanted, known raster edge; no filtering or sharpening.
    slope=float(np.tan(np.deg2rad(5)));center=860
    poly=[(750,380),(center+slope*(380-500),380),(center+slope*(619-500),619),(750,619)]
    draw.polygon(poly,fill=(32,32,32))
    patches[-1].update(edge_tv_xy=[[center+slope*(380-500),380],[center+slope*(619-500),619]])
    draw.text((750,628),'edge 5 deg',font=font,fill='white')
    for i,(w,h) in enumerate([(520,112),(260,56),(130,28)]):
        x=20;y=560+i*104 if i else 548
        # The two smaller targets do not overlap the first target.
        if i==1:y=690
        if i==2:y=785
        r=[x,y,x+w,y+h];patch(f'plate_{w}x{h}',r,(224,224,224),'plate',target_size_tv_px=[w,h],text='TEST 0123')
        f=ImageFont.truetype(str(font_path),round(h*.70)) if font_path.exists() else font
        draw.text((x+w/2,y+h/2),'TEST 0123',font=f,fill=(32,32,32),anchor='mm')
        draw.text((x+w+15,y+4),f'{w} x {h} TV px',font=font,fill='white')
    draw.text((990,440),'No image correction',font=font,fill='white')
    draw.text((990,475),'No model inference',font=font,fill='white')
    draw.text((750,740),'Measured pixels: full CameraX',font=font,fill='white')
    draw.text((750,775),'TV: keep 1:1 pixel mapping',font=font,fill='white')
    data=io.BytesIO();image.save(data,format='PNG')
    definition=dict(schema=SCHEMA,chart_id=CHART,size=list(image.size),patches=patches,
        font_sha256=hashlib.sha256(font_path.read_bytes()).hexdigest() if font_path.exists() else None,
        source_sha256=hashlib.sha256(data.getvalue()).hexdigest(),rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
        metric_scope='RGB8_CODE_VALUES_NOT_RADIOMETRIC; SELECTED_TECHNICAL_TARGETS_NOT_ALPR_ACCURACY')
    return image,data.getvalue(),definition


def scene(binding,nonce=None,*,profile=None):
    image,raw,definition=chart();value=technical_scene(raw,binding,nonce,calibration=True,profile=profile)
    r=value['manifest']['layout']['photo_rect']
    if [r[2]-r[0],r[3]-r[1]]!=list(image.size):raise PhoneError('Plansza fotometryczna wymaga pola F3 1320 × 880.')
    value['board'].paste(image,(r[0],r[1]))
    value['chart']=definition;value['chart_offset']=r[:2];value['chart_image']=image
    return value


def _samples(rgb,quad,inset=3):
    mask=np.zeros(rgb.shape[:2],np.uint8)
    cv2.fillConvexPoly(mask,np.round(quad).astype(np.int32),1)
    if inset:mask=cv2.erode(mask,np.ones((inset*2+1,inset*2+1),np.uint8))
    return rgb[mask!=0],mask


def _luma(pixels):return np.asarray(pixels,dtype=float)@np.array([.2126,.7152,.0722])


def _edge_width(rgb,mask,points):
    yy,xx=np.nonzero(mask);p0,p1=np.asarray(points);v=p1-p0
    distance=((xx-p0[0])*v[1]-(yy-p0[1])*v[0])/np.linalg.norm(v)
    keep=abs(distance)<12;distance=distance[keep];values=_luma(rgb[yy[keep],xx[keep]])
    bins=np.round(distance*4).astype(int);xs=[];ys=[]
    for key in sorted(set(bins)):
        samples=values[bins==key]
        if len(samples)>=3:xs.append(key/4);ys.append(float(np.median(samples)))
    if len(xs)<12:return dict(status='N/A',reason='EDGE_SAMPLES_INSUFFICIENT')
    x=np.array(xs);y=np.array(ys);lo=float(np.median(y[x<-5]));hi=float(np.median(y[x>5]))
    if abs(hi-lo)<15:return dict(status='N/A',reason='EDGE_CONTRAST_INSUFFICIENT')
    normalized=(y-lo)/(hi-lo)
    # Short smoothing for the measured ESF only; the source raster is unchanged.
    smooth=np.convolve(np.pad(normalized,1,mode='edge'),[.25,.5,.25],mode='valid')
    def crossing(level):
        candidates=[]
        for i in range(len(x)-1):
            if smooth[i]<=level<smooth[i+1]:candidates.append(x[i]+(level-smooth[i])*(x[i+1]-x[i])/(smooth[i+1]-smooth[i]))
        return min(candidates,key=abs) if candidates else None
    a,b=crossing(.1),crossing(.9)
    return dict(status='MEASURED' if a is not None and b is not None and b>a else 'N/A',
        width_10_90_camera_px=None if a is None or b is None or b<=a else b-a,
        contrast_code_values=abs(hi-lo),method='NATIVE_PIXELS_BINNED_ESF_MEDIAN_QUARTER_PIXEL; NOT_CERTIFIED_MTF',
        overshoot_fraction=float(max(0,float(np.max(normalized))-1)),undershoot_fraction=float(max(0,-float(np.min(normalized)))),
        esf_distance_camera_px=xs,esf_code_values=ys)


def glyph_contrast(image,measurement,definition_image=None):
    """Known technical raster masks projected onto unchanged camera pixels.

    No OCR, learned GT, upsampling or model scoring. Small masks may be N/A.
    """
    if measurement.get('status')!='MEASURED':return dict(status='N/A',reason=measurement.get('reason','UNQUALIFIED_CHART'))
    source=definition_image or chart()[0]
    if hashlib.sha256(source.tobytes()).hexdigest()!=measurement['chart']['rgb_sha256']:
        raise ValueError('Zmieniono raster wzorca; nie wolno podstawić innych masek znaków.')
    rgb=np.asarray(image.convert('RGB'));reference=np.asarray(source);offset=np.array(markers.layout_f3(1920,1080)['photo_rect'][:2])
    inverse=np.array(measurement['geometry']['inverse_camera_to_tv']);results=[]
    for patch in measurement['patches']:
        if patch['kind']!='plate':continue
        _,mask=_samples(rgb,np.array(patch['polygon_camera_px']),inset=1);yy,xx=np.nonzero(mask)
        local=np.floor(markers.project(np.c_[xx+.5,yy+.5],inverse)-offset).astype(int)
        inside=(local[:,0]>=0)&(local[:,0]<source.width)&(local[:,1]>=0)&(local[:,1]<source.height)
        local=local[inside];pixels=rgb[yy[inside],xx[inside]];ref=reference[local[:,1],local[:,0]]
        dark=_luma(pixels[(ref<64).all(axis=1)]);light=_luma(pixels[(ref>192).all(axis=1)])
        row=dict(name=patch['name'],foreground_samples=len(dark),background_samples=len(light),method='PROJECTED_KNOWN_TECHNICAL_GLYPH_MASK_NATIVE_CAMERA_PIXELS')
        if min(len(dark),len(light))<10:row.update(status='N/A',reason='INSUFFICIENT_SEPARATE_GLYPH_OR_BACKGROUND_PIXELS',weber_contrast=None)
        else:
            foreground=float(np.median(dark));background=float(np.median(light))
            row.update(status='MEASURED' if background>0 else 'N/A',foreground_luma_code=foreground,background_luma_code=background,
                weber_contrast=(background-foreground)/background if background>0 else None)
        results.append(row)
    return dict(status='MEASURED',targets=results,scope='TECHNICAL_TARGET_CONTRAST_NOT_OCR_ACCURACY')


def yuv_comparison(probe):
    if probe.get('status')!='SAMPLED_SAME_IMAGE_PROXY':return dict(status='N/A',reason=probe.get('status','NO_PROBE'))
    a=np.array([v['yuv'] for v in probe['samples']],float);actual=np.array([v['rgb'] for v in probe['samples']],float)
    y,u,v=a.T;u-=128;v-=128
    # Diagnostic hypotheses, not a production color correction. CameraX 1.4
    # uses native YUV conversion; inspect which model explains actual samples.
    models={
        'BT601_LIMITED':np.c_[1.164*(y-16)+1.596*v,1.164*(y-16)-.392*u-.813*v,1.164*(y-16)+2.017*u],
        'BT601_FULL':np.c_[y+1.402*v,y-.344136*u-.714136*v,y+1.772*u],
        'BT709_LIMITED':np.c_[1.164*(y-16)+1.793*v,1.164*(y-16)-.213*u-.533*v,1.164*(y-16)+2.112*u]}
    metrics={}
    for key,value in models.items():
        difference=abs(np.clip(np.round(value),0,255)-actual)
        metrics[key]=dict(mean_absolute_rgb_error=float(difference.mean()),max_absolute_rgb_error=float(difference.max()))
        difference=abs(np.clip(np.round(value[:,::-1]),0,255)-actual)
        metrics[key+'_SWAPPED_RB']=dict(mean_absolute_rgb_error=float(difference.mean()),max_absolute_rgb_error=float(difference.max()))
    return dict(status='MEASURED',sample_count=len(a),hypotheses=metrics,
        note='Same source timestamp and pixel coordinates; matrices are hypotheses, not fitted corrections.')


def measure(image,metadata,value):
    started=time.perf_counter();layout=value['manifest']['layout'];g=markers.geometry(image,layout)
    result=dict(schema=SCHEMA,chart=value['chart'],source_frame_id=metadata['frame_id'],
        source_timestamp_nanos=metadata['source_timestamp_nanos'],source_geometry=metadata['source_geometry'],
        png_sha256=metadata['png_sha256'],rgb_sha256=metadata['rgb_sha256'],geometry=g,status='N/A',
        station_revision=value['profile']['revision'],station_sha256=value['profile']['sha256'],
        photometry=metadata.get('photometry'),yuv_rgb=yuv_comparison(metadata.get('yuv_rgb_probe',{})),
        timing=dict(conversion_ms=metadata.get('conversion_nanos',0)/1e6,encode_ms=metadata.get('encode_nanos',0)/1e6,
            usb_roundtrip_ms=metadata.get('host_roundtrip_ms'),process_pss_kib=metadata.get('process_pss_kib'),
            bitmap_bytes=metadata.get('bitmap_allocation_bytes'),mt_mz_runtime_ms=None,
            mt_mz_runtime_reason='NO_INFERENCE_IN_TECHNICAL_PREVIEW'))
    if g['status']!='PASS':result['reason']=g['reason'];return result
    decoded=markers.decode_codes(image,layout,g);tokens=decoded['decoded_tokens']
    proof=markers.qualify_f3(tokens,value['manifest'],value['manifest_sha'],value['run_id'],value['context'])
    result['qr']=proof
    if tokens!=value['tokens'] or not proof.get('pair_verified'):result['reason']='CURRENT_TECHNICAL_CHART_QR_NOT_CONFIRMED';return result
    h=np.array(g['matrix_tv_to_camera']);rgb=np.asarray(image.convert('RGB'));rows=[];offset=np.array(value['chart_offset'])
    for p in value['chart']['patches']:
        quad=markers.project(markers.rect_points(p['rect'])+offset,h);pixels,mask=_samples(rgb,quad)
        row=dict(name=p['name'],kind=p['kind'],source_rgb=p['rgb'],polygon_camera_px=quad.tolist(),samples=len(pixels))
        if not len(pixels):row.update(status='N/A',reason='NO_PATCH_PIXELS');rows.append(row);continue
        means=pixels.mean(axis=0);luma=_luma(pixels);low,high=np.percentile(luma,[10,90])
        row.update(status='MEASURED',mean_rgb=means.tolist(),median_rgb=np.median(pixels,axis=0).tolist(),
            clipped_255_channel_fraction=(pixels==255).mean(axis=0).tolist(),near_white_250_channel_fraction=(pixels>=250).mean(axis=0).tolist(),
            luma_p10=float(low),luma_p90=float(high),contrast_p10_p90=float((high-low)/(high+low)) if high+low else None,
            blue_red_ratio=float(means[2]/means[0]) if means[0]>0 else None)
        if p['kind']=='bars':row['bar_width_tv_px']=p['bar_width_tv_px']
        if p['kind']=='plate':row['target_size_tv_px']=p['target_size_tv_px']
        if p['kind']=='edge':row['edge']=_edge_width(rgb,mask,markers.project(np.array(p['edge_tv_xy'])+offset,h))
        rows.append(row)
    measured=value['profile'].get('actual_measurement') or {}
    same_camera=station.camera_identity(metadata['source_geometry'])==station.camera_identity(measured['camera']) if measured.get('camera') else None
    corners=np.vstack([markers.rect_points(a['rect'],pixel_corners=True) for a in sorted(layout['aruco'],key=lambda a:a['id'])])
    residual=float(np.linalg.norm(markers.project(corners,np.array(measured['H_TV_to_camera']))-np.array(g['marker_corners_camera']),axis=1).max()) if same_camera and measured.get('H_TV_to_camera') is not None else None
    result.update(status='MEASURED',patches=rows,camera_matches_frozen_profile=same_camera,
        profile_residual_max_px=residual,profile_geometry_verified=residual is not None and residual<=markers.GEOMETRY_POLICY['max_reprojection_px'],
        geometry_candidate_only=True,host_measurement_ms=(time.perf_counter()-started)*1000)
    result['glyph_contrast']=glyph_contrast(image,result,value.get('chart_image'))
    result['chart_content']=chart_content_check(image,result)
    result['host_measurement_ms']=(time.perf_counter()-started)*1000
    return result


def request_frame(channel,value,*,metrology=False):
    # Refresh the native readiness snapshot on its camera owner thread. Its
    # 500 ms freshness rule is unchanged; never reuse an old applied snapshot.
    deadline=time.monotonic()+6;errors=[]
    while time.monotonic()<deadline:
        state=camera_command(channel,'status')
        if state.get('camera_ready') is not True:time.sleep(.15);continue
        request=dict(request_id=uuid.uuid4().hex,scene_id=value['run_id'],source_sha256=value['source_sha256'],
            station_id=value['profile']['station_id'],station_sha256=value['profile']['sha256'],photometry=True,metrology=metrology)
        try:
            metadata,png,image=channel.frame(request)
            metadata['host_received_monotonic_ns']=time.monotonic_ns()
            metadata['preparation_request_failures']=errors
            return metadata,png,image
        except PhoneError as exc:
            if 'CAMERA_CONFIGURATION_NOT_READY' not in str(exc):raise
            errors.append(dict(request_id=request['request_id'],reason=str(exc)))
    raise PhoneError('N/A: brak świeżego potwierdzenia konfiguracji CameraX w 6 s. Nie zapisano fikcyjnej klatki.')


def camera_command(channel,action,**fields):
    """An explicit request is not an acknowledgement of hardware state."""
    if action not in ('status','apply','reset','meter','resolution'):raise ValueError('Nieznane polecenie kamery.')
    readonly=action=='status'
    if readonly and not fields.get('confirm'):return channel.request_json('/v1/camera/status',{})
    if not readonly:channel.pause_images()
    try:
        result=channel.request_json('/v1/camera/status',{}) if readonly else channel.request_json('/v1/camera/'+action,dict(command_id=uuid.uuid4().hex,**fields))
        deadline=time.monotonic()+12;seen=set();observations=[]
        while time.monotonic()<deadline:
            state=result.get('photometry') or {};actual=state.get('observed') or {}
            if state.get('request_failure'):raise PhoneError('Aparat odrzucił ustawienie: '+state['request_failure'])
            matched=not state.get('request_pending',False) and bool(actual) and result.get('camera_ready') is True
            if action in ('apply','status'):matched=matched and state.get('status')=='OBSERVED_MATCH'
            issues=sensor_state_issues(actual,state.get('requested') or {}) if fields.get('require_calibration_ready') and actual else []
            if issues:matched=False
            if action=='meter':matched=matched and actual.get('af_mode')==1 and actual.get('af_state')==4 and (result.get('camera_observation') or {}).get('focus',{}).get('status')=='HELD'
            if action=='resolution':
                stream=(result.get('camera_observation') or {}).get('analysis') or {}
                matched=matched and bool(stream)
                if not fields.get('restore'):matched=matched and [stream.get('buffer_width_px'),stream.get('buffer_height_px')]==[fields['width'],fields['height']]
            observations.append(dict(camera_ready=result.get('camera_ready'),camera_reason=result.get('camera_reason'),
                status=state.get('status'),request_pending=state.get('request_pending'),sensor_timestamp_ns=actual.get('sensor_timestamp_ns'),
                focus=(result.get('camera_observation') or {}).get('focus',{}).get('status'),
                focus_reason=(result.get('camera_observation') or {}).get('focus',{}).get('reason'),
                af_mode=actual.get('af_mode'),af_state=actual.get('af_state'),ae_state=actual.get('ae_state'),awb_state=actual.get('awb_state'),calibration_issues=issues,
                analysis=(result.get('camera_observation') or {}).get('analysis'),matches=bool(matched)))
            if matched:seen.add(actual.get('sensor_timestamp_ns'))
            else:seen.clear()
            if len(seen)>=3:return result
            time.sleep(.15);result=channel.request_json('/v1/camera/status',{})
        raise CameraCommandError(action,observations)
    finally:
        if not readonly:channel.resume_images()


def save_measurement(directory,image,png,metadata,measurement):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    (directory/'camera.png').write_bytes(png)
    for name,value in [('frame.json',metadata),('measurement.json',measurement)]:
        (directory/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    return directory


def revalidate_geometry(profile,measurements,camera_status):
    """Recheck the frozen H, full TV margin and actual Android ROI. No new H.

    This is a spatial revalidation using live camera pixels and the native ROI
    record. It is explicitly distinct from a new recorded MT invocation.
    """
    if camera_status.get('photo_roi_enabled') is not True:raise ValueError('Android nie potwierdza aktywnego ROI F6.')
    try:roi=json.loads(camera_status['photo_roi_record'])
    except (KeyError,TypeError,ValueError):raise ValueError('N/A: brak aktualnego zapisu ROI Androida.') from None
    if roi.get('digest_sha256')!=profile['actual_measurement'].get('native_roi_sha256'):
        raise ValueError('ROI telefonu różni się od zatwierdzonego profilu; potrzebna osobna weryfikacja geometrii.')
    box=[roi['photo_roi_camera_xy'][k] for k in ('left','top','right','bottom')]
    camera=profile['actual_measurement']['camera'];size=[camera['source_image_width'],camera['source_image_height']]
    if [roi.get('source_width_px'),roi.get('source_height_px')]!=size:raise ValueError('ROI należy do innego rastra CameraX.')
    if len(measurements)<station.POLICY['min_consistent_frames']:raise ValueError('Potrzebne są co najmniej trzy zgodne klatki.')
    layout=markers.layout_f3(1920,1080);safe=station.safe_rectangle(size,profile['optimization']['margin_fraction']);rows=[];corners=[]
    for r in measurements:
        if r.get('status')!='MEASURED' or r.get('station_sha256')!=profile['sha256']:
            raise ValueError('Pomiar jest niekompletny albo pochodzi z innej rewizji profilu.')
        if not r.get('profile_geometry_verified') or station.camera_identity(r['source_geometry'])!=station.camera_identity(camera):
            raise ValueError('Zmieniono geometrię CameraX. Wykonaj natywną kalibrację H i ROI; zachowano stary profil.')
        g=r['geometry']
        if g.get('status')!='PASS' or g.get('policy')!=markers.GEOMETRY_POLICY or not r.get('qr',{}).get('pair_verified'):
            raise ValueError('Brak zgodnych dowodów F3 lub zmieniona polityka geometrii.')
        tv=markers.project(markers.rect_points([0,0,1920,1080]),g['matrix_tv_to_camera']);corners.append(tv)
        photo=markers.project(markers.rect_points(layout['photo_rect']),g['matrix_tv_to_camera'])
        if not all(safe[0]<=x<=safe[2] and safe[1]<=y<=safe[3] for x,y in tv):raise ValueError('Cała plansza nie mieści się w wymaganym marginesie.')
        if not all(box[0]<=x<=box[2] and box[1]<=y<=box[3] for x,y in photo):raise ValueError('Pole fotografii wychodzi poza ROI telefonu.')
        exclusion=markers.input_exclusion(g,layout,box)
        if exclusion['status']!='PASS':raise ValueError('Znaczniki wchodzą do ROI telefonu.')
        rows.append(dict(frame_id=r['source_frame_id'],photo_quad_camera=photo.tolist(),tv_quad_camera=tv.tolist(),
            profile_residual_max_px=r['profile_residual_max_px'],input_exclusion=exclusion))
    stability=float(np.linalg.norm(np.array(corners)-np.median(corners,axis=0),axis=2).max())
    if stability>station.POLICY['stability_max_corner_displacement_px']:raise ValueError('Niestabilne położenie planszy.')
    return dict(status='PASS_SPATIAL_REVALIDATION',frames=rows,stability_px=stability,roi=roi,
        H_policy='EXISTING_FROZEN_H_UNCHANGED',native_mt_invocation='NOT_REPEATED; PREVIOUS_RECORDED_INPUT_RETAINED')


def accepted_revision(profile,measurement_paths,camera_status,*,tv_note,meter_request,operator_source,operator_acceptance=None):
    """Return a sealed revision candidate; the existing station saver versions it."""
    station.validate_profile(profile)
    if profile.get('status')!='VERIFIED':raise ValueError('Najpierw zakończ natywną weryfikację geometrii stanowiska.')
    if camera_status.get('camera_ready') is not True or camera_status.get('photometry',{}).get('status')!='OBSERVED_MATCH':
        raise ValueError('N/A: aparat nie potwierdza teraz wybranych ustawień i gotowości klatki.')
    if not tv_note.strip() or operator_source not in ('OPERATOR_GUI_ACCEPT','OPERATOR_CHAT_ACCEPT'):
        raise ValueError('Zapis wymaga rzeczywistych ustawień TV i wyboru operatora.')
    if operator_acceptance is not None:
        a=operator_acceptance;frame=a.get('displayed_frame') or {}
        if (operator_source!='OPERATOR_GUI_ACCEPT' or a.get('source')!='CALIBRATION_ACCEPT_BUTTON'
                or a.get('action')!='ACCEPT_DISPLAYED_IMAGE' or not a.get('action_id') or not a.get('clicked_at')
                or a.get('station_sha256')!=profile['sha256'] or not frame.get('frame_id') or not frame.get('source_timestamp_nanos')
                or any(not isinstance(frame.get(k),str) or len(frame[k])!=64 for k in ('png_sha256','rgb_sha256'))
                or a.get('scope')!='VISUAL_ACCEPTANCE_ONLY_NO_NEW_PHYSICAL_MEASUREMENTS'):
            raise ValueError('Nie zapisano spójnej akceptacji wyświetlanej klatki. Odśwież obraz i ponownie kliknij „Zatwierdź kalibrację”.')
    rows=[];pins=[]
    for path in measurement_paths:
        path=Path(path);raw=path.read_bytes();r=json.loads(raw)
        expected_menu='IMAGE_ACCEPTED_PENDING_CONTENT_CHECK' if operator_acceptance is not None else 'DECLARED_CLOSED'
        if r.get('capture_purpose')!=FINAL_FRAME or r.get('tv_menu_state')!=expected_menu:
            raise ValueError('Podgląd lub klatka z menu TV nie jest dowodem końcowej kalibracji. Wykonaj pomiar po zamknięciu menu.')
        if operator_acceptance is not None and r.get('operator_acceptance')!=operator_acceptance:
            raise ValueError('Pomiar pochodzi z innego zatwierdzenia obrazu. Ponownie kliknij „Zatwierdź kalibrację”, aby pobrać trzy nowe klatki.')
        if r.get('chart_content',{}).get('status')!='PASS':
            raise ValueError('Nie potwierdzono odsłoniętej planszy technicznej; możliwe menu lub zasłonięte pola.')
        if r.get('tv_operator_note')!=tv_note:raise ValueError('Opis ustawień TV różni się od opisu przy pomiarze.')
        image=path.parent/'camera.png';meta=json.loads((path.parent/'frame.json').read_bytes())
        if hashlib.sha256(image.read_bytes()).hexdigest()!=r['png_sha256'] or meta['png_sha256']!=r['png_sha256']:
            raise ValueError('Niezgodna integralność źródłowej klatki pomiaru.')
        with Image.open(image) as decoded:
            rgb=decoded.convert('RGB')
            if hashlib.sha256(rgb.tobytes()).hexdigest()!=r['rgb_sha256']:
                raise ValueError('Niezgodny SHA pełnego rastra CameraX.')
            checked=chart_content_check(rgb,r)
            if checked!=r['chart_content'] or checked['status']!='PASS':raise ValueError('Niezgodna kontrola widoczności planszy.')
        phot=r.get('photometry') or {};actual=phot.get('observed') or {}
        issues=frame_camera_issues(phot,r['source_timestamp_nanos'])
        if issues:raise ValueError(camera_issue_message(issues[0]))
        rows.append(r);pins.append(dict(path=str(path.absolute()),sha256=hashlib.sha256(raw).hexdigest(),png_sha256=r['png_sha256'],
            frame_path=str((path.parent/'frame.json').absolute()),frame_sha256=hashlib.sha256((path.parent/'frame.json').read_bytes()).hexdigest(),
            png_path=str(image.absolute()),rgb_sha256=r['rgb_sha256']))
    if len({r['source_frame_id'] for r in rows})!=len(rows):raise ValueError('Powtórzona klatka pomiarowa.')
    requests=[r['photometry']['requested'] for r in rows]
    if not requests or not requests[0]:raise ValueError('Zastosuj wybrane ustawienia kamery, a następnie wykonaj pomiar.')
    if not requests or any(r!=requests[0] for r in requests) or (camera_status.get('photometry') or {}).get('requested')!=requests[0]:
        raise ValueError('Ustawienia kamery zmieniły się od pomiaru.')
    focus=(camera_status.get('camera_observation') or {}).get('focus') or {}
    if focus.get('status')!='HELD' or focus.get('point_source_xy')!=[meter_request.get('x'),meter_request.get('y')]:
        raise ValueError('Nie potwierdzono aktualnego punktu utrzymania AF.')
    recheck=revalidate_geometry(profile,rows,camera_status)
    stream=camera_status['camera_observation']['analysis'];size=[stream['buffer_width_px'],stream['buffer_height_px']]
    value=deepcopy(profile);value['photometry']=dict(schema=SCHEMA,status='OPERATOR_ACCEPTED_TECHNICAL_CALIBRATION',
        accepted_at=station.utc(),operator_source=operator_source,tv_operator_note=tv_note,
        camera_settings=requests[0],analysis_resolution=size,metering_request=deepcopy(meter_request),
        observed_samples=[r['photometry']['observed'] for r in rows],measurements=pins,geometry_revalidation=recheck,
        tv_menu_exclusion=dict(status='FINAL_FRAMES_ONLY',declaration='MENU_CLOSED_AT_CAPTURE_AND_ACCEPTANCE',
            source=operator_source,structural_check=rows[0]['chart_content']['policy']),
        restoration_policy='REAPPLY_AND_VERIFY_HARDWARE; AUTO_LOCK_VALUES_REQUIRE_FRESH_CALIBRATION',
        scope='TECHNICAL_CHART_ONLY; NOT_FINAL500_ACCURACY; NO_RADIOMETRIC_CALIBRATION',
        inference_runtime='NOT_MEASURED; ONLY_CONVERSION_ENCODING_USB_AND_PROCESS_MEMORY')
    value['verification_scope']=profile['verification_scope']+'; TECHNICAL_PHOTOMETRY_AND_SPATIAL_REVALIDATION'
    previous=profile.get('photometry') or {}
    if tv_note==previous.get('tv_operator_note'):
        for key in ('tv_settings','tv_values_provenance'):
            if key in previous:value['photometry'][key]=deepcopy(previous[key])
    if operator_acceptance is not None:
        value['photometry']['operator_acceptance']=deepcopy(operator_acceptance)
        value['photometry']['tv_menu_exclusion']=dict(status='FINAL_FRAMES_ONLY',
            source='AUTOMATIC_CHART_CONTENT_CHECK_AFTER_BUTTON_ACCEPTANCE',
            structural_check=rows[0]['chart_content']['policy'])
    # In particular recording_readiness is inherited byte-for-byte, never PASS.
    return station.seal(value)


def metering_request(value,measurement,capabilities):
    if measurement.get('status')!='MEASURED':raise PhoneError('Nie rozpoznano bieżącej planszy do ustawienia ostrości. Odsłoń znaczniki i odśwież obraz.')
    rect=value['manifest']['layout']['photo_rect']
    point=station.project([[(rect[0]+rect[2])/2,(rect[1]+rect[3])/2]],measurement['geometry']['matrix_tv_to_camera'])[0]
    flags=1|(2 if capabilities.get('max_regions_ae',0)>0 else 0)|(4 if capabilities.get('max_regions_awb',0)>0 else 0)
    return dict(x=float(point[0]),y=float(point[1]),flags=flags,size=.30)


def restore_camera(channel,profile,*,scene=None,evidence_directory=None):
    if hasattr(channel,'acquire_camera'):channel.acquire_camera(profile)
    config=profile.get('photometry')
    if not config:return None
    settings=config['camera_settings']
    if settings.get('ae_lock') or settings.get('awb_lock'):
        raise PhoneError('Zapisane blokady automatyki wymagają nowego pomiaru na planszy: po restarcie blokada może utrwalić inne ISO lub WB. Otwórz „Ustaw stanowisko → Obraz i optyka”.')
    current=camera_command(channel,'status');stream=(current.get('camera_observation') or {}).get('analysis') or {}
    w,h=config['analysis_resolution']
    # Native analysis-buffer dimensions, not the rotated preview bitmap size.
    if [stream.get('buffer_width_px'),stream.get('buffer_height_px')]!=[w,h]:
        current=camera_command(channel,'resolution',width=w,height=h)
    if (current.get('photometry') or {}).get('requested')!=settings:
        current=camera_command(channel,'apply',settings=settings)
    focus=(current.get('camera_observation') or {}).get('focus') or {}
    observed=(current.get('photometry') or {}).get('observed') or {};meter=deepcopy(config['metering_request'])
    needs_focus=focus.get('status')!='HELD' or focus.get('point_source_xy')!=[meter['x'],meter['y']] or observed.get('af_mode')!=1 or observed.get('af_state')!=4
    if scene is not None and needs_focus:
        # A restarted, defocused camera may not resolve any marker. Bootstrap
        # only focus at the preserved source-coordinate point, after restoring
        # the matching buffer/settings. This is not geometry/QR acceptance.
        camera_command(channel,'meter',**meter);needs_focus=False
    if scene is not None:
        # A painted Windows canvas is not proof that the phone already sees it.
        # Observe the identified board before deriving a NEW autofocus point.
        # The caller owns the calibration lease; preview was paused while the
        # preceding image request drained, even if no settings needed changing.
        channel.resume_images()
        # A newly bound camera can still return the preceding TV exposure.
        # Retry only acquisition/qualification, never autofocus on an old QR.
        for attempt in range(3):
            meta,png,image=request_frame(channel,scene);measurement=measure(image,meta,scene)
            if evidence_directory is not None:
                measurement['capture_purpose']='CAMERA_PREPARATION_ONLY'
                save_measurement(Path(evidence_directory)/f'attempt_{attempt+1}',image,png,meta,measurement)
            if measurement.get('status')=='MEASURED':break
        if measurement.get('status')!='MEASURED':raise PhoneError('Telefon nie rozpoznał bieżącej planszy w trzech klatkach przed ustawieniem ostrości. Odsłoń znaczniki i odśwież podgląd.')
        if needs_focus or not measurement.get('profile_geometry_verified'):
            meter=metering_request(scene,measurement,(current.get('photometry') or {}).get('capabilities') or {})
            needs_focus=True
    if needs_focus:
        camera_command(channel,'meter',**meter)
    result=camera_command(channel,'status',confirm=True,require_calibration_ready=True)
    result['host_metering_request']=meter
    if result['photometry']['status']!='OBSERVED_MATCH':raise PhoneError('Telefon nie potwierdził ustawień fotometrycznych profilu.')
    return result
