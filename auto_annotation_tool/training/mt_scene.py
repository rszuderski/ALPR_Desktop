"""One full-frame camera for the MT preview, preset thumbnails and TRAIN."""
from dataclasses import replace
import math

import cv2
import numpy as np

from . import mt_glass, mt_scene_profile, mt_volume
from .augmentation_compute import light_arrays
from ..synthetic_plates import plate_air, plate_optics


def _direct(image,p,lights):
    """Irradiance approximation on the photo. Never infer embossed surfaces."""
    h,w = image.shape[:2]
    strength = .22+.66*p.night_strength
    out = image.astype('f')
    y,x = np.ogrid[:h,:w]
    x,y = x.astype('f')/w-.5,(.5*h-y.astype('f'))/w
    kinds = [getattr(p,f'mt_light_{i}') for i in (1,2,3) if
             getattr(p,'traffic_headlight'+('' if i==1 else f'_{i}')+'_strength')>.001]
    for (src,dst,color,power,cone,radius),kind in zip(lights,kinds):
        if kind=='spot':
            continue  # the existing R1–R3 pass already lit the photograph
        if kind=='image':
            dx,dy = x-src[0],y-src[1]
            beam = np.exp(-(dx*dx+dy*dy)/max(.0003,radius**2*.6))
        elif kind=='sun':
            beam = .24+.12*np.clip((x-dst[0])*src[0]+(y-dst[1])*src[1],-1.,1.)
        else:
            dx,dy = x-dst[0],y-dst[1]
            beam = np.exp(-(dx*dx+dy*dy*.54)/max(.001,(cone*src[2]*.49)**2))
        out += (out*.63+65.)*(beam*strength*power)[...,None]*np.float32(color[::-1])
    return np.clip(out,0.,255.).astype('uint8')


def _highlights(image, optical):
    """Estimate distinct luminous sources, not edges of large white objects."""
    if not any((optical.lens_flare, optical.starburst, optical.bokeh,
                optical.interference, optical.crepuscular)):
        return ()
    h,w = image.shape[:2]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    side = max(15,round(max(w,h)*.05)) | 1
    score = cv2.subtract(gray,cv2.blur(gray,(side,side)))
    score[gray<222] = 0
    hits = []
    for _ in range(10):
        _,peak,_,(x,y) = cv2.minMaxLoc(score)
        if peak<82:
            break
        cv2.circle(score,(x,y),side,0,-1)
        ring = gray[max(0,y-side):y+side+1,max(0,x-side):x+side+1]
        if np.mean(ring>=210)>.20:
            continue
        hits.append((x,y,image[y,x].astype('f')*(peak/65025.)))
        if len(hits)>=5:
            break
    return hits


def _motion(image,travel,angle):
    if travel<.25:
        return image
    a = math.radians(angle)
    radius = math.ceil(travel/2)+1
    kernel = np.zeros((2*radius+1,2*radius+1),'f')
    t = np.linspace(-travel/2,travel/2,max(9,round(8*travel)+1))
    u,v = radius+t*math.cos(a),radius+t*math.sin(a)
    x,y = np.floor(u).astype(int),np.floor(v).astype(int)
    for i in (0,1):
        for j in (0,1):
            np.add.at(kernel,(y+j,x+i),(1.-np.abs(x+i-u))*(1.-np.abs(y+j-v)))
    return cv2.filter2D(image,-1,kernel/kernel.sum(),borderType=cv2.BORDER_REPLICATE)


def render(image,profile,seed,*,source,geometry,backend,legacy):
    """Keep earlier presets byte-compatible when all frame effects are off."""
    if not mt_scene_profile.active(profile):
        return legacy(image,profile,seed=seed,backend=backend)
    optical = mt_scene_profile.optics(profile)
    h,w = image.shape[:2]
    lights = mt_volume.emitters(profile,source)
    disabled = {('traffic_headlight'+('' if i==1 else f'_{i}')+'_strength'):0.
                for i in (1,2,3) if getattr(profile,'mt_light_'+str(i))!='spot'}
    out,device = legacy(image,replace(profile,**disabled),seed=seed,backend=backend)
    if disabled:
        out = _direct(out,profile,lights)
    evidence = dict(schema=profile.frame_version,depth='off',seed=seed)
    def accelerated(stage,size,execute):
        nonlocal device
        if stage=='volume':
            # MZ owns the GL camera/particle pass. Do not initialize a second
            # CUDA context merely to hand that work to the retained GL owner.
            from .augmentation_compute import NumpyArrays
            result=execute(NumpyArrays())
            evidence[stage+'_device']='cpu'
            device+=' + CPU volume'
            return result
        try:
            with light_arrays(*size,backend=backend) as ops:
                result = execute(ops)
                gpu = ops.cuda
        except RuntimeError as exc:
            if backend=='cpu' or not any(k in str(exc).lower() for k in ('cuda','cublas','out of memory')):
                raise
            evidence[stage+'_fallback'] = str(exc)
            with light_arrays(*size,backend='cpu') as ops:
                result = execute(ops)
            gpu = False
        evidence[stage+'_device'] = 'cuda' if gpu else 'cpu'
        device = 'CUDA/Torch '+stage+' + '+device if gpu else device+' + CPU '+stage
        return result

    if plate_air.enabled(optical):
        estimated = profile.mt_depth=='estimated'
        far = mt_volume.limits(source,estimated)
        evidence.update(depth='relative_rgb_v1' if estimated else 'constant',
                        relative_range=[float(far.min()),float(far.max())])
        # The shared MZ owner checks the adapter and bounded GL allocations.
        batch_shape = (far.shape[0]*2,far.shape[1]*2)
        out,meta = accelerated('volume',batch_shape,
            lambda ops: mt_volume.render(out,optical,seed,lights,far,ops,backend=backend))
        evidence.update(meta)
        if str(meta.get('volume_device','')).startswith('OpenGL/MZ'):
            device=device.replace('CUDA/Torch volume','OpenGL/MZ volume').replace('CPU volume','OpenGL/MZ volume')
    width,height = geometry['output_size']
    out = _motion(out,profile.mt_travel*w/width,profile.mt_heading)
    scale = max(1,round(w/384.))
    if optical.camera_drops:
        water = mt_glass.film(width,height,profile,geometry['seed'])
        out = accelerated("glass",(h,w),lambda ops: mt_glass.apply(out,water,optical,lights,ops,
                                                                pane_shape=mt_glass.pane(profile)))
    if optical.glass_dust or optical.glass_insects:
        out = mt_glass.soil(out,profile,optical,geometry['seed'],scale)
    if optical.camera_drops or optical.glass_dust or optical.glass_insects:
        evidence['glass_surface']=dict(model=mt_glass.glass_water.PANE_MODEL,pane=list(mt_glass.pane(profile)),
                                      seed=geometry['seed'],material='pane_coordinates',geometry_device='cpu_cached')
    out = plate_optics.lens(out,optical,lights,scale,image_sources=_highlights(out,optical),
                           disperse_lights=True)
    geometry['frame_effects'] = evidence
    return out,device
