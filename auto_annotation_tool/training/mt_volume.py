"""Shared MZ medium, viewed through the MT camera with a per-pixel far stop."""
from functools import lru_cache

import cv2
import numpy as np

from ..synthetic_plates import plate_air as air
from ..synthetic_plates import plate_optics, precipitation
from ..synthetic_plates.plate_scene import _capture_distance


@lru_cache(maxsize=6)
def _estimate(rows, cols, pixels):
    """Relative depth prior for road photographs. No metric or GT information.

    A road recedes towards the horizon. Locally dark, high-contrast regions
    tend to be closer than the sky/haze. Propagate those cues along similar
    colours, stopping diffusion across strong edges. Cache only small RGBs.
    """
    rgb = np.frombuffer(pixels, 'uint8').reshape(rows, cols, 3).astype('f')/255.
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    y = (np.arange(rows,dtype='f')[:,None]+.5)/rows
    channel = cv2.erode(rgb.min(2),np.ones((7,7),'uint8'))
    texture = np.sqrt(np.maximum(0.,cv2.blur(gray*gray,(13,13))-cv2.blur(gray,(13,13))**2))
    sky = np.clip((rgb[:,:,0]-rgb[:,:,2]) * 2.8 + channel,0.,1.) * np.clip(2.-4.*y,0.,1.)
    prior = .85 - .55*np.clip((y-.4)/.6,0.,1.)
    raw = prior+.17*(channel-.4)-.27*np.minimum(1.,texture*6.)+.19*sky
    # Weighted diffusion on a 4-neighbour colour graph, with a data term.
    def affinity(delta):
        return np.exp(-48.*(delta*delta).sum(2))
    ax,ay = affinity(np.diff(rgb,axis=1)),affinity(np.diff(rgb,axis=0))
    denom = np.full_like(gray,.14)
    denom[:,1:] += ax
    denom[:,:-1] += ax
    denom[1:] += ay
    denom[:-1] += ay
    depth = raw
    for _ in range(12):
        out = .14*raw
        out[:,1:] += ax*depth[:,:-1]
        out[:,:-1] += ax*depth[:,1:]
        out[1:] += ay*depth[:-1]
        out[:-1] += ay*depth[1:]
        depth = out/denom
    depth = np.clip(depth,.14,1.).astype('f')
    depth.setflags(write=False)
    return depth


def limits(source, estimated):
    h,w = source.shape[:2]
    k = min(1.,320/max(w,h))
    rows,cols = max(2,round(h*k)),max(2,round(w*k))
    if not estimated:
        return np.ones((rows,cols),'f')
    small = cv2.resize(source,(cols,rows),interpolation=cv2.INTER_AREA)
    return _estimate(rows,cols,small.tobytes())


def emitters(p, image):
    """Use R1–R3 coordinates. Project real peaks only when explicitly selected."""
    h,w = image.shape[:2]
    lights = []
    peaks = None
    for index,(src,dst,rgb,power,cone,radius) in enumerate(
            plate_optics.emitters(p,(h,w),include_disabled=True),1):
        if power<=.001:
            continue
        kind = getattr(p,'mt_light_'+str(index))
        if kind=='image':
            if peaks is None:
                # Reject diffuse white and avoid selecting one lamp twice.
                gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                side = max(7,round(max(h,w)*.06))|1
                peaks = cv2.subtract(gray,cv2.blur(gray,(side,side)))
                peaks[gray<216] = 0
            _,level,_,(x,y) = cv2.minMaxLoc(peaks)
            if level<48:
                lights.append(((0.,0.,1.),(0.,0.,0.),(0.,0.,0.),0.,1.,.1))
                continue
            cv2.circle(peaks,(x,y),max(6,round(.04*w)),0,-1)
            spot = image[y,x,::-1].astype('f')
            rgb = spot/np.maximum(1.,spot.max())*np.asarray(rgb)
            src = ((x+.5)/w-.5,(.5*h-y-.5)/w,.01)
            dst = (src[0]*.5,src[1]*.5,.95)
            power *= level/255.
        elif kind=='street':
            src = (src[0],max(.5*h/w,abs(src[1])),max(.28,src[2]))
            cone = max(.56,cone)
        elif kind=='sun':
            src = (3.*src[0],abs(src[1])*3.+.15,2.4)
            cone,power = max(.6,cone),power*3.5
        lights.append((tuple(map(float,src)),tuple(map(float,dst)),tuple(map(float,rgb)),
                       float(power),float(cone),float(radius)))
    return tuple(lights)


def _shadow(stop,aspect,distance,source,x,y,z):
    """Screen-space approximation of visibility along a voxel-to-light ray.

    Treat the first visible surface as opaque. Off-screen points have no
    evidence, so they cannot cast shadows. Finish before the light itself.
    """
    h,w = stop.shape
    visible = np.ones_like(x)
    for t in (.12,.28,.46,.66,.85):
        depth = z + t*(source[2]-z)
        mag = 1./np.maximum(.05,1.-depth/distance)
        u = ((x+t*(source[0]-x)+.1*depth)*mag+.5)*w-.5
        v = (.5-(y+t*(source[1]-y)+.08*depth)*mag/aspect)*h-.5
        surface = cv2.remap(stop,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=-2.)
        # A soft bias avoids self-shadowing on an uncertain RGB depth estimate.
        visible = np.minimum(visible,np.clip(1.-(surface-depth-.025)*10.,.15,1.))
    return visible


@lru_cache(maxsize=2)
def _material(medium,tint):
    """Retain the MZ medium independently of moving R1-R3 emitters."""
    from types import SimpleNamespace
    nz,ny,nx = air._NZ,air._NY,air._NX
    z,y,x = np.indices((nz,ny,nx),dtype='f').reshape(3,-1,nx)
    x = x*(2./(nx-1))-1.
    y = y*(1.56/(ny-1))-.78
    z = z*(air._DEPTH/(nz-1))
    sigma = np.zeros_like(x)
    g = np.zeros_like(x)
    bgr = np.zeros((*x.shape,3),'f')
    colors = air.appearance(SimpleNamespace(air_tint=tint))
    for kind,field,detail,k in air._components(medium):
        color,phase = colors[kind]
        density = k*air._density(field,detail,x,y,z)
        sigma += density
        g += phase*density
        bgr += density[...,None]*np.float32(color)
    normalizer = 1./np.maximum(1.e-6,sigma)
    g *= normalizer
    bgr *= normalizer[...,None]
    return (np.dstack((bgr,g)).reshape(nz,ny,nx,4),sigma.reshape(nz,ny,nx),x,y,z)


@lru_cache(maxsize=2)
def _radiance(medium, lights, tint, sky, gain, distance, occluders):
    """CPU reference for the same retained medium and source-light shader."""
    material,sigma,x,y,z=_material(medium,tint)
    nz,ny,nx=sigma.shape
    bgr=material[...,:3].reshape(-1,nx,3)
    g=material[...,3].reshape(-1,nx)
    light = np.full_like(bgr,sky)
    if gain and lights:
        eye = (-.10*distance-x,-.08*distance-y,distance-z)
        length = np.sqrt(sum(a*a for a in eye))
        eye = tuple(v/length for v in eye)
        stop = None
        if occluders:
            shape,data = occluders
            stop = np.frombuffer(data,"f").reshape(shape)
        for src,dst,rgb,power,cone,radius in lights:
            if power<=.001:continue
            axis = np.float32(dst)-np.float32(src)
            axis /= max(1.e-6,float(np.linalg.norm(axis)))
            beam = air._beam(x,y,z,src,axis,radius,cone,power,False,eye,g,
                             air._light_depth(medium,src))
            if stop is not None:
                beam *= _shadow(stop,medium[1],distance,src,x,y,z)
            light += (beam*gain*.72)[...,None]*np.float32(rgb[::-1])
    return np.dstack((bgr*light,sigma.reshape(-1,nx))).reshape(nz,ny,nx,4)


def _paths(shape,aspect,distance):
    h,w = shape
    v,u = np.indices((h,w),dtype='f')
    u = (u+.5)/w-.5
    v = (.5-(v+.5)/h)*aspect
    dx,dy = (u/distance+.10),(v/distance+.08)
    length = np.sqrt(1.+dx*dx+dy*dy)
    return u,v,dx,dy,length


def _cpu(field,far,paths):
    u,v,dx,dy,length = paths
    n,h,w,_ = field.shape
    trans = np.ones_like(far)
    color = np.zeros((*far.shape,3),'f')
    step = air._DEPTH/n
    # Each slice spans 1/n of the path. Clip the last step continuously.
    for i in range(n):
        z = air._DEPTH*(1.-i/(n-1))
        x = (1.+u-dx*z)*((w-1)*.5)
        y = (.78+v-dy*z)*((h-1)/1.56)
        layer = cv2.remap(field[n-i-1],x,y,cv2.INTER_LINEAR)
        depth = np.clip(far*n-i,0.,1.)*step*length
        passed = np.exp(-layer[...,3]*depth)
        color += (trans*(1.-passed))[...,None]*layer[...,:3]
        trans *= passed
    return trans,color


def _cuda(field,far,paths,arrays):
    # A single transfer of the small source volume. Ray marching and
    # front-to-back compositing remain on the selected CUDA device.
    torch = arrays.torch
    u,v,dx,dy,length = (arrays.asarray(a) for a in paths)
    n,h,w,_ = field.shape
    volume = arrays.asarray(field).permute(0,3,1,2).flip(0)
    trans = torch.ones_like(u)
    color = torch.zeros((3,*u.shape),device=arrays.device)
    end = arrays.asarray(far.copy())*n
    for start in range(0,n,8):
        ix = torch.arange(start,min(start+8,n),dtype=torch.float32,device=arrays.device)[:,None,None]
        z = air._DEPTH*(1.-ix/(n-1))
        # Match the 1/32-pixel linear remap phases used by the CPU renderer.
        qx = torch.round((1.+u-dx*z)*((w-1)*16.))/((w-1)*16.)-1.
        qy = torch.round((.78+v-dy*z)*((h-1)*32./1.56))/((h-1)*16.)-1.
        grid = torch.stack((qx,qy),dim=-1)
        layer = torch.nn.functional.grid_sample(volume[start:start+8],grid,align_corners=True)
        optical = (end-ix).clamp(0,1)*length*(air._DEPTH/n)*layer[:,3]
        after = torch.exp(-optical.cumsum(0))*trans
        before = torch.cat((trans[None],after[:-1]))
        color += ((before-after)[:,None]*layer[:,:3]).sum(0)
        trans = after[-1]
    return trans.cpu().numpy(),color.permute(1,2,0).cpu().numpy()


def render(image, p, seed, lights, far, arrays, *, backend='auto'):
    h,w = image.shape[:2]
    aspect = h/w
    distance = _capture_distance(p)
    sky,gain = air.exposure(p)
    medium = air._medium(p,seed,aspect,full_frame=True)
    occluders = None
    if lights and gain and far.min()<1.:
        occluders = far.shape, ((1.-far)*air._DEPTH).astype('f').tobytes()
    rows = np.empty((0,12),'f')
    stop = (1.-cv2.resize(far,(w,h)))*air._DEPTH
    material=_material(medium,p.air_tint)
    depths=None
    if backend!='cpu' and lights:
        from ..synthetic_plates.backend import shared_pass
        depths,_=shared_pass('photo_depths',material[1],lights)
    if depths is None:
        depths=air.incident(p,seed,aspect,lights,full_frame=True)
    if precipitation.active(p):
        geometry = dict(input_size=(w,h),output_size=(w,h),matrix=np.eye(3))
        rows = precipitation.projected(p,seed,(1050.,1050.*aspect),(w,h),lights,
                                       geometry=geometry,full_frame=True,incident_depths=depths)
    reason = ''
    if backend != 'cpu':
        from ..synthetic_plates.backend import shared_pass
        accelerated,description = shared_pass('photo_volume',image,material,depths,lights,
            tuple(sky),gain,far,distance,rows,stop)
        reason = description.get('reason','')
        if accelerated is not None:
            device='OpenGL/MZ · '+description['name']
            return accelerated,dict(transmission_mean=None,projected_particles=len(rows),
                layers=air._NZ,lights=len(lights),volume_device=device,
                particle_device=device,volume_fallback='')
    field = _radiance(medium,lights,p.air_tint,tuple(sky),gain,distance,occluders)
    paths = _paths(far.shape,aspect,distance)
    maps = _cuda(field,far,paths,arrays) if arrays.cuda else _cpu(field,far,paths)
    result,through = air.apply(image,maps)
    if len(rows):
        result = precipitation.composite(result,rows,scene_z=stop,continuous=True)
    return result,dict(transmission_mean=float(through.mean()),projected_particles=len(rows),
                       layers=field.shape[0],lights=len(lights),volume_device='cuda' if arrays.cuda else 'cpu',
                       particle_device='cpu',volume_fallback=reason)
