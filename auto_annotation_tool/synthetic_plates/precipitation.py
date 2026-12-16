"""Suspended hydrometeors in the same XYZ frame as the embossed sheet.

Particle trajectories are exposed during the shutter interval in world units.
The field of finer suspended particles is integrated by plate_air.
"""
from functools import lru_cache
import math

import cv2
import numpy as np

from . import plate_air
from .plate_scene import _capture_distance, _rng
from ..training.plate_scene_profile import has_v8_effects

RAIN_MAX, SNOW_MAX = 3700, 2150
CAPACITY = RAIN_MAX+SNOW_MAX


def active(p):
    return has_v8_effects(p) and (p.air_rain>0 or p.camera_snow>0)


@lru_cache(maxsize=4)
def _population(seed,snow):
    # A stable prefix keeps existing particles in place as density increases.
    return _rng(seed,"falling snow" if snow else "rain in air").random(
        (SNOW_MAX if snow else RAIN_MAX,8),dtype='f')


def particles(p,seed,width_mm,snow,*,frame_aspect=None):
    """XYZ centre, exposure vector and radius, all in plate widths."""
    amount = p.camera_snow if snow else p.air_rain
    random = _population(seed,snow)
    draws = random[:round(len(random)*amount*.01)]
    xyz = draws[:,:3]*np.float32([1.98,1.52,plate_air._DEPTH-.04])-np.float32([.99,.76,-.022])
    full_frame = frame_aspect is not None and not snow
    if full_frame:
        # A photograph captures a frustum, not a close-up of the sheet. Sample
        # its volume (cross-section proportional to distance squared), using
        # the same seeded population and camera projection as MZ. Otherwise
        # most of the close-up particles miss the MT image altogether.
        distance = _capture_distance(p)
        near = max(.08,distance-plate_air._DEPTH+.025)
        far = distance-.025
        reach = np.cbrt(far**3-draws[:,2]*(far**3-near**3))
        xyz[:,2] = distance-reach
        span = reach/distance
        xyz[:,0] = (draws[:,0]-.5)*1.12*span-.10*xyz[:,2]
        xyz[:,1] = (draws[:,1]-.5)*1.12*frame_aspect*span-.08*xyz[:,2]
    angle,wind = plate_air.wind(p)
    c,s = math.cos(math.radians(angle)),math.sin(math.radians(angle))
    size = draws[:,3]**2
    radius = (.66+2.55*size if snow else .29+.92*size)/width_mm
    if full_frame:
        rate = math.sqrt(amount*.01)
        radius = (.12+.92*size)*(.5+.5*rate)/width_mm
    # m/s times ms gives mm. The independent XY wind tool sets the drift.
    fall = .52+1.23*draws[:,4] if snow else 4.1+4.9*size
    if full_frame:
        fall = (1.1+7.5*size)*(.65+.35*rate)
    gust = wind*(2.45 if snow else 3.2)*(.51+.84*draws[:,5])
    spin = (.22+.70*wind if snow else .12*wind)*np.sin(xyz[:,2]*19.+xyz[:,0]*13.+draws[:,6]*3.)
    velocity = np.column_stack((c*gust-s*spin,s*gust-fall+c*spin,
                                (draws[:,7]-.5)*(.2+wind)))
    delta = velocity*(p.motion_ms/width_mm)
    # Particles at different depths pass through different parts of a gust.
    xyz[:,:2] += velocity[:,:2]*(.023*(.16+xyz[:,2:3])*wind)
    return xyz,delta,radius,draws[:,6]


def _projection(xyz,dim,profile,size,view,geometry):
    width,height = size
    if view is not None:
        axes = np.float32(view.rotation)
        local = xyz@axes.T
        center = local[:,[0,2]]*np.float32([view.scale,-view.scale])+np.float32(view.center)
        return center,np.full(len(xyz),view.scale,'f'),-local[:,1],np.broadcast_to(-axes[1],xyz.shape)
    # Invert the same off-axis projection used for the plate, then use
    # the exposure's full image transform for crop/rotation/perspective.
    distance = _capture_distance(profile)
    w,h = geometry["input_size"]
    magnification = 1./np.maximum(.05,1.-xyz[:,2:3]/distance)
    xy = (xyz[:,:2]+xyz[:,2:3]*np.float32([.10,.08]))*magnification
    xy = xy*np.float32([w,-h*dim[0]/dim[1]])+np.float32([w*.5-.5,h*.5-.5])
    matrix = np.asarray(geometry["matrix"],'d')
    transformed = cv2.perspectiveTransform(xy[None,...],matrix)[0]
    factor = np.float32([width,height])/np.float32(geometry["output_size"])
    center = (transformed+.5)*factor
    divisor = np.maximum(.1,np.abs(xy@matrix[2,:2]+matrix[2,2]))
    local_scale = w*factor[0]*math.sqrt(abs(np.linalg.det(matrix)))*magnification[:,0]/divisor**1.5
    ray = np.float32([-.10*distance,-.08*distance,distance])-xyz
    ray /= np.maximum(1.e-6,np.linalg.norm(ray,axis=1,keepdims=True))
    return center,local_scale,xyz[:,2],ray


def _light(p,xyz,ray,lights,depths,medium,snow,variation):
    # Same source attenuation, angular falloff, spotlight RGB and phase
    # convention as the in-scattered volume; no lighting from a disabled lamp.
    sky,_ = plate_air.exposure(p)
    rgb = np.broadcast_to(sky[::-1],xyz.shape).copy()
    x,y,z = (v[None,:] for v in xyz.T)
    eyes = tuple(v[None,:] for v in ray.T)
    for i,(src,dst,color,power,cone,radius) in enumerate(lights):
        if power<=.001:
            continue
        axis = np.float32(dst)-np.float32(src)
        axis /= max(1.e-6,float(np.linalg.norm(axis)))
        light = plate_air._beam(x,y,z,np.float32(src),axis,radius,cone,power,i>=3,
                                eyes,.22 if snow else .47,depths[i],lights[i])[0]
        # A wet drop or snowflake outside the direct cone can still see
        # the illuminated area on the plate. Approximate that diffuse return
        # with a finite patch centred on this emitter's point of incidence.
        center = np.float32(dst)
        if abs(center[2])<.18:
            extent = np.clip(np.linalg.norm(center-np.float32(src))*cone,.046,.33)
            d2 = np.sum((xyz-center)**2,axis=1)
            reflected = power*(.22 if i>=3 else .47)*extent**2/(extent**2+d2)
            from .lamp_housing import response
            beam_direction=center-np.float32(src)
            beam_width=max(.001,float(np.linalg.norm(beam_direction))*cone+radius*.42)
            reflected *= response(lights[i],*beam_direction,beam_width)
            light += reflected*np.exp(-plate_air._sample(depths[i],x,y,z))[0]
        rgb += light[:,None]*np.float32(color)*(.89+1.68*p.night_strength)
    # Integrate extinction only on the segment from this droplet to the eye.
    # This leaves nearby flakes brighter than flakes behind dense fog.
    stop = np.full(len(xyz),_capture_distance(p),'f')
    for origin,direction,lo,hi in zip(xyz.T,ray.T,(-1.,-.78,0.),(1.,.78,plate_air._DEPTH)):
        span = np.where(direction>0.,hi-origin,origin-lo)
        stop = np.minimum(stop,span/np.maximum(np.abs(direction),1.e-6))
    stop = np.maximum(stop,0.)
    field = plate_air._extinction(medium)
    tau = np.zeros(len(xyz),'f')
    for step in range(6):
        at = xyz+ray*(stop*((step+.5)/6))[:,None]
        tau += plate_air._sample(field,*(v[None,:] for v in at.T))[0]
    visibility = np.exp(-tau*stop/6.)
    albedo = 1.02+.26*variation if snow else .49+.82*variation
    rgb *= albedo[:,None]
    rgb /= np.maximum(1.,np.max(rgb,axis=1,keepdims=True)*.78)
    return np.sqrt(np.clip(rgb,0.,1.)),visibility


def projected(p,seed,dim,size,lights,*,view=None,geometry=None,full_frame=False,incident_depths=None):
    """Project exposed capsules once for both the GL observer and CPU rasterizer."""
    if not active(p):
        return np.empty((0,12),'f')
    depths = (incident_depths if incident_depths is not None else
              plate_air.incident(p,seed,dim[1]/dim[0],lights,full_frame=full_frame))
    medium = plate_air._medium(p,seed,dim[1]/dim[0],full_frame=full_frame)
    rows = []
    for snow in (False,True):
        xyz,delta,radius,variation = particles(p,seed,dim[0],snow,
            frame_aspect=dim[1]/dim[0] if full_frame else None)
        if not len(xyz):
            continue
        center,scale,depth,eye = _projection(xyz,dim,p,size,view,geometry)
        a = _projection(xyz-.5*delta,dim,p,size,view,geometry)[0]
        b = _projection(xyz+.5*delta,dim,p,size,view,geometry)[0]
        trail = b-a
        distance = _capture_distance(p)
        near = xyz[:,2]/max(.1,distance)
        width = radius*scale
        # The lens is focused at the plate; camera-side particles soften.
        defocus = .0014 if full_frame and not snow else .019
        sigma = np.sqrt((width*.77)**2+(defocus*scale*near**1.6)**2+.35**2)
        length = np.linalg.norm(trail,axis=1)
        extent = 3.*sigma+.5*length
        hit = ((xyz[:,2]<distance)&(xyz[:,2]>0)&(center[:,0]>-extent)&
               (center[:,0]<size[0]+extent)&(center[:,1]>-extent)&(center[:,1]<size[1]+extent))
        if view is not None:
            hit = (depth<distance)&(center[:,0]>-extent)&(center[:,0]<size[0]+extent)&(
                   center[:,1]>-extent)&(center[:,1]<size[1]+extent)
            if eye[0,2]<-.0001:
                xy = xyz[:,:2]-eye[:,:2]*(xyz[:,2:3]/eye[:,2:3])
                hit &= (np.abs(xy[:,0])>.5)|(np.abs(xy[:,1])>.5*dim[1]/dim[0])
        if not hit.any():
            continue
        rgb,visible = _light(p,xyz[hit],eye[hit],lights,depths,medium,snow,variation[hit])
        # Normalize energy over the swept image instead of making a longer
        # exposure create a solid white line. Unresolved cores retain coverage.
        strength = (.98 if snow else .77)*np.minimum(1.,(width[hit]/sigma[hit])**1.38)
        strength *= visible/(1.+(.18 if snow else .12)*length[hit]/sigma[hit])
        rows.append(np.column_stack((center[hit],trail[hit],sigma[hit],strength,depth[hit],
                                     np.full(len(rgb),int(snow)),rgb,variation[hit])))
    if not rows:
        return np.empty((0,12),'f')
    out = np.vstack(rows).astype('f')
    return np.ascontiguousarray(out[np.argsort(out[:,6])])


def composite(image,rows,maps=None,*,scene_z=None,continuous=False,physical=False):
    """Back-to-front CPU reference. Only captured coverage affects QC."""
    h,w = image.shape[:2]
    source=np.square(image.astype('f')/255.) if physical else None
    result = source.copy() if physical else image.astype('f') if continuous else image.copy()
    for x,y,tx,ty,sigma,opacity,z,snow,r,g,b,phase in rows:
        ex,ey = abs(tx)*.5+3*sigma,abs(ty)*.5+3*sigma
        x0,x1 = max(0,int(x-ex)),min(w,math.ceil(x+ex))
        y0,y1 = max(0,int(y-ey)),min(h,math.ceil(y+ey))
        if x1<=x0 or y1<=y0:
            continue
        v,u = np.ogrid[y0:y1,x0:x1]
        a,c = u+.5-x,v+.5-y
        covered=((a>=-ex)&(a<ex)&(c>=-ey)&(c<ey)) if physical else None
        t = np.clip((a*tx+c*ty)/max(.0001,tx*tx+ty*ty),-.5,.5)
        dx,dy = (a-t*tx)/sigma,(c-t*ty)/sigma
        d2 = dx*dx+dy*dy
        if snow:
            a = np.arctan2(dy,dx)+phase*6.28
            d2 *= 1.+.23*np.cos(2.*a)+.11*np.sin(3.*a+phase*19.)
        alpha = (opacity*np.exp(-.5*d2)).astype('f')
        if physical:alpha*=covered
        region = np.s_[y0:y1,x0:x1]
        if scene_z is not None:
            alpha[scene_z[region]>z] = 0.
        patch = result[region]
        transmission=0.
        if physical:
            light=np.square(np.float32([b,g,r]))
            if not snow:
                from .particle_optics import water
                sx,sy,reflection,transmission=water(dx,dy,sigma)
                mx=np.broadcast_to(u+sx,alpha.shape).astype('f')
                my=np.broadcast_to(v+sy,alpha.shape).astype('f')
                refracted=cv2.remap(source,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                light=refracted*transmission[...,None]+light*reflection[...,None]
            patch += (light-patch)*alpha[...,None]
        else:
            blended = patch+(np.float32([b,g,r])*255.-patch)*alpha[...,None]
            patch[:] = blended if continuous else np.rint(blended).clip(0,255)
        if maps is not None:
            old = maps[region]
            old[...,1] += alpha*(1.-transmission)*(1.-old[...,1])
            if physical and not snow:
                affected=(alpha>.01)&(np.hypot(sx,sy)>1./64.)
                old[...,2][affected]=1.
            if snow:
                old[...,0][alpha>.91] = 1.
    if physical:return np.rint(np.sqrt(np.maximum(0.,result))*255.).clip(0,255).astype('uint8')
    return np.rint(result).clip(0,255).astype('uint8') if continuous else result
