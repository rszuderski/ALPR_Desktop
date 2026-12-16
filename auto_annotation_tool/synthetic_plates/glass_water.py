"""Pinned glass deposits and their projection through the existing camera."""
import math
from functools import lru_cache

import cv2
import numpy as np

from .plate_scene import _noise, _rng

# One bounded material atlas, in pane-width units. Its extent and seed do not
# depend on inclination, output resolution or preview zoom. Positive v is up.
PANE_TEXELS = 256
PANE_ATLAS_SHAPE = (3*PANE_TEXELS, 2*PANE_TEXELS)
PANE_GRID = 512
PANE_MODEL = 'pane_surface_v4_inside_camera'


def _pane_basis(u,v,pane):
    kind,tilt,curve=pane or ('flat',0.,0.)
    # Camera is INSIDE the car. The upper edge rakes towards the camera.
    # In camera-right/up/towards-camera coordinates this is negative normal Y.
    angle=-math.radians(tilt if kind=='car' else 0.)
    s,c=math.sin(angle),math.cos(angle)
    k=1.15*.01*curve if kind=='car' else 0.
    qu,qv=k*u,.14*k*v
    normal=np.stack((-qu,s-c*qv,c+s*qv),axis=-1)
    normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    # Contravariant surface components of gravity, with the pane metric.
    # On a plane their magnitude is cos(tilt from vertical), not sin(tilt).
    along=(c*qv-s)/(1.+qu*qu+qv*qv)
    gu,gv=qu*along,-c+qv*along
    return normal.astype('f'),gu,gv,qu,qv,s,c


@lru_cache(maxsize=2)
def pane_projection(shape,pane):
    """Intersect camera rays with the same raked, mildly bowed surface.

    A fixed central camera crop is used; this is not a calibrated windshield
    reconstruction. The sheet is rotated about its centre, not about the
    sensor. Sag q=.575*curve*(u*u+.14*v*v) is along its local normal.
    """
    h,w=shape
    y,x=np.indices(shape,'f')
    focal=1.6
    rx=((x+.5)/w-.5)/focal
    ry=(.5*h-y-.5)/w/focal
    kind,tilt,curve=pane or ('flat',0.,0.)
    angle=-math.radians(tilt if kind=='car' else 0.)
    s,c=math.sin(angle),math.cos(angle)
    k=1.15*.01*curve if kind=='car' else 0.
    a=c*ry+s
    aa=.5*k*(rx*rx+.14*a*a)
    bb=c-s*ry-.14*k*a*s*focal
    cc=.07*k*(s*focal)**2-c*focal
    disc=np.sqrt(np.maximum(0.,bb*bb-4.*aa*cc))
    distance=-2.*cc/np.maximum(1.e-6,bb+disc)
    u=rx*distance;v=a*distance-s*focal
    # Do not repeat/clamp the last texture row at a grazing angle or beyond
    # the finite pane: these rays have no glass material in front of them.
    valid=(distance>0.)&(distance<12.)&(np.abs(u)<1.)&(v>-2.)&(v<1.)
    normal,gu,gv,qu,qv,_,_=_pane_basis(u,v,pane)
    ray=np.stack((-rx,-ry,np.ones_like(rx)),axis=-1)
    ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
    incidence=np.maximum(0.,np.sum(normal*ray,axis=-1))
    valid &= incidence>.035
    result=(u,v,normal,gu.astype('f'),gv.astype('f'),incidence,valid)
    for array in result:array.setflags(write=False)
    return result


def pane_sample(layer,u,v):
    return cv2.remap(layer,((u+1.)*PANE_TEXELS-.5).astype('f'),
                     ((1.-v)*PANE_TEXELS-.5).astype('f'),cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def _patch(field, cx, cy, rx, ry, slant, weight):
    """Add water mass, including a low skirt that bridges neighbouring drops."""
    h,w = field.shape
    extent = rx+abs(slant)*ry
    left,right = max(0,int(cx-extent)),min(w,math.ceil(cx+extent+1))
    top,bottom = max(0,int(cy-ry)),min(h,math.ceil(cy+ry+1))
    if left>=right or top>=bottom:
        return
    y,x = np.ogrid[top:bottom,left:right]
    dy = (y-cy)/ry
    dx = (x-cx-(y-cy)*slant)/rx
    r2 = dx*dx*(1.12-.29*dy)+dy*dy
    field[top:bottom,left:right] += weight*np.maximum(0.,1.-r2)**2


@lru_cache(maxsize=3)
def pane_normals(shape,pane):
    """Central camera crop through a raked, curved vehicle windscreen.

    Coordinates are camera-right, camera-up, towards the camera. This is a
    configurable geometric approximation, not a reconstruction from RGB.
    """
    return pane_projection(shape,pane)[2]


def _footprint(shape, amount, seed, *, runoff=False, pane=None, reference_width=None):
    h,w = shape
    # Stable glass-space reference. Zoom, movement, supersampling and the
    # particular plate number never feed the placement stream.
    reference_width=w if reference_width is None else reference_width
    unit = reference_width/256.
    area = 4.*w*h/(reference_width*reference_width)
    normals=pane_normals(shape,pane) if pane else None
    inclination=math.cos(math.radians(pane[1])) if pane and pane[0]=='car' else 1.
    water = np.zeros(shape,'f')
    rng = _rng(seed,"glass spray")
    for i in range(math.ceil(172.*amount*area)):
        x,y = rng.uniform(0.,w),rng.uniform(0.,h)
        r = unit*(.54+3.1*rng.random()**2)*(.72+.62*amount)
        _patch(water,x,y,r,r*rng.uniform(.82,1.87),rng.uniform(-.35,.35),1.)
        for _ in range(int(rng.integers(0,4))):
            a = r*rng.uniform(.23,.82)
            _patch(water,x+r*rng.normal(0.,.78),y+r*rng.normal(-.5,1.),
                   a,a*rng.uniform(.78,1.7),.12,.8)

    # Joined lobes spread from a few persistent wet spots. A large pool
    # may intersect an edge of the view; it is not fitted to the plate.
    rng = _rng(seed,"glass runoff")
    for i in range(max(2,round(4.*area))):
        x = w*rng.uniform(.24,.76) if i==0 else w*rng.random()
        y = h*rng.uniform(.19,.81) if i==0 else h*rng.random()
        threshold = .16 if not i else rng.uniform(.26,.78)
        growth = max(0.,(amount-threshold)/(1.-threshold))
        radius = unit*(2.+growth**1.43*(rng.uniform(32.,53.) if not i else rng.uniform(12.,32.)))
        slant = rng.uniform(-.43,.43)
        _patch(water,x,y,radius,1.08*radius,slant,1.2*amount)
        for _ in range(14):
            angle = rng.uniform(0.,math.tau)
            span = radius*rng.uniform(.51,1.48)
            a = radius*rng.uniform(.21,.89)
            b = a*rng.uniform(.72,1.55)
            cy = y+span*math.sin(angle)
            cx = x+span*math.cos(angle)+slant*(cy-y)
            _patch(water,cx,cy,a,b,slant,rng.uniform(.56,1.18)*amount)
        # A few lobes run down the pane along a narrow, wavering neck.
        for j in range(14):
            a = radius*(.105+.25*(j/13)**4)
            cx = x+radius*(.21*math.sin(.24*j)+.087*slant*j)
            _patch(water,cx,y+radius*(.49+.117*j),a,a*1.35,slant,amount)

    if runoff:
        # Connected, gravity-driven rivulets in the same mass field. A thin
        # trailing film feeds a heavier leading drop; it is not a painted
        # line on top of the photograph. Placement is pinned to the pane.
        stream = _rng(seed,'glass rivulets')
        for i in range(max(2,round(1.6*area))):
            threshold=.12 if i==0 else stream.uniform(.22,.72)
            growth=max(0.,(amount-threshold)/(1.-threshold))
            x0=stream.uniform(.12,.88)*w
            y0=stream.uniform(-.12,.42)*h
            length=stream.uniform(.35,.78)*h*growth**.45*math.sqrt(max(.05,inclination))
            slant=stream.uniform(-.055,.055)
            phase=stream.uniform(0.,math.tau)
            if not growth:continue
            samples=max(8,math.ceil(length/max(1.,unit*1.2)))
            drift=0.
            for t in np.linspace(0.,1.,samples):
                y0t=y0+length*t
                x0t=x0+slant*length*t+drift+unit*(1.1+1.6*growth)*math.sin(t*7.+phase)
                if normals is not None:
                    nx,ny,_=normals[min(h-1,max(0,int(y0t))),min(w-1,max(0,int(x0t)))]
                    # Tangential projection of gravity: g - (g.n)n.
                    drift+=float(nx*ny/max(.05,1.-ny*ny))*length/max(1,samples-1)
                radius=unit*(.38+1.3*growth)*(.65+.35*t+.16*math.sin(13.*t+phase))
                _patch(water,x0t,y0t,radius,unit*(2.+growth),slant,.52+.48*growth)
            _patch(water,x0t,y0t,radius*1.8,radius*2.4,slant,.9+growth*.4)

    # Contact-line pinning is shared by small and large lobes.
    y,x = np.indices(shape,'f')
    dx = (_noise(shape,seed,"glass drift",6.,unit)-.5)*unit*2.7
    dy = (_noise(shape,seed,"glass fall",8.,unit)-.5)*unit*3.1
    mass = cv2.remap(water,x+dx,y+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(mass,(0,0),.32*unit)


@lru_cache(maxsize=1)
def _pane_water_material(amount,seed):
    mass=_footprint(PANE_ATLAS_SHAPE,amount,seed,reference_width=PANE_TEXELS)
    radius=_surface(mass,1.)[2]
    mass.setflags(write=False);radius.setflags(write=False)
    return mass,radius


def pane_points(u,v,pane,shape):
    """Forward projection, shared by attached marks and surface flow paths."""
    h,w=shape
    kind,tilt,curve=pane or ('flat',0.,0.)
    angle=-math.radians(tilt if kind=='car' else 0.)
    s,c=math.sin(angle),math.cos(angle)
    k=1.15*.01*curve if kind=='car' else 0.
    sag=.5*k*(u*u+.14*v*v)
    depth=1.6+s*v-c*sag
    scale=1.6/np.maximum(.05,depth)
    x=(.5+u*scale)*w-.5
    y=.5*h-(c*v+s*sag)*scale*w-.5
    return x,y,scale,depth>.05


def _pane_rivulets(shape,amount,seed,pane):
    """Persistent origins, with paths integrated in the local gravity field."""
    h,w=shape
    rng=_rng(seed,'pane rivulets')
    count=38
    u=rng.uniform(-1.,1.,count).astype('f')
    v=rng.uniform(-1.1,1.,count).astype('f')
    threshold=rng.uniform(.18,.72,count)
    growth=np.clip((amount-threshold)/(1.-threshold),0.,1.)
    distance=rng.uniform(.38,.95,count)*growth**.45
    phase=rng.uniform(0.,math.tau,count)
    paths=[]
    for step in range(80):
        normal,du,dv,*_=_pane_basis(u,v,pane)
        # Contact-line retention suppresses flow on a nearly horizontal
        # patch. This is a fixed exposure to flow, not animation time.
        gravity=np.sqrt(np.maximum(0.,1.-normal[:,1]**2))
        release=np.clip((gravity-.12)/.65,0.,1.)
        u+=distance/79.*du*release
        v+=distance/79.*dv*release
        wiggle=.003*np.sin(step*.12+phase)*growth*gravity
        x,y,scale,valid=pane_points(u+wiggle,v,pane,shape)
        paths.append(np.stack((x,y),axis=1))
    paths=np.asarray(paths).transpose(1,0,2)
    streams=np.zeros(shape,'f')
    for i,path in enumerate(paths):
        if growth[i]<=0. or not valid[i] or gravity[i]<.14:continue
        # Ignore wholly off-camera trails before converting coordinates.
        if path[:,0].max()<0 or path[:,0].min()>w or path[:,1].max()<0 or path[:,1].min()>h:continue
        line=np.round(np.clip(path,-32760.,32760.)).astype('int32')
        radius=max(.6,w/256.*(.33+.9*growth[i])*min(2.,float(scale[i])))
        cv2.polylines(streams,[line],False,float(.30+.55*growth[i]),max(1,round(radius*1.3)))
        x,y=path[-1]
        _patch(streams,x,y,1.35*radius,max(.6,radius*1.9*gravity[i]),0.,.65+.5*growth[i])
    return cv2.GaussianBlur(streams,(0,0),max(.4,w/768.*.6))


@lru_cache(maxsize=2)
def pane_mass(shape,amount,seed,pane):
    """Reuse MZ's coalescing mass, transported on the pane before projection."""
    u,v,normal,gu,gv,incidence,valid=pane_projection(shape,pane)
    mass,radius=_pane_water_material(amount,seed)
    gravity=np.sqrt(np.maximum(0.,1.-normal[:,:,1]**2))
    # A radius-dependent capillary threshold pins small drops. Larger drops
    # spread into a trailing film. Inclination changes force, not the seed.
    def movable(uu,vv):
        bond=(pane_sample(radius,uu,vv)/2.7)**2*gravity
        return np.clip((bond-.42)/1.8,0.,1.)
    fixed=pane_sample(mass,u,v)
    out=fixed*(1.-movable(u,v))
    distance=.045*amount**.65
    for fraction,weight in ((0.,.18),(.45,.30),(1.,.52)):
        uu=u-fraction*distance*gu;vv=v-fraction*distance*gv
        out+=weight*pane_sample(mass,uu,vv)*movable(uu,vv)
    out+=_pane_rivulets(shape,amount,seed,pane)
    out*=valid
    out.setflags(write=False)
    return out


def _surface(mass,unit):
    # Derive a common meniscus from the connected wet area. A previously
    # shared boundary has no independent normal or specular ring.
    wet = (mass>.095).astype("uint8")
    distance = cv2.distanceTransform(wet,cv2.DIST_L2,5)
    distance = np.minimum(distance,unit*48.)
    _,labels,stats,_ = cv2.connectedComponentsWithStats(wet)
    areas = stats[:,cv2.CC_STAT_AREA].astype("f")
    areas[0]=0.
    radii = np.sqrt(areas/math.pi)[labels]
    # Smooth the spine of each connected lens. A broad sheet has less
    # curvature than small beads and more pronounced bending near its rim.
    height = distance*(.37-.15*np.clip(radii/(unit*24.),0.,1.))
    height += unit*.21*np.minimum(mass,1.3)*wet
    small = cv2.GaussianBlur(height,(0,0),.39*unit)
    broad = cv2.GaussianBlur(height,(0,0),1.75*unit)
    weight = np.clip(distance/(3.8*unit),0.,1.)
    height = small+(broad-small)*weight
    slope_x = cv2.Sobel(height,cv2.CV_32F,1,0,scale=-.125)
    slope_y = cv2.Sobel(height,cv2.CV_32F,0,1,scale=.125)
    return slope_x,slope_y,radii


def lenses(shape, amount, seed, *, runoff=False, pane=None):
    """Trace one ray through the combined surface and record actual remap support."""
    h,w = shape
    width = max(16,round((PANE_GRID if pane is not None else 768.)*min(1.,w/h)))
    size = max(12,round(width*h/w)),width
    unit = width/256.
    mass = (pane_mass(size,amount,seed,pane) if pane is not None else
            _footprint(size,amount,seed,runoff=runoff))
    nx,ny,radius = _surface(mass,unit)
    def fit(a):
        return cv2.resize(a,(w,h),interpolation=cv2.INTER_LINEAR)
    mask = fit(np.clip((mass-.054)*5.5,0.,1.))
    nx,ny = fit(nx),fit(ny)
    dry=None
    if pane is not None:
        u,v,dry,*_=pane_projection(shape,pane)
        # Convert screen-space height derivatives back to the pane metric.
        # Simply tilting a screen-space normal would leave the footprint and
        # its optical response inconsistent at oblique incidence.
        ux=np.gradient(u,axis=1)*w;uy=np.gradient(u,axis=0)*w
        vx=np.gradient(v,axis=1)*w;vy=np.gradient(v,axis=0)*w
        determinant=ux*vy-uy*vx
        determinant=np.where(np.abs(determinant)>.01,determinant,-.01)
        hu=np.clip((-nx*vy-ny*vx)/determinant,-2.5,2.5)
        hv=np.clip((ny*ux+nx*uy)/determinant,-2.5,2.5)
        _,_,_,qu,qv,s,c=_pane_basis(u,v,pane)
        metric=1.+qu*qu+qv*qv
        a=((1.+qv*qv)*hu-qu*qv*hv)/metric
        b=((1.+qu*qu)*hv-qu*qv*hu)/metric
        gradient=np.stack((a,s*qu*a+(c+s*qv)*b,c*qu*a+(-s+c*qv)*b),axis=2)
        normal=dry-gradient
        normal/=np.linalg.norm(normal,axis=2,keepdims=True)
        nx,ny,nz=np.moveaxis(normal,-1,0)
    else:
        nz = 1./np.sqrt(1.+nx*nx+ny*ny)
        nx *= nz
        ny *= nz
    # Air-to-water Snell bend, bounded optical distance to the focal plane.
    cosine = np.sqrt(1.-(1.-nz*nz)/(1.333**2))
    deflection = (cosine-nz/1.333)/np.maximum(.3,(1.-nz*nz)/1.333+nz*cosine)
    gap = (w/width)*np.minimum(3.2*unit+1.93*fit(radius),unit*52.)
    dx,dy = -nx*deflection*gap,ny*deflection*gap
    if dry is not None:
        # An ideal clear pane is the reference photograph. Water adds the
        # differential Snell deflection about that pane's local chief ray.
        zx,zy,zz=np.moveaxis(dry,-1,0)
        cosine=np.sqrt(1.-(1.-zz*zz)/(1.333**2))
        offset=(cosine-zz/1.333)/np.maximum(.3,(1.-zz*zz)/1.333+zz*cosine)
        dx+=zx*offset*gap
        dy-=zy*offset*gap
    y,x = np.indices(shape,'f')
    maps = cv2.convertMaps(x+dx,y+dy,cv2.CV_16SC2)
    hit = mask>0.
    moved = hit&((maps[1]!=0)|(maps[0][...,0]!=x)|(maps[0][...,1]!=y))
    return maps,mask,cv2.merge((nx,ny,nz)),hit,moved


def focus(image,normal,scale):
    """Finite focus on the plate. The glass is closer to the camera."""
    soft = cv2.GaussianBlur(image,(0,0),max(.48,.73*scale))
    blend = np.minimum(.87,.24+10.*(1.-normal[...,2]))
    return cv2.blendLinear(image,soft,1.-blend,blend)
