"""Seeded road deposits, in sheet millimetres or on the fixed camera glass."""
import math
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np

from .plate_scene import _blur, _noise, _rng


class _Species(NamedTuple):
    name: str
    weight: float
    group: tuple
    radius_mm: tuple
    girth: float
    pigment: tuple


# Weights describe encounters, not individuals. A swarm leaves several
# separate traces, whereas a large insect strikes the surface on its own.
_SPECIES = (
    _Species('midge',     .54, (5, 13), (.65, 1.15), .36, (24, 35, 44)),
    _Species('mosquito',  .20, (3,  7), (1.15, 1.9), .22, (30, 42, 59)),
    _Species('housefly',  .16, (1,  1), (2.1, 3.55), .46, (22, 30, 30)),
    _Species('beetle',    .07, (1,  1), (2.9, 4.65), .64, (17, 26, 47)),
    _Species('moth',      .03, (1,  1), (3.8, 5.8),  .34, (38, 63, 85)),
)


class _Impacts(NamedTuple):
    group: np.ndarray
    species: np.ndarray
    x: np.ndarray
    y: np.ndarray
    radius: np.ndarray
    angle: np.ndarray
    variant: np.ndarray


def _impacts(shape, seed, location, insects, density):
    """Stable material coordinates in mm, independent of lighting and zoom."""
    h,w = shape
    width,height = w/density,h/density
    count = max(1,round(.36*insects*width*height/(520.*114.))) if insects else 0
    x,y,kind,size,direction,spread,stretch = _rng(seed,location+' swarms').random((count,7)).T
    limits = np.cumsum([species.weight for species in _SPECIES])
    kinds = np.searchsorted(limits,kind)
    low,high = np.array([s.group for s in _SPECIES])[kinds].T
    counts = low+(size*(high-low+1)).astype(int)
    group = np.repeat(np.arange(count),counts)
    species = kinds[group]
    # Independent streams keep the previous impacts fixed when density rises.
    u,v = _rng(seed,location+' offsets').normal(size=(len(group),2)).T
    length,rotation,mark = _rng(seed,location+' individuals').random((len(group),3)).T
    reach = np.where(counts>1,9.+24.*spread,0.)[group]
    u *= reach
    v *= reach*(.32+.54*stretch[group])
    angle = math.tau*direction[group]
    c,s = np.cos(angle),np.sin(angle)
    # Mirror outliers to keep a swarm together without a line along the edge.
    cx = width-abs((x[group]*width+c*u-s*v)%(2*width)-width)
    cy = height-abs((y[group]*height+s*u+c*v)%(2*height)-height)
    r0,r1 = np.array([s.radius_mm for s in _SPECIES])[species].T
    return _Impacts(group,species,cx,cy,r0+length*(r1-r0),math.tau*rotation,(8*mark).astype(int))


@lru_cache(maxsize=200)
def _fragment(species, variant, level):
    """Premultiplied BGR, coverage and relief per body radius in the impact plane."""
    if level:
        # Prefilter subpixel traces before sampling the pane or plate atlas.
        side = 96 >> level
        tile = cv2.resize(_fragment(species,variant,level-1),(side,side),interpolation=cv2.INTER_AREA)
        tile.setflags(write=False)
        return tile
    rng = _rng(variant,'fragment '+species.name)
    tile = np.zeros((96,96,5),'f')
    def paint(mask,tone,rise):
        mask = _blur(mask,.65)
        tile[:,:,:3] *= (1.-mask[...,None])
        tile[:,:,:3] += mask[...,None]*np.float32(tone)
        tile[:,:,3] += (1.-tile[:,:,3])*mask
        tile[:,:,4] += rise*mask
    def ellipse(mask,x,y,a,b,angle,alpha):
        cv2.ellipse(mask,(round(47.5+x*12),round(47.5+y*12)),
                    (max(1,round(a*12)),max(1,round(b*12))),angle,0,360,alpha,-1)
    # A broken, directional splash: base film, satellite spots and fragments.
    stain = np.zeros((96,96),'f')
    length = rng.uniform(1.05,1.95)
    ellipse(stain,.46,0.,length,.7,rng.uniform(-18,18),.45)
    for _ in range(17):
        x,y = rng.normal(.54,1.12),rng.normal(0.,.70)
        r = rng.uniform(.09,.49)/(1.+.32*abs(x))
        ellipse(stain,x,y,r*1.35,r,0.,rng.uniform(.26,.86))
    colour = (24,36,154) if variant in (0,5) else (48,92,124)
    paint(stain,colour,.014)
    wings = np.zeros_like(stain)
    if species.name=='beetle':
        for sign in (-1,1):
            ellipse(wings,.33,sign*.39,.95,.34,sign*12,.91)
        paint(wings,(22,44,68),.054)
    else:
        # Moths leave broad powdery fans; flies leave narrower translucent wings.
        for sign in (-1,1):
            angle = sign*rng.uniform(21.,56.)
            if species.name=='moth':
                ellipse(wings,.19,sign*.92,1.16,.60,angle,.59)
                ellipse(wings,.95,sign*.71,.72,.44,angle*.61,.41)
            else:
                ellipse(wings,.53,sign*.47,1.06,species.girth*.54,angle,.34)
        paint(wings,(83,116,140) if species.name=='moth' else (91,101,104),.013)
    body = np.zeros_like(stain)
    girth = species.girth*rng.uniform(.85,1.13)
    ellipse(body,.33,0.,.83,girth,rng.uniform(-14.,14.),.99)
    ellipse(body,-.45,0.,.41,girth*1.09,0.,.97)
    ellipse(body,-.92,0.,.26,girth*.66,0.,.94)
    paint(body,species.pigment,.14)
    tile.setflags(write=False)
    return tile


def _swarm_layer(shape,seed,location,insects,density,opacity,raised,colour):
    h,w = shape
    plan = _impacts(shape,seed,location,insects,density)
    radius = np.maximum(.55,plan.radius*density)
    levels = np.clip(np.rint(np.log2(12./radius)),0,4).astype(int)
    # Sample many tiny traces in one OpenCV pass. Only the fragments that
    # occur at this resolution are packed, with a transparent row at each end.
    for level in np.unique(levels):
        ids = np.flatnonzero(levels==level)
        keys,slots = np.unique(8*plan.species[ids]+plan.variant[ids],return_inverse=True)
        tiles = [_fragment(_SPECIES[k//8],k%8,int(level)) for k in keys]
        side = len(tiles[0])
        atlas = np.pad(np.stack(tiles),((0,0),(1,1),(0,0),(0,0))).reshape(-1,side,5)
        reach = math.ceil(5.*radius[ids].max()+.5)
        y,x = np.mgrid[-reach:reach+1,-reach:reach+1].astype('i')
        # Bound both remap axes and the temporary patch buffers for HQ images.
        batch = max(1,min(32000//len(x),65536//x.size))
        for start in range(0,len(ids),batch):
            part = ids[start:start+batch]
            ix,iy = (p[part,None,None]*density-.5 for p in (plan.x,plan.y))
            xx,yy = np.rint(ix).astype('i')+x,np.rint(iy).astype('i')+y
            dx,dy = xx-ix,yy-iy
            scale = side/(8.*radius[part,None,None])
            angle = plan.angle[part,None,None]
            a,b = scale*np.cos(angle),scale*np.sin(angle)
            sx = (side-1)*.5+a*dx+b*dy
            sy = np.clip((side-1)*.5+a*dy-b*dx,-1.,side)
            sy += 1+slots[start:start+batch,None,None]*(side+2)
            maps = [p.reshape(-1,len(x)).astype('f') for p in (sx,sy)]
            hit = cv2.remap(atlas,*maps,cv2.INTER_LINEAR).reshape(*xx.shape,5)
            active = (hit[...,3]>1.e-6)&(xx>=0)&(xx<w)&(yy>=0)&(yy<h)
            hit[...,4] *= np.minimum(4.5,plan.radius[part,None,None])
            # At overlaps mix the pigments by coverage, add relief and
            # multiply transmission. The dust substrate stays underneath.
            pixels,index = np.unique(yy[active]*w+xx[active],return_inverse=True)
            fragments = hit[active]
            mixed = np.zeros((len(pixels),5),'f')
            np.add.at(mixed,index,fragments)
            through = np.ones(len(pixels),'f')
            np.multiply.at(through,index,1.-fragments[:,3])
            pos = np.divmod(pixels,w)
            remaining = opacity[pos]*through
            coverage = 1.-through
            opacity[pos] = remaining+coverage
            pigment = mixed[:,:3]*(coverage/mixed[:,3])[:,None]
            colour[pos] = (colour[pos]*remaining[:,None]+pigment)/opacity[pos][:,None]
            raised[pos] += mixed[:,4]
    return opacity,raised,colour


def deposits(shape, seed, location, insects, dust, density, *, legacy=False):
    """Opacity, relief in mm and BGR reflectance. No dependence on luminance."""
    h, w = shape
    opacity = np.zeros(shape, 'f')
    raised = np.zeros_like(opacity)
    colour = np.empty((h,w,3), 'f')
    colour[:] = (120,147,164)
    if dust:
        # Wind-swept clearings, accumulated road powder, resolved flecks.
        def noise(name, pitch):
            return _noise(shape,seed,location+name,max(1.,pitch*density),1.)
        fine = noise(" silt", .62)
        eddy = noise(" patches", 26.)
        pockets = noise(" pockets", 5.2)
        d = dust*.01
        film = .13+.45*eddy+.21*pockets
        if location == "plate":
            y,x = np.ogrid[:h,:w]
            edge = np.minimum(np.minimum(x,w-1-x),np.minimum(y,h-1-y))/density
            film += .32*np.exp(-edge/8.)+.16*(y/h)**4
        specks = np.clip((fine-.97+.13*d)*5.,0.,.72)
        opacity = np.clip(d*film*(.46+.76*fine)+specks*d,0.,.87)
        raised = opacity*(.048+.073*specks)
        colour *= (.69+.31*pockets+.31*fine)[...,None]
    if not insects:
        return opacity,raised,colour
    if not legacy:
        return _swarm_layer(shape,seed,location,insects,density,opacity,raised,colour)

    # Archived surface profiles keep their original sequence and rendering.
    # Lighter translucent wings and a raised central fragment over a thin,
    # sometimes rust-coloured impact stain. Concentration adds new impacts
    # without moving the preceding ones.
    rng = _rng(seed,location+" road impacts")
    area = w*h/density**2
    count = max(1, round(.48*insects*area/(520.*114.)))
    for _ in range(count):
        x,y = rng.uniform(0,w),rng.uniform(0,h)
        angle = rng.uniform(-math.pi,math.pi)
        a,b = math.cos(angle),math.sin(angle)
        radius = max(.83,density*min(6.6,rng.lognormal(.64,.74)))
        reach = int(math.ceil(6.*radius))
        left,top = max(0,int(x)-reach),max(0,int(y)-reach)
        region = np.s_[top:int(y)+reach+1,left:int(x)+reach+1]
        alpha, z, tint = opacity[region],raised[region],colour[region]
        stain = np.zeros_like(alpha)
        body = np.zeros_like(alpha)
        reddish = rng.random() < .24
        def at(u,v):
            return (round(x-left+radius*(a*u-b*v)), round(y-top+radius*(b*u+a*v)))
        def axes(u,v):
            return max(1,round(u*radius)),max(1,round(v*radius))
        deg = math.degrees(angle)
        cv2.ellipse(stain,at(.62,0),axes(1.7,.76),deg,0,360,.59,-1)
        for _ in range(19):
            u,v = rng.normal(.67,1.35),rng.normal(0,.71)
            r = radius*rng.uniform(.09,.49)/(1.+.32*abs(u))
            cv2.circle(stain,at(u,v),round(r),float(rng.uniform(.32,.92)),-1)
        for side in (-1,1):
            cv2.ellipse(body,at(.63,.52*side),axes(1.08,.22),deg+side*32,0,360,.39,-1)
        cv2.ellipse(body,at(.14,0),axes(.98,.42),deg,0,360,1.,-1)
        cv2.circle(body,at(-.78,0),round(.39*radius),.98,-1)
        stain = _blur(stain,max(.36,density*.28))
        body = _blur(body,max(.31,density*.17))
        stain_tone = (22,30,146) if reddish else (45,88,121)
        for mask, rgb in ((stain,stain_tone),(body,(16,27,42))):
            through = (1.-mask)*alpha
            alpha[:] = through+mask
            tint[:] = (tint*through[...,None]+mask[...,None]*np.float32(rgb))/np.maximum(1.e-6,alpha[...,None])
        z += .032*stain+body*min(.65,.12+.079*radius/density)
    return opacity,raised,colour


def glass_layer(shape,p,seed,scale):
    from ..training.plate_scene_profile import CURRENT
    opacity, height, tint = deposits(shape,seed,"glass",p.glass_insects,p.glass_dust,.64*scale,
                                     legacy=p.material_version != CURRENT)
    sigma = .43*scale
    coverage = _blur(opacity,sigma)
    colour = _blur(tint*opacity[...,None],sigma)/np.maximum(1.e-6,coverage[...,None])
    return coverage,_blur((height>.085).astype('f'),sigma),colour
