"""Seeded road deposits, in sheet millimetres or on the fixed camera glass."""
import math

import cv2
import numpy as np

from .plate_scene import _blur, _noise, _rng


def deposits(shape, seed, location, insects, dust, density):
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
    opacity, height, tint = deposits(shape,seed,"glass",p.glass_insects,p.glass_dust,.64*scale)
    sigma = .43*scale
    coverage = _blur(opacity,sigma)
    colour = _blur(tint*opacity[...,None],sigma)/np.maximum(1.e-6,coverage[...,None])
    return coverage,_blur((height>.085).astype('f'),sigma),colour
