"""Legalization label appearance from Dz.U. 2026 poz. 1387, annex figure 1.

Statutory dimensions, navy numbering, RP and microtext. Optical diffraction
is a shared CPU/GLSL approximation, not a measured security-foil BRDF.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import cv2
import numpy as np

WIDTH,HEIGHT,RADIUS=18.,30.,3.
MODEL='pl_legalization_2026_v1'
ASSETS=Path(__file__).with_name('assets')/'legalization_2026'


def placement(reference):
    glyphs=reference.get('glyphs',())
    prefix=len(reference.get('prefix',''))
    if not 0<prefix<len(glyphs):return None
    width,height=reference['physical_size_mm']
    from .render import glyph_set,assets,DEFAULT_GEOMETRY
    library=glyph_set(reference.get('geometry_id',DEFAULT_GEOMETRY),assets())
    boxes=[]
    for glyph in glyphs:
        points=np.concatenate([np.asarray(c) for c in library[glyph['character']]['contours']])
        lo=points.min(axis=0)+glyph['position_mm']
        span=np.ptp(points,axis=0)
        boxes.append((*lo,*span))
    geometry=reference.get('geometry_id',DEFAULT_GEOMETRY)
    left=boxes[prefix-1][0]+boxes[prefix-1][2]
    candidates=[]
    if geometry=='moped':
        candidates.append((5.,boxes[prefix][0],height-17.5-HEIGHT/2))
    elif glyphs[prefix-1].get('row_index',0)==glyphs[prefix].get('row_index',0):
        candidates.append((left,boxes[prefix][0],height-42.-HEIGHT/2))
    else:
        cy=height-(142. if geometry=='car_double' else 85.)-HEIGHT/2
        candidates.append((left,width-5.,cy))
    from .eu_symbol import symbol_geometry
    boxes.append(tuple(symbol_geometry(geometry)['field_mm']))
    clearance=.5  # More than the 0.3 mm antialias fringe of coverage().
    for left,right,cy in candidates:
        if right-left<WIDTH+2*clearance:continue
        cx=(left+right)*.5
        cy=max(HEIGHT*.5+4,min(height-HEIGHT*.5-4,cy))
        x0,y0=cx-WIDTH/2,cy-HEIGHT/2
        if any(x0<x+w+clearance and x0+WIDTH>x-clearance and
               y0<y+h+clearance and y0+HEIGHT>y-clearance for x,y,w,h in boxes):continue
        return (cx/width,cy/height,WIDTH/width,HEIGHT/height)
    return None


def coverage(uv,rect,margin=0.):
    if rect is None:return 0.
    xy=(uv-np.float32(rect[:2]))/np.float32(rect[2:])*np.float32([WIDTH,HEIGHT])
    q=np.abs(xy)-np.float32([WIDTH/2-RADIUS+margin,HEIGHT/2-RADIUS+margin])
    outside=np.sqrt(np.sum(np.maximum(q,0.)**2,axis=-1))
    distance=outside+np.minimum(np.max(q,axis=-1),0.)-RADIUS
    value=np.clip(.5-distance/.6,0.,1.)
    return value*value*(3.-2.*value)


@lru_cache(maxsize=1)
def pattern():
    from PIL import Image
    return np.asarray(Image.open(ASSETS/'pattern.png').convert('RGB')).copy()


def sample_pattern(uv,rect):
    return _sample(pattern().astype('f')/255.,uv,rect)


def _sample(texture,uv,rect):
    coords=(uv-np.float32(rect[:2]))/np.float32(rect[2:])+.5
    x=np.clip(coords[...,0]*texture.shape[1]-.5,0,texture.shape[1]-1)
    y=np.clip(coords[...,1]*texture.shape[0]-.5,0,texture.shape[0]-1)
    ix,iy=x.astype('i'),y.astype('i');jx=np.minimum(ix+1,texture.shape[1]-1);jy=np.minimum(iy+1,texture.shape[0]-1)
    fx,fy=(x-ix)[...,None],(y-iy)[...,None]
    return (texture[iy,ix]*(1-fx)*(1-fy)+texture[iy,jx]*fx*(1-fy)+texture[jy,ix]*(1-fx)*fy+texture[jy,jx]*fx*fy).astype('f')


def serial(reference):
    raw=hashlib.sha256((MODEL+reference.get('text','')).encode('ascii')).digest()
    return 'NL/'+''.join(chr(65+n%26) for n in raw[:3])+f'{int.from_bytes(raw[3:7],"little")%10_000_000:07d}'


@lru_cache(maxsize=8)
def serial_mask(number):
    from PIL import Image
    atlas=np.asarray(Image.open(ASSETS/'numbering.png').convert('L'))
    alphabet='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/'
    cells=[atlas[:,alphabet.index(c)*40:(alphabet.index(c)+1)*40] for c in number]
    strip=np.concatenate(cells,axis=1)
    # 2.5 mm letter height. Condensed advance fits the statutory vertical line.
    strip=cv2.resize(strip,(round(len(number)*1.45*20),50),interpolation=cv2.INTER_AREA)
    strip=np.rot90(strip)
    mask=np.zeros((600,360),'uint8');h,w=strip.shape
    mask[(600-h)//2:(600+h)//2,45:45+w]=strip
    return mask.astype('f')/255.


@lru_cache(maxsize=8)
def label_texture(number):
    return np.dstack((pattern(),np.rint(serial_mask(number)*255).astype('uint8')))


def numbering(uv,rect,number):
    return _sample(serial_mask(number)[...,None],uv,rect)[...,0]


def window(shape, rect, margin=2.4):
    """Pixel centres of the label and its clear rim in flat sheet coordinates."""
    h,w=shape
    cx,cy,rw,rh=rect
    rx,ry=rw*(.5+margin/WIDTH),rh*(.5+margin/HEIGHT)
    left,right=max(0,int((cx-rx)*w)),min(w,int((cx+rx)*w)+1)
    top,bottom=max(0,int((cy-ry)*h)),min(h,int((cy+ry)*h)+1)
    u,v=np.meshgrid((np.arange(left,right,dtype='f')+.5)/w,
                    (np.arange(top,bottom,dtype='f')+.5)/h)
    return np.s_[top:bottom,left:right],np.stack((u,v),axis=-1)


def paint(colour,rough,metal,rect,wear=None,light=None):
    """Lay the film over the scored substrate, before water, frost and dirt."""
    shape=colour.shape[:2]
    area,uv=window(shape,rect)
    mask=coverage(uv,rect)
    clear=coverage(uv,rect,2.)
    loss=scuff=lip=0.
    if wear is not None:
        from .plate_damage import _resize
        loss,scuff,lip=cv2.split(_resize(wear,shape)[area])
    mask*=1.-loss
    clear*=1.-loss
    # The detached edge catches a narrow highlight. A missing fragment
    # exposes the real primer, metal or oxide already present at that point.
    tone=(181.+5.*sample_pattern(uv,rect)[...,2]-60.*scuff+32.*lip)[...,None]
    if light is not None:
        tone=tone*light
    colour[area]+=(tone-colour[area])*mask[...,None]
    rough[area]+=(.16+.38*scuff-rough[area])*clear
    rough[area]+=(.20+.43*scuff+.12*lip-rough[area])*mask
    metal[area]+=(.97-.55*scuff-.23*lip-metal[area])*mask
    return area,mask


def tint(uv,directions,rect,normal=None):
    codes=sample_pattern(uv,rect)
    theta=.2+codes[...,0]*1.3+codes[...,1]*.7+codes[...,2]*.22
    if normal is not None:
        right=np.float32([1,0,0])-normal*normal[...,0,None]
        right/=np.maximum(1e-6,np.linalg.norm(right,axis=-1,keepdims=True))
        up=np.cross(normal,right)
        hx=np.sum(directions*right,axis=-1);hy=np.sum(directions*up,axis=-1)
    else:hx,hy=directions[...,0],directions[...,1]
    # First reflected grating order; wavelength-dependent return in RGB.
    path=np.abs(hx*np.cos(theta)+hy*np.sin(theta))*1120.
    spectral=np.exp(-.5*((path[...,None]-np.float32([650.,535.,450.]))/72.)**2)
    visible=np.clip((path-300.)/100.,0,1)*np.clip((840.-path)/100.,0,1)
    reveal=.4+.6*np.cos(4.5*hx+3.5*hy+codes[...,0]*2.1)**2
    strength=visible*(.40+.40*codes[...,0]+.16*codes[...,1])*reveal
    return 1.-strength[...,None]*(1.-spectral)


GLSL="""
uniform vec4 sealRect;
uniform sampler2D sealPattern;
float sealCoverage(vec2 uv){
    if(sealRect.z<=0.)return 0.;
    vec2 xy=(uv-sealRect.xy)/sealRect.zw*vec2(18.,30.);
    vec2 q=abs(xy)-vec2(6.,12.);
    float distance=length(max(q,vec2(0.)))+min(max(q.x,q.y),0.)-3.;
    float a=clamp(.5-distance/.6,0.,1.);
    return a*a*(3.-2.*a);
}
vec3 sealTint(vec2 uv,vec3 directions,vec3 normal){
    vec3 codes=texture(sealPattern,(uv-sealRect.xy)/sealRect.zw+.5).rgb;
    float theta=.2+codes.r*1.3+codes.g*.7+codes.b*.22;
    vec3 right=normalize(vec3(1.,0.,0.)-normal*normal.x);
    vec3 up=cross(normal,right);
    float hx=dot(directions,right),hy=dot(directions,up);
    float path=abs(hx*cos(theta)+hy*sin(theta))*1120.;
    vec3 offset=(vec3(path)-vec3(650.,535.,450.))/72.;
    vec3 spectral=exp(-.5*offset*offset);
    float visible=clamp((path-300.)/100.,0.,1.)*clamp((840.-path)/100.,0.,1.);
    float wave=cos(4.5*hx+3.5*hy+codes.r*2.1);
    float strength=visible*(.40+.40*codes.r+.16*codes.g)*(.4+.6*wave*wave);
    return vec3(1.)-strength*(vec3(1.)-spectral);
}
"""
