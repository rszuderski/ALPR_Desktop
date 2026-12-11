"""One dimensional EU/PL component shared by physical and MZ rasters.

No font, bitmap enlargement or position-dependent rotation of stars. The
legacy form remains explicitly available for reproducing historical pixels.
"""
from functools import lru_cache
from pathlib import Path
import hashlib,json,math
import numpy as np

VERSION='pl_eu_fig8_v2'
LEGACY_VERSION='legacy_p1_v1'
ASSET=Path(__file__).with_name('assets')/'eu_symbol_fig8_v2.json'

@lru_cache(maxsize=1)
def _asset_bytes():
    return ASSET.read_bytes()

@lru_cache(maxsize=1)
def asset():
    return json.loads(_asset_bytes().decode('utf-8'))

def regular_star(center,width):
    """Regular pentagram outline, upper tip first, clockwise in image space."""
    outer=width/(2*math.cos(math.pi/10))
    inner=outer*math.sin(math.pi/10)/math.sin(3*math.pi/10)
    return [[center[0]+(outer if i%2==0 else inner)*math.cos(-math.pi/2+i*math.pi/5),
             center[1]+(outer if i%2==0 else inner)*math.sin(-math.pi/2+i*math.pi/5)] for i in range(10)]

def _arc(cx,cy,radius):
    # Circular P bowl, maximum chord error below 0.001 mm.
    return [[cx+radius*math.cos(t),cy+radius*math.sin(t)] for t in np.linspace(-math.pi/2,math.pi/2,97)]

def symbol_geometry(geometry='car_single',version=VERSION):
    if version not in (VERSION,LEGACY_VERSION):raise ValueError('Nieznana wersja symbolu UE.')
    spec=asset();d=spec['dimensions'][geometry]
    x,y=spec['field_origin_mm'];bw,bh=d['b'],d['c']
    baseline=(d['plate_height'] if d['f_from']=='plate_bottom' else y+bh)-d['f']
    pl_origin=[x+bw-d['e']-spec['pl']['width'],baseline-spec['pl']['height']]
    center=[x+bw-d['d'],pl_origin[1]-d['g']]
    centers=[[center[0]+d['a']/2*math.sin(n*math.pi/6),center[1]-d['a']/2*math.cos(n*math.pi/6)] for n in range(12)]
    stars=[regular_star(c,d['a']/6) for c in centers]
    p=spec['pl'];cy=p['p_bowl_height']/2;cx=p['p_width']-cy
    outer=[[0,0],*_arc(cx,cy,cy),[p['stroke'],p['p_bowl_height']],[p['stroke'],p['height']],[0,p['height']]]
    hole=[[p['stroke'],p['stroke']],*_arc(cx,cy,cy-p['stroke']),[p['stroke'],p['p_bowl_height']-p['stroke']]]
    l=[[0,0],[4,0],[4,16],[p['l_width'],16],[p['l_width'],20],[0,20]]
    l_offset=p['width']-p['l_width']
    if version==LEGACY_VERSION:
        stars=[]
        for c in centers:
            stars.append([[c[0]+(d['a']/12 if i%2==0 else d['a']/30*.96)*math.cos(-math.pi/2+i*math.pi/5),
                           c[1]+(d['a']/12 if i%2==0 else d['a']/30*.96)*math.sin(-math.pi/2+i*math.pi/5)] for i in range(10)])
        outer=[[0,0],[12,0],[12,12],[4,12],[4,20],[0,20]]
        hole=[[4,4],[8,4],[8,8],[4,8]]
        l=[[0,0],[4,0],[4,16],[12,16],[12,20],[0,20]];l_offset=15
    return dict(version=version,field_mm=[x,y,bw,bh],circle_center_mm=center,circle_diameter_mm=d['a'],
        star_centers_mm=centers,stars=stars,star_width_mm=d['a']/6,pl_origin_mm=pl_origin,
        p_contours=[outer,hole],l_contours=[l],l_offset_mm=l_offset)

def paint_symbol(paint,geometry='car_single',version=VERSION):
    """Use the caller's existing scene transform and paint operation."""
    data=symbol_geometry(geometry,version);spec=asset();x,y,w,h=data['field_mm']
    exact=version==VERSION
    paint([[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]],spec['blue_bgr'],millimetres=True,coverage=exact)
    for star in data['stars']:
        paint([star],spec['yellow_bgr'],millimetres=True,coverage=exact)
    paint(data['p_contours'],spec['white_bgr'],millimetres=True,offset=data['pl_origin_mm'],coverage=exact)
    paint(data['l_contours'],spec['white_bgr'],millimetres=True,
          offset=[data['pl_origin_mm'][0]+data['l_offset_mm'],data['pl_origin_mm'][1]],coverage=exact)

def recipe(version=VERSION):
    if version not in (VERSION,LEGACY_VERSION):raise ValueError('Nieznana wersja symbolu UE.')
    return dict(version=version,asset_sha256=hashlib.sha256(_asset_bytes()).hexdigest(),
                annotation_scope='decoration_only',rasterization='pixel_area' if version==VERSION else 'legacy_fillPoly')

def _clip(poly,axis,bound,greater):
    if not poly:return []
    result=[];prev=poly[-1];previous=prev[axis]>=bound if greater else prev[axis]<=bound
    for point in poly:
        inside=point[axis]>=bound if greater else point[axis]<=bound
        if inside!=previous:
            t=(bound-prev[axis])/(point[axis]-prev[axis])
            result.append((prev[0]+t*(point[0]-prev[0]),prev[1]+t*(point[1]-prev[1])))
        if inside:result.append(point)
        prev,previous=point,inside
    return result

def _area(poly):
    if len(poly)<3:return 0.
    return abs(sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(poly,poly[1:]+poly[:1])))*.5

def coverage_mask(contours,shape):
    """Exact polygon/pixel intersections. First ring is solid, others holes.

    This avoids inclusive integer edges inflating tiny stars differently at
    different pixel phases. It changes no physical dimensions and adds no blur.
    The same working raster and final INTER_AREA reduction remain in use.
    """
    height,width=shape;all_points=np.concatenate(contours)
    x0=max(0,math.ceil(all_points[:,0].min()-.5));x1=min(width,math.floor(all_points[:,0].max()+.5)+1)
    y0=max(0,math.ceil(all_points[:,1].min()-.5));y1=min(height,math.floor(all_points[:,1].max()+.5)+1)
    result=np.zeros(shape,np.uint8)
    if x1<=x0 or y1<=y0:return result
    key=tuple(tuple((float(x-x0),float(y-y0)) for x,y in contour) for contour in contours)
    size=(y1-y0,x1-x0)
    # Cache only the small immutable symbol tiles, never a plate/photo raster.
    # 64 * 64 KiB bounds stored masks to 4 MiB; large physical exports bypass it.
    tile=_cached_tile(key,size) if size[0]*size[1]<=65536 else _coverage_tile(key,size)
    result[y0:y1,x0:x1]=tile
    return result

@lru_cache(maxsize=64)
def _cached_tile(contours,shape):
    tile=_coverage_tile(contours,shape);tile.flags.writeable=False
    return tile

def _coverage_tile(contours,shape):
    height,width=shape;coverage=np.zeros(shape,np.float32)
    for index,contour in enumerate(contours):
        p=np.asarray(contour,dtype=float);poly=[tuple(v) for v in p]
        x0=max(0,math.ceil(p[:,0].min()-.5));x1=min(width,math.floor(p[:,0].max()+.5)+1)
        y0=max(0,math.ceil(p[:,1].min()-.5));y1=min(height,math.floor(p[:,1].max()+.5)+1)
        sign=1 if index==0 else -1
        if len(p)==4 and len(np.unique(p[:,0]))==2 and len(np.unique(p[:,1]))==2:
            xx=np.arange(x0,x1);yy=np.arange(y0,y1)
            wx=np.clip(np.minimum(xx+.5,p[:,0].max())-np.maximum(xx-.5,p[:,0].min()),0,1)
            wy=np.clip(np.minimum(yy+.5,p[:,1].max())-np.maximum(yy-.5,p[:,1].min()),0,1)
            coverage[y0:y1,x0:x1]+=sign*np.outer(wy,wx)
            continue
        for y in range(y0,y1):
            strip=_clip(_clip(poly,1,y-.5,True),1,y+.5,False)
            if not strip:continue
            lo=max(x0,math.ceil(min(v[0] for v in strip)-.5));hi=min(x1,math.floor(max(v[0] for v in strip)+.5)+1)
            for x in range(lo,hi):
                clipped=_clip(_clip(strip,0,x-.5,True),0,x+.5,False)
                coverage[y,x]+=sign*_area(clipped)
    return np.rint(np.clip(coverage,0,1)*255).astype(np.uint8)

def blend(image,mask,color):
    selected=mask>0
    alpha=mask[selected].astype(np.float32)[:,None]/255
    image[selected]=np.rint(image[selected]*(1-alpha)+np.asarray(color)*alpha).astype(np.uint8)
