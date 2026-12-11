"""One viewport interface for Tk's offscreen GPU path and CPU fallback.

Vector means the physical source, before MZ normalization. An effect is always
labelled as the actual MZ raster; it is never called a vector or sharper GT.
"""
import math
import cv2
import numpy as np
from .render import _paint_vector_scene
from .eu_symbol import coverage_mask,blend


def view_dimensions(sample,mode):
    return tuple(sample.reference['raw_size']) if mode=='vector' else sample.image.shape[1::-1]


def viewport(sample,size,origin,zoom,mode,backend,background=(34,39,35)):
    if backend.kind=='gpu':
        return backend.viewport(sample,size,origin,zoom,mode=mode,physical=mode=='vector',background=background)
    w,h=map(int,size)
    if w*h>8_388_608:raise ValueError('Za duży obszar podglądu.')
    matrix=np.array([[zoom,0,origin[0]+(zoom-1)/2],[0,zoom,origin[1]+(zoom-1)/2],[0,0,1.]])
    if mode!='vector':
        return cv2.warpAffine(sample.image,matrix[:2],(w,h),
            flags=cv2.INTER_NEAREST if mode=='pixels' else cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,borderValue=background)
    image=np.full((h,w,3),background,dtype=np.uint8)
    def paint(contours,color=None,*,millimetres=False,offset=(0,0),coverage=False):
        paths=[]
        for path in contours:
            points=(np.asarray(path)+offset)*(4 if millimetres else 1)
            paths.append(points*zoom+matrix[:2,2])
        if coverage:blend(image,coverage_mask(paths,(h,w)),color)
        else:cv2.fillPoly(image,[np.rint(p*256).astype('int32') for p in paths],color,shift=8)
        return None
    _paint_vector_scene(sample,paint)
    return image


def overlay_geometry(sample,mode):
    ref=sample.reference
    if mode=='vector':return ref['raw_quad_tl_tr_br_bl'],[g['raw_bbox'] for g in ref['glyphs']]
    return ref['plate_quad'],[g['bbox'] for g in ref['glyphs']]
