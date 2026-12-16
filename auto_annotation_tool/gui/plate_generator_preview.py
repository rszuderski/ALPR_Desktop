"""Presentation only: source vectors, existing working buffer, or actual MZ.

No renderer/recipe mutation. A view adapter must never be passed to a dataset
writer. HQ uses the recorded centre-aligned sample grid; AZ boxes are pixel
edges whereas AT points are pixel centres.
"""
from dataclasses import dataclass,replace
import math
import numpy as np
from ..synthetic_plates.viewport import overlay_geometry,view_dimensions

VIEWS={'Wzorzec wektorowy':'vector','Render HQ':'hq','MZ wygładzony':'smooth','MZ pikselowy':'pixels'}


def hq_quality(quality):
    return dict(quality,supersampling=max(4,int(quality['supersampling'])))


def screen_transform(dimensions,viewport_size,zoom,pan):
    w,h=dimensions;cw,ch=viewport_size
    scale=zoom or min(max(1,cw-30)/w,max(1,ch-60)/h)
    ox, oy = (cw-w*scale)/2, (ch-h*scale)/2
    # Snap the centre before adding a pixel drag. Rounding the sum at .5
    # alternates between zero and two pixels of motion on odd-sized canvases.
    if scale >= 1 and abs(scale-round(scale)) < 1e-9:
        return scale, (round(ox)+round(pan[0]), round(oy)+round(pan[1]))
    return scale, (ox+pan[0], oy+pan[1])


def view_region(dimensions, size, origin, scale, *, fixed_target=False):
    """Whole plate if it fits, otherwise a bounded window around the viewport.

    All offsets are integer screen pixels. Leave room for bilinear edge taps.
    Keep the GL target size stable so wheel events do not recreate MSAA buffers.
    """
    guard = 2 + math.ceil(scale / 2)
    extra = 64 if not fixed_target and (size[0]+128)*(size[1]+128) <= 8_388_608 else 0
    def axis(source, limit, start):
        span = source * scale
        extent = math.ceil(span) + 2*guard + 1
        if extent <= limit:
            length = limit if fixed_target else extent
            return math.floor(start) - guard - (length-extent)//2, length
        return -extra, limit + 2*extra

    x, w = axis(dimensions[0], size[0], origin[0])
    y, h = axis(dimensions[1], size[1], origin[1])
    return x, y, w, h


def region_covers(region, size, dimensions, origin, scale):
    """Whether translating the displayed tile exposes any missing source pixels."""
    guard = 2 + math.ceil(scale / 2)
    for i in (0, 1):
        left = max(0, math.floor(origin[i]) - guard)
        right = min(size[i], math.ceil(origin[i]+dimensions[i]*scale) + guard)
        if left < right and (left < region[i] or right > region[i] + region[i+2]):
            return False
    return True


@dataclass(frozen=True)
class PreviewView:
    source: object
    raster_mode: str
    dimensions: tuple
    quad: list
    boxes: list
    coordinate_system: str
    source_to_view: list


def prepare_view(sample,mode):
    if mode!='hq':
        quad,boxes=overlay_geometry(sample,mode)
        return PreviewView(sample,mode,view_dimensions(sample,mode),quad,boxes,
            'physical' if mode=='vector' else 'mz',np.eye(3).tolist())
    raster=sample.working_image
    if raster is None:raise ValueError('Brak bufora HQ. Przygotuj podgląd ponownie; PNG MZ nie będzie powiększany jako HQ.')
    mh,mw=sample.image.shape[:2];h,w=raster.shape[:2];sx,sy=w/mw,h/mh
    lift=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
    quad=np.asarray(sample.reference['plate_quad']);q=np.column_stack((quad,np.ones(len(quad))))@lift.T
    boxes=(np.asarray([g['bbox'] for g in sample.reference['glyphs']])*[sx,sy,sx,sy]).tolist()
    # Shares the high-resolution buffer. No enlarged copy of the MZ raster.
    adapter=replace(sample,image=raster)
    return PreviewView(adapter,'smooth',(w,h),(q[:,:2]/q[:,2,None]).tolist(),boxes,'mz_hq_before_reduction',lift.tolist())


def short_device(description):
    if description.get('kind')!='gpu':return 'CPU'
    return description.get('name','GPU').replace('NVIDIA GeForce ','').replace('(R)','').split('/')[0]
