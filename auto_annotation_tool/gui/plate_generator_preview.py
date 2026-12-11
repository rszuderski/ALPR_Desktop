"""Presentation only: source vectors, existing working buffer, or actual MZ.

No renderer/recipe mutation. A view adapter must never be passed to a dataset
writer. HQ uses the recorded centre-aligned sample grid; AZ boxes are pixel
edges whereas AT points are pixel centres.
"""
from dataclasses import dataclass,replace
import numpy as np
from ..synthetic_plates.viewport import overlay_geometry,view_dimensions

VIEWS={'Wzorzec wektorowy':'vector','Render HQ':'hq','MZ wygładzony':'smooth','MZ pikselowy':'pixels'}


def hq_quality(quality):
    return dict(quality,supersampling=max(4,int(quality['supersampling'])))


def screen_transform(dimensions,viewport_size,zoom,pan):
    w,h=dimensions;cw,ch=viewport_size
    scale=zoom or min(max(1,cw-30)/w,max(1,ch-60)/h)
    ox=(cw-w*scale)/2+pan[0];oy=(ch-h*scale)/2+pan[1]
    # Odd viewport sizes must not turn a 1:1 image into a half-pixel filtered
    # image. Integer zoom has whole, equally sized blocks after resize/pan too.
    if scale>=1 and abs(scale-round(scale))<1e-9:ox,oy=round(ox),round(oy)
    return scale,(ox,oy)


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
