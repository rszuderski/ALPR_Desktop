"""One invertible chief-ray map for full-frame water and YOLO Pose labels."""
from functools import lru_cache

import cv2
import numpy as np

from ..synthetic_plates import glass_water, plate_optics, plate_deposits, plate_relief


def pane(p):
    return (('car',p.mt_glass_tilt,p.mt_glass_curve) if p.mt_glass_shape=='car' else ('flat',0.,0.))


@lru_cache(maxsize=2)
def _soil_material(dust,insects,seed):
    # One cache entry per active layer. Adjusting dust never reseeds the swarm.
    opacity,height,tint=plate_deposits.deposits(glass_water.PANE_ATLAS_SHAPE,seed,'glass',insects,dust,
                                              .64*glass_water.PANE_TEXELS/384.)
    premultiplied=tint*opacity[...,None]
    for array in (opacity,height,premultiplied):array.setflags(write=False)
    return opacity,height,premultiplied


@lru_cache(maxsize=2)
def _soil_layer(h,w,dust,insects,seed,pane_shape,water_amount):
    # Material resolution is independent of preview/export size and zoom.
    u,v,_,_,_,incidence,valid=glass_water.pane_projection((h,w),pane_shape)
    alpha=np.zeros((h,w),'f');colour=np.zeros((h,w,3),'f');body=np.zeros_like(alpha)
    wet=glass_water.pane_mass((h,w),water_amount*.01,seed,pane_shape) if dust and water_amount else None
    for powder,bugs in ((dust,0.),(0.,insects)):
        if not (powder or bugs):
            continue
        opacity,height,tint=_soil_material(powder,bugs,seed)
        coverage=glass_water.pane_sample(opacity,u,v)*valid
        reflected=glass_water.pane_sample(tint,u,v)/np.maximum(1.e-6,coverage[...,None])
        if powder:
            # Longer optical path through oblique dust; water locally clears
            # the loose powder, but never transports attached insect bodies.
            coverage=1.-np.power(1.-coverage,1./np.maximum(.3,incidence))
            if wet is not None:coverage*=1.-.60*np.clip(wet,0.,1.)
        else:
            body=glass_water.pane_sample((height>.085).astype('f'),u,v)*valid
        colour=colour*(1.-coverage[...,None])+reflected*coverage[...,None]
        alpha=alpha+(1.-alpha)*coverage
    # Focus is applied after projection: the pane is close to the camera.
    sigma=max(.4,.43*w/384.)
    alpha=cv2.GaussianBlur(alpha,(0,0),sigma)
    colour=cv2.GaussianBlur(colour,(0,0),sigma)/np.maximum(1.e-6,alpha[...,None])
    body=cv2.GaussianBlur(body,(0,0),sigma)
    for array in (alpha,body,colour):array.setflags(write=False)
    return alpha,body,colour


def soil_layer(width,height,p,seed):
    k=glass_water.PANE_GRID/max(width,height)
    return _soil_layer(max(16,round(height*k)),max(16,round(width*k)),
                       p.mt_glass_dust,p.mt_glass_insects,seed,pane(p),p.mt_camera_drops)


def soil(image,p,optical,seed,scale):
    layer=tuple(cv2.resize(item,(image.shape[1],image.shape[0])) for item in soil_layer(
        image.shape[1],image.shape[0],p,seed))
    return plate_relief.on_glass(image,optical,seed,scale,layer=layer)[0]


@lru_cache(maxsize=3)
def _film(h,w,amount,seed,pane_shape):
    maps,mask,normal,hit,_ = glass_water.lenses((h,w),amount*.01,seed,runoff=True,pane=pane_shape)
    x,y = cv2.convertMaps(*maps,cv2.CV_32FC1)
    x -= np.arange(w,dtype='f')
    y -= np.arange(h,dtype='f')[:,None]
    field = np.stack((x,y),axis=2)*mask[...,None]
    # Finite aperture averages the deflection. Constrain the bilinear field
    # to a contraction so every corner has one well-defined inverse. Fade out
    # at the frame boundary instead of clipping the projected labels.
    field = cv2.GaussianBlur(field,(0,0),2.1)
    field = 6.*np.tanh(field/6.)
    a,b = np.ogrid[:h,:w]
    border = np.minimum(np.minimum(a,h-1-a),np.minimum(b,w-1-b))
    field *= np.minimum(border/10.,1.)[...,None]
    norm = sum(np.abs(np.diff(field,axis=axis)).max() for axis in (0,1))
    field *= .78/max(.78,float(norm))
    return field,mask,normal,hit


def film(width,height,p,seed):
    k = glass_water.PANE_GRID/max(width,height)
    return _film(max(16,round(height*k)),max(16,round(width*k)),p.mt_camera_drops,seed,pane(p))


def inverse(points,field,size):
    """Solve destination + offset(destination) = source in pixel-edge units."""
    h,w = field.shape[:2]
    scale = np.float64([w,h])/size
    src = np.asarray(points,dtype='d')*scale-.5
    dst = src.copy()
    for _ in range(70):
        x,y = np.clip(dst,[0,0],[w-1.00001,h-1.00001]).T
        i,j = x.astype(int),y.astype(int)
        a,b = (x-i)[:,None],(y-j)[:,None]
        delta = (1-b)*((1-a)*field[j,i]+a*field[j,i+1])+b*((1-a)*field[j+1,i]+a*field[j+1,i+1])
        new = src-delta
        if np.max(np.abs(new-dst))<1.e-6:
            return (new+.5)/scale
        dst = new
    raise ValueError("Nie można ustalić położenia narożników po załamaniu światła.")


def transform(result,p,seed):
    from .dataset_augmentation import _validate_geometry_quad
    if not p.mt_glass_enabled or not p.mt_camera_drops:
        return
    meta = result['geometry']
    w,h = size = meta['output_size']
    field = film(w,h,p,seed)[0]
    points = result['keypoints']
    if points and len(points)!=4*len(result['bboxes']):
        raise ValueError("Wymagane są cztery narożniki każdej tablicy.")
    records = []
    for i,box in enumerate(result['bboxes']):
        cx,cy,bw,bh = np.float64(box)*[w,h,w,h]
        corners = points[4*i:4*i+4] if points else np.array([cx,cy])+np.float64(
            [[-1,-1],[1,-1],[1,1],[-1,1]])*[bw*.5,bh*.5]
        before = _validate_geometry_quad(corners,w,h,where=f"Tablica {i+1}")
        after = _validate_geometry_quad(inverse(before,field,size),w,h,where=f"Tablica {i+1}")
        if points:
            points[4*i:4*i+4] = after.tolist()
        # Include the refracted edges, which can curve between two corners.
        n = max(2,round(1536*max(bw/w,bh/h)))
        t = np.arange(n)[:,None,None]/n
        outline = before+t*(np.roll(before,-1,axis=0)-before)
        edge = inverse(outline.reshape(-1,2),field,size)
        lo,hi = edge.min(0),edge.max(0)
        result['bboxes'][i] = [*((lo+hi)*.5/size),*((hi-lo)/size)]
        records.append(dict(source_object_index=i,class_id=int(result['class_labels'][i]),
                            transformed_corners_px=after.tolist(),bbox_xyxy_px=[*lo.tolist(),*hi.tolist()]))
    meta.update(stage="mt_windscreen",objects=records,refraction=dict(
        method="bounded_inverse_v1",water_model=glass_water.PANE_MODEL,pane=list(pane(p)),seed=seed,
        amount=p.mt_camera_drops,grid=list(field.shape[:2])))
    if records:
        meta['validation']['status']="REFRACTED_ANNOTATIONS_VALIDATED"


def _remap(image,field,arrays):
    if not arrays.cuda:
        return cv2.remap(image,field,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    h,w = image.shape[:2]
    # Keep the same interpolation phases as the guarded CPU path and reuse
    # the selected device. Border replication also works on one-pixel axes.
    torch = arrays.torch
    source = arrays.asarray(image).permute(2,0,1)[None]
    shift = torch.round(arrays.asarray(field)*32.)/32.
    grid = (shift+.5)*arrays.asarray([2./w,2./h])-1.
    result = torch.nn.functional.grid_sample(source,grid[None],padding_mode="border",align_corners=False)
    return result[0].permute(1,2,0).round().clamp(0,255).to(torch.uint8).cpu().numpy()


def apply(image,water,optical,lights,arrays,*,pane_shape=None):
    h,w = image.shape[:2]
    field,mask,normal,hit = water
    hh,ww = mask.shape
    field = cv2.resize(field,(w,h))
    field *= np.float32((w/ww,h/hh))
    field[:,:,0] += np.arange(w,dtype='f')
    field[:,:,1] += np.arange(h,dtype='f')[:,None]
    clear = _remap(image,field,arrays)
    glint = plate_optics._glints(normal,hit,lights,optical)
    light = cv2.resize(glint*mask[...,None],(w,h))
    local_z=normal[:,:,2]
    if pane_shape is not None:
        local_z=np.sum(normal*glass_water.pane_normals(mask.shape,pane_shape),axis=2)
    haze = cv2.resize(mask*(.24+np.minimum(.63,10.*(1.-local_z))),(w,h))
    soft = cv2.GaussianBlur(clear,(0,0),max(.48,1.8*w/ww))
    mixed = cv2.blendLinear(clear,soft,1.-haze,haze)
    return cv2.add(mixed,light,dtype=cv2.CV_8U)
