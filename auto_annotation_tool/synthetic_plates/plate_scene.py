"""Versioned physical layers in the existing procedural MZ pipeline.

Positions are millimetres. Material percentages are dimensionless model
controls. The optical layer never moves a physical annotation.
"""
import copy
from dataclasses import asdict, replace
import hashlib
import math

import cv2
import numpy as np

from .plate_mesh import plate_mesh, strap_meshes, deposits, _normalize
from ..training.plate_scene_profile import (VERSION, SCENE_PARAMETERS, OPTICAL_KEYS, formed_scene,
                                            physical_ink, optical_scene, supported, unified, scene_record)


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def _rng(seed, layer):
    # Stable substreams of the recipe seed. Changing a lamp must not rearrange ice.
    key = hashlib.sha256(f"{VERSION}:{seed}:{layer}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8],"big"))


def _blur(array, sigma):
    return cv2.GaussianBlur(array,(0,0),max(.15,float(sigma)))


def _noise(shape, seed, name, spacing, scale):
    h,w = shape
    raw = _rng(seed,name).random((max(2,round(h/spacing/scale)),max(2,round(w/spacing/scale))),dtype=np.float32)
    return np.clip(cv2.resize(raw,(w,h),interpolation=cv2.INTER_CUBIC),0,1)


def _sample(field, uv):
    h,w = field.shape[:2]
    return cv2.remap(field,uv[:,:,0]*w-.5,uv[:,:,1]*h-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def _mix(a,b,amount):
    return a+(b-a)*np.clip(amount,0,1)[...,None]


def _layer_normal(height, spacing):
    x = cv2.Sobel(height,cv2.CV_32F,1,0,scale=-.125/spacing)
    y = cv2.Sobel(height,cv2.CV_32F,0,1,scale=-.125/spacing)
    return _normalize(cv2.merge((x,y,np.ones_like(x))))


def _light(p, h, w):
    from ..training.dataset_augmentation import _active_relief_light_context
    c = _active_relief_light_context(p,h,w) or {}
    angle = math.radians(p.dark_relief_light_angle)
    lx,ly = c.get("x",math.cos(angle)),c.get("y",math.sin(angle))
    direction = _normalize(np.float32([lx,ly,max(.32,c.get("source_z",.85))]))
    halfway = _normalize(direction+np.float32([0,0,1]))
    energy = float(c.get("strength",0))
    tint = np.float32(c.get("color_bgr",(255,255,255)))/255
    return direction,halfway,(.42+.58*energy),tint


def _shadow(surface, direction, spacing):
    """Sample blockers above a ray to the source, with a small penumbra."""
    h,w=surface.shape
    x,y=direction[:2]/max(.1,float(direction[2]))
    shade=np.zeros_like(surface)
    for dz in (.5,1.,2.,3.,5.,8.,12.):
        shift=np.float32([[1,0,-x*dz/spacing],[0,1,-y*dz/spacing]])
        depth=cv2.warpAffine(surface,shift,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        np.maximum(shade,(depth-surface-dz)/2,out=shade)
    return _blur(np.clip(shade,0,1),.6/spacing)


def _capture_distance(p):
    # Keep the original framing of the rectified reference plane at Z=1.65.
    # Only off-plane points acquire extra parallax with a closer camera.
    return 3.5 * (p.scene_camera_z / 1.65) if physical_ink(p) else 3.5


def _raster(mesh, dimensions, shape, gpu, check=False, distance=3.5):
    if gpu is not None:
        return gpu.raster_mesh(mesh, dimensions, shape, check_faces=check, distance=distance)
    return mesh.raster(dimensions, shape, check_faces=check, distance=distance)


def _paint_plate(material, mesh, dimensions, p, scale, seed, glyphs, gpu=None, projection=None, formed=None):
    h,w=material.shape[:2]
    distance = _capture_distance(p)
    if projection and projection.get("mesh") is mesh and projection.get("distance") == distance:
        uv, z, normal, full = projection["layers"]
    else:
        uv, z, normal = _raster(mesh, dimensions, (h,w), gpu, check=True, distance=distance)
        # All glyphs use the same subpixel remap. Reuse OpenCV's fixed lookup
        # table for the linear interpolation instead of rebuilding it per glyph.
        xy, weights = cv2.convertMaps(uv[..., 0]*w-.5, uv[..., 1]*h-.5, cv2.CV_16SC2)
        full = [cv2.remap(mask, xy, weights, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE) for mask in glyphs]
        for mask in full:
            mask[~np.isfinite(z)] = 0
        if projection is not None:
            projection.update(mesh=mesh, distance=distance, layers=(uv,z,normal,full))
    if formed is not None:
        from .plate_relief import capture
        image,valid,st,maps,receipt = capture(formed,material,glyphs,p,scale,seed,uv,z,normal,gpu,distance)
        return image,full,valid,st,maps,receipt
    light,half,power,tint=_light(p,h//scale,w//scale)
    valid=np.isfinite(z)
    spacing=dimensions[0]/w
    surface=np.where(valid,z,0).astype("float32")
    ink=np.maximum.reduce(full).astype("float32")/255
    transmission=np.ones((h,w),np.float32)
    blocked=np.zeros((h,w),np.uint8)
    refracted=np.zeros((h,w),np.uint8)
    if optical_scene(p) and (p.wet_plate or p.plate_frost or p.plate_ice or p.wear or p.scratches or p.gloss):
        from .plate_optics import surface as coating, shade, emitters
        texture, field, attenuation, refraction = coating(
            material, p, seed, scale, np.maximum.reduce(glyphs).astype('f')/255)
        transmission -= _sample(attenuation, uv)
        refracted[_sample(refraction, uv) > 0] = 1
        data = _sample(field, uv)
        # Mesh uses +Y down. The light controls and the observer use +Y up.
        n = normal*np.float32([1,-1,1])
        n[..., :2] += data[..., :2]
        # Invert Mesh.project at the resolved depth. UV coordinates alone do
        # not give the 3D position on a bent, off-axis plate.
        height = surface/dimensions[0]
        factor = 1.-height/distance
        xx = (np.arange(w,dtype='f')+.5)/w-.5
        yy = (.5-(np.arange(h,dtype='f')+.5)/h)*(dimensions[1]/dimensions[0])
        position = np.dstack((xx*factor-.10*height, yy[:,None]*factor-.08*height, height))
        eye = np.float32([-.10*distance,-.08*distance,distance])-position
        color = shade(_sample(texture, uv)[..., ::-1].astype('f'), _normalize(n), position, eye,
                      data[...,2], emitters(p,(h//scale,w//scale)), p.night_light_strength,
                      p.gloss*.01, max(p.wet_plate,p.plate_ice,p.plate_frost)*.01,
                      direct=False)[..., ::-1].copy()
    else:
        original=_sample(material,uv).astype(np.float32)
        wear=np.zeros((h,w),np.float32)
        if p.wear:
            wear=np.clip((_noise((h,w),seed,"wear",8,scale)-.56)*3,0,1)*(.01*p.wear)
        if p.scratches:
            marks=np.zeros_like(wear)
            rng=_rng(seed,"scratches")
            for _ in range(round(1.3*p.scratches)):
                x,y=rng.uniform(0,w),rng.uniform(0,h)
                dx,dy=rng.uniform(-15,15)*scale,rng.uniform(-6,6)*scale
                cv2.line(marks,(int(x),int(y)),(int(x+dx),int(y+dy)),float(rng.uniform(.25,.95)),max(1,scale//2))
            wear=np.maximum(wear,_blur(marks,.23*scale))
        if p.wear or p.scratches:
            wear=_sample(wear,uv)
            original=_mix(original,np.float32([143,150,153]),wear*.72)
        wet=.01*p.wet_plate
        # The ink relief is a micro-height on the macro surface, not a second border.
        # The current scene already evaluated character relief on the material.
        # A wet film follows that relief but never shades the dry lettering twice.
        relief = .18 * p.dark_relief_strength
        fine = ink * (wet * relief if unified(p) else relief) - wear*.24
        if wet:
            fine+=wet*.19*_sample(_noise((h,w),seed,"water",3,scale),uv)
        micro=_layer_normal(fine,spacing) if wet or p.wear or p.scratches or (relief and not unified(p)) else np.float32([0,0,1])
        normal=_normalize(normal+micro-np.float32([0,0,1]))
        diffuse=np.clip(normal@light,0,1)
        glossy=np.clip(normal@half,0,1)
        reflection=power*(.006*p.gloss+wet)*(1.-wear)*(
            105.*glossy**36 + 32.*np.exp(-np.square((normal[:,:,0]-.24*light[0])/.075)))
        # Surface detail remains visible under direct lighting even with no wet film.
        shading=np.clip(1.+power*(diffuse-light[2])*.9-wet*.09,.3,1.45)
        color=original*shading[...,None]+reflection[...,None]*tint
    binding=np.zeros((h,w),np.uint8)
    parts=[]
    for part,obj in strap_meshes(mesh,dimensions,p):
        st,depth,n=_raster(obj, dimensions, (h,w), gpu, distance=distance)
        covered=np.isfinite(depth)&(depth>surface)&valid
        surface[covered]=depth[covered]
        binding[covered]=1
        face_normals = n[covered]
        spec=np.clip((face_normals[:,None,:]@half).ravel(),0,1)**24*power
        diffuse=np.clip((face_normals[:,None,:]@light).ravel(),0,1)
        if p.strap_material=="black":
            radiance=(10+17*diffuse+65*spec)[...,None]*tint
            color[covered]=radiance
            blocked[covered]=1
            transmission[covered]=0.
        else:
            thickness=np.maximum(.12,depth[covered]-z[covered])
            throughput=np.exp(-.32*thickness/np.maximum(.3,n[:,:,2][covered]))
            if optical_scene(p):
                # The band is a resolved foreground object. Only attenuate the
                # background rays, without bleeding neighbouring ink into it.
                transmitted = throughput[:,None]*color[covered]
            else:
                scatter=_blur(color,.56*scale)[covered]
                transmitted=throughput[:,None]*(color[covered]*.56+scatter*.44)
            radiant=(166+60*diffuse)[:,None]*(1.-throughput[:,None])
            color[covered]=transmitted+radiant+spec[:,None]*72*tint
            transmission[covered]*=throughput
        parts.append([part,len(obj.faces),int(covered.sum())])
    if p.mud_mm or p.plate_snow or p.slush or p.plate_frost or p.plate_ice:
        color=_deposits(color,mesh,dimensions,uv,surface,p,seed,scale,light,half,power,
                        transmission,blocked,refracted,gpu)
    shade=_shadow(surface,light,spacing)
    color*=1.-(.56*power)*shade[...,None]
    color[~valid]=0
    return (np.clip(color,0,255).astype(np.uint8),full,valid,uv,
            cv2.merge((blocked.astype("float32"),1.-transmission,refracted.astype("float32"))),
            dict(components=parts,shadow_sha256=_digest(shade),strap_sha256=_digest(binding),
                 front_depth_sha256=_digest(z),triangles=len(mesh.faces)))


def deposit_meshes(mesh,dimensions,p,shape,seed,scale):
    """Same seeded surface, mesh and optical thickness for both cameras."""
    for kind,amount,height,wetness in (
            ("mud",p.mud_cover/100 if p.mud_mm else 0,p.mud_mm,p.mud_water/100),
            ("snow",p.plate_snow/100,6.,0.),("slush",p.slush/100,4.,.78)):
        if not amount:
            continue
        coarse=_noise(shape,seed,kind,11,scale)
        fine=_noise(shape,seed,kind+" fine",1.3,scale)
        edge=np.linspace(0,1,shape[0],dtype=np.float32)[:,None]**5
        deposition=np.clip((.65*coarse+.35*fine+.27*edge-(1.-.84*amount))*4,0,1)
        field=height*_blur(deposition*(.3+.7*coarse),scale*.55)
        layer=deposits(mesh,dimensions,field)
        yield kind,layer,field,fine,wetness


def _deposits(color,mesh,dimensions,uv,surface,p,seed,scale,light,half,power,
              transmission,blocked,refracted,gpu):
    shape=surface.shape
    for kind, layer, field, fine, wetness in deposit_meshes(mesh,dimensions,p,shape,seed,scale):
        st,depth,n=_raster(layer, dimensions, shape, gpu, distance=_capture_distance(p))
        gain=_sample(field,st)
        hit=(depth>surface)&(gain>.001)
        surface[hit]=depth[hit]
        fresnel=np.clip(n@half,0,1)**27
        diffuse=.62+.38*np.clip(n@light,0,1)
        tone={"snow":(249,242,235),"slush":(157,171,174),"mud":(34,59,86)}[kind]
        grain=.68+.32*_sample(fine,st)
        optical=np.where(hit,1.-np.exp(-gain*(2.8 if kind=="mud" else 1.4)),0)
        coat=np.float32(tone)*(diffuse*grain*(1.-wetness*.21))[...,None]
        coat+=(fresnel*power*(9+189*wetness))[...,None]
        color=_mix(color,coat,optical)
        transmission*=1.-optical
        blocked[hit]=1
    if not optical_scene(p) and (p.plate_frost or p.plate_ice):
        color=_ice(color,p.plate_frost,p.plate_ice,scale,seed,"plate",uv,half,power,
                   transmission,refracted)
    return color

def _refract(color, height, index, blur, half, power, strength):
    """Thin-medium approximation in the coordinates of the current medium."""
    h,w=height.shape
    normals=_layer_normal(height,1.)
    y,x=np.indices((h,w),np.float32)
    displacement=(index-1.)*height*strength
    dx=displacement*normals[:,:,0]
    dy=displacement*normals[:,:,1]
    result=cv2.remap(_blur(color,blur),x+dx,y+dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    highlight=np.clip(normals@half,0,1)**43
    return result+((34.+power*164.)*highlight)[...,None],np.hypot(dx,dy)


def _ice(color,frost,ice,scale,seed,location,uv,half,power,transmission,refracted):
    shape=color.shape[:2]
    def noise(key,step):
        field=_noise(shape,seed,location+key,step,scale)
        return field if uv is None else _sample(field,uv)
    if ice:
        amount=ice*.01
        level=np.clip((noise(" ice",18)*.77+noise(" flow",4)*.23-1.+amount)*4.,0,1)
        height=_blur(level*(.5+noise(" thickness",7))*scale*3,scale*.46)
        frozen,offset=_refract(color,height,1.31,scale*(.24+.95*amount),half,power,2.)
        milky=noise(" air",1.3)*.52*amount
        color=_mix(color,_mix(frozen,228.,milky),level)
        transmission*=1.-level*milky
        refracted[(level>0)&(offset>0)]=1
    if frost:
        crystals=noise(" grains",.8)
        branches=np.abs(noise(" branches",6)-.5)
        coverage=np.clip((noise(" frost",19)+.13*crystals-.36*branches-1.+.01*frost)*4,0,1)
        halo=_blur(color,scale*1.1)
        opacity=coverage*(.18+.68*crystals)
        color=_mix(color,_mix(halo,250.,.55+.33*crystals),opacity)
        transmission*=1.-opacity
    return color


def camera(image, maps, p, seed, scale, *, lights=None):
    from ..training.plate_scene_profile import has_v8_effects
    flat_snow = p.camera_snow and not has_v8_effects(p)
    optical = optical_scene(p) and any(getattr(p,k) for k in OPTICAL_KEYS)
    debris = formed_scene(p) and (p.glass_insects or p.glass_dust)
    if not optical and not debris and not any((p.camera_drops,flat_snow,p.camera_frost,p.camera_ice)):
        return image, maps, None
    h,w=image.shape[:2]
    if lights is None and optical_scene(p):
        from .plate_optics import emitters
        lights = emitters(p,(h//scale,w//scale))
    _,half,power,_=_light(p,h//scale,w//scale)
    color=image.astype(np.float32)
    blocked,attenuation,refracted=cv2.split(maps)
    transmission=1.-attenuation
    before=transmission.copy()
    if p.camera_drops and optical_scene(p):
        from .plate_optics import drops
        color, mask, offset = drops(color, p, seed, scale, lights)
        transmission *= 1.-.07*mask
        refracted[(mask > 0) & offset] = 1.
    elif p.camera_drops:
        rng=_rng(seed,"lens")
        height=np.zeros((h,w),np.float32)
        for _ in range(round(1+p.camera_drops*1.6)):
            x,y=rng.uniform(0,w),rng.uniform(0,h)
            r=scale*rng.uniform(1.4,6.6)
            a=r*rng.uniform(.8,1.45)
            left,right=max(0,int(x-r)),min(w,math.ceil(x+r))
            top,bottom=max(0,int(y-a)),min(h,math.ceil(y+a))
            yy,xx=np.ogrid[top:bottom,left:right]
            cap=np.sqrt(np.clip(1.-((xx-x)/r)**2-((yy-y)/a)**2,0,1))*.83*r
            patch=height[top:bottom,left:right]
            np.maximum(patch,cap,out=patch)
        height=_blur(height,scale*.29)
        optics,offset=_refract(color,height,1.333,.37*scale,half,power,4.)
        mask=np.clip(height/scale,0,1)
        color=_mix(color,optics,.89*mask)
        transmission*=1.-.14*mask
        refracted[(mask>0)&(offset>0)]=1
    if flat_snow:
        flakes=_noise((h,w),seed,"flakes",2.4,scale)
        mask=_blur(np.clip((flakes-1.+p.camera_snow*.006)*9.,0,1),.82*scale)
        color=_mix(color,244.,mask)
        transmission*=1.-mask
        blocked[mask>0]=1.
    color=_ice(color,p.camera_frost,p.camera_ice,scale,seed,"camera",None,half,power,
               transmission,refracted)
    if debris:
        from .plate_relief import on_glass
        color, opacity, body = on_glass(color,p,seed,scale)
        blocked[(body>.5)&(opacity>.91)] = 1.
        transmission *= 1.-opacity
    out = np.clip(color,0,255).astype(np.uint8)
    if optical:
        from .plate_optics import lens
        out = lens(out, p, lights, scale)
        if p.prism:
            # Existing conservative rule: displaced chromatic support is
            # uncertain. Do not silently relax the generator's QC policy.
            dx = np.abs(np.arange(w)-(w-1)*.5)
            dy = np.abs(np.arange(h)-(h-1)*.5)
            # INTER_LINEAR uses 1/32-pixel phases. Flag actual displacement,
            # not the chief ray at the centre of an odd-sized sensor.
            shift = .00012*p.prism
            refracted[np.maximum(dx,dy[:,None])*(shift/(1.-.84*shift)) >= 1./64.] = 1.
    return out, cv2.merge((blocked,1.-transmission,refracted)), _digest(before-transmission)



def _material_needed(p):
    # Only skip a pass if none of its contributing layers can write pixels.
    return p.blur_enabled or p.dirt_flow_points or any(getattr(p, key) > 0 for key in (
        "night_strength", "night_light_strength", "night_bloom_strength", "night_iso_noise_strength",
        "overexposure_strength", "noise_strength", "rain_strength", "dark_relief_strength",
        "plate_reflect_gradient_strength", "traffic_headlight_strength", "traffic_headlight_2_strength",
        "traffic_headlight_3_strength", "overhang_shadow_strength", "blur_strength", "flare_strength"))


def _scene_key(base, p, seed, backend, debug):
    # The cache belongs to one source. Check mutable working pixels and masks,
    # too, so changing a layer in place cannot reuse a stale projection.
    from .grammar import canonical_hash
    inputs = [base.image, *base.masks]
    if base.working_image is not None:
        inputs.extend((base.working_image, *(base.working_masks or [])))
    return (p.scene_version, int(seed), canonical_hash(base.reference),
            tuple(_digest(a) for a in inputs), canonical_hash(asdict(p)),
            canonical_hash(getattr(backend, "description", {})), debug)


def _final_colour(image, profile):
    """Apply the exact float32 tone curve once to the possible byte values."""
    from ..training.dataset_augmentation import _apply_direct_image_tuning
    saturation = profile.saturation_limit
    if saturation > 1.001:
        return _apply_direct_image_tuning(image, profile)
    values = np.arange(256, dtype=np.uint8)
    curve = _apply_direct_image_tuning(values, replace(profile, saturation_limit=1.))
    tuned = cv2.LUT(image, curve)
    if abs(saturation - 1.) <= .001:
        return tuned
    # Match the historic order of rounding. A single addWeighted would
    # round to nearest whereas the reference truncates each mixed channel.
    levels = values.astype(np.float32)
    mix = np.clip(levels[:, None] * (1. - saturation) + levels * saturation, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(tuned, cv2.COLOR_BGR2GRAY).astype(np.uint16)
    index = (gray << 8)[:, :, None] + tuned
    return mix.ravel()[index]


def render_scene(base, p, seed, requested, sampling, backend, cancel, include_debug):
    from ..training import dataset_augmentation as engine
    from .render import _reduce_image, Sample
    if not unified(p):
        return _render(base, p, seed, requested, sampling, backend, cancel, include_debug)
    neutral = replace(p, brightness_limit=0., contrast_limit=0., saturation_limit=1.)
    with engine._PREVIEW_RENDER_LOCK:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Przerwano przygotowanie bieżącej tablicy.")
        if backend is not None and backend.kind == "gpu":
            backend._check()
        cache = base.scene_cache
        key = _scene_key(base, neutral, seed, backend, include_debug) if include_debug else None
        hit = key is not None and cache.get("key") == key
        if hit:
            result = cache["value"]
        else:
            # Geometry is independent of illumination. Reuse it only for the
            # same exact input layers, backend, dimensions and immutable mesh.
            projection = cache.get("projection") if key and cache.get("source") == (key[2], key[3], key[5]) else None
            cache.clear()
            if key and base.working_image is not None and base.working_image.nbytes <= 1024**2:
                cache.update(projection=projection or {}, source=(key[2], key[3], key[5]))
            result = _render(base, neutral, seed, requested, sampling, backend, cancel, include_debug)
            if key is not None and result.working_image.nbytes <= 4 * 1024**2:
                cache.update(key=key, value=result)
        # A fresh receipt and independent masks prevent QC or Tk state from
        # mutating the cached pre-colour sample.
        ref = copy.deepcopy(result.reference)
        if requested.get("v9_surface"):
            # The frozen input uses a tuple, its JSON representation a list.
            requested = dict(requested, v9_surface=list(requested["v9_surface"]))
        if p.material_version != p.scene_version:
            ref["scene"]["material_version"] = p.material_version
        ref["sampled_effects_delta"] = {k:v for k,v in scene_record(p).items() if v != requested.get(k)}
        ref["sampling_receipt"] = sampling
        pixels, working = result.image, result.working_image
        if p.brightness_limit or p.contrast_limit or p.saturation_limit != 1.:
            working = _final_colour(working, p)
            size = tuple(ref["geometry"]["output_size"])
            pixels = _reduce_image(working, size, ref["rasterization"]["downsample"])
            if p.detail_scale < 1:
                pixels,ref["geometry"]["raster_detail"] = engine._apply_mz_detail_loss(pixels,p.detail_scale)
        if include_debug:
            return Sample(pixels.copy(), [m.copy() for m in result.masks], ref, base.raw_image,
                          working.copy() if working is result.working_image else working,
                          debug=copy.deepcopy(result.debug),plate_extent=result.plate_extent,
                          visibility={k:v.copy() for k,v in result.visibility.items()})
        return replace(result, image=pixels, working_image=working, reference=ref)


def _render(base, p, seed, requested, sampling, backend, cancel, include_debug):
    from .render import (Sample, _check_sampling_memory, _mask_references, _reduce_image,
                         render_quality, yolo_box)
    from ..training import dataset_augmentation as engine
    from ..training.resource_monitor import sample_system_memory
    dim=tuple(base.reference["physical_size_mm"])
    h,w=base.image.shape[:2]
    q=render_quality(base.reference["rasterization"])
    scale=q["supersampling"]
    source=base.working_image if scale>1 else base.image
    glyphs=base.working_masks if scale>1 else base.masks
    if source is None or glyphs is None:
        raise ValueError("Brak pełnego rastra lub masek źródłowych.")
    objects=[engine.YoloObject(g["class_id"],yolo_box(g["bbox"],(w,h)),[]) for g in base.reference["glyphs"]]
    optics = backend if backend and backend.kind=="gpu" and p.rain_strength>.001 and p.rain_lens_strength>.001 else None
    with engine._PREVIEW_RENDER_LOCK, engine.procedural_lighting(physical_ink(p)):
        engine._seed_transform(None,seed)
        plan=engine._apply_annotated_geometry(base.image,objects,replace(p,detail_scale=1.),seed,
             source_item=dict(plate_layout_gt=base.reference["plate_layout_gt"],origin="SYNTH_GENERATED"))
        geom=plan["geometry"]
        size=tuple(geom["output_size"])
        _check_sampling_memory((w,h),size,scale,len(glyphs))
        required=96*1024**2+max(w*h,math.prod(size))*scale*scale*220
        available=sample_system_memory().get("ram_available_mib")
        if available is not None and required>available*1024**2*.65:
            raise MemoryError(f"Za mało wolnego RAM na scenę przestrzenną. Potrzeba około {math.ceil(required/1024**2)} MiB z rezerwą. Wolne {available:.0f} MiB. Zwolnij RAM.")
        mesh=plate_mesh(dim,p,seed=seed)
        current = unified(p)
        model = None
        if formed_scene(p):
            # V6 lights the intrinsic albedo on the actual mesh. The old
            # photograph pass would darken it before the lamps reach it.
            from .plate_relief import formed
            store = base.scene_cache.get("projection",{}) if include_debug else {}
            model = formed(base,p,seed,store)
            mesh = model.sheet
            material = source
            debug = {"contour_source_image":source} if include_debug else {}
            optics = None
        elif current and not _material_needed(p) and include_debug is not True:
            material, debug = source, {"contour_source_image":source} if include_debug else {}
        else:
            material_profile = p
            if current:
                material_profile = engine.AugmentationProfile(**{
                    k:getattr(p,k) for k in engine.AugmentationProfile.__dataclass_fields__})
            coverage = None
            if current and (p.dark_relief_strength or p.rain_edge_mist_strength or engine._has_active_traffic_headlight(p)):
                # Source coverage is independent of every light and of the
                # observer. Only the archived v3 had an adjustable exponent.
                projection = base.scene_cache.get("projection") if include_debug else None
                coverage = projection.get("ink") if projection is not None else None
                if coverage is None:
                    coverage = np.maximum.reduce(glyphs).astype(np.float32)/255
                    if not physical_ink(p):
                        sensitivity = engine._contour_detection_sensitivity(p)
                        np.power(coverage, 2.**(.55-sensitivity), out=coverage)
                    elif projection is not None:
                        projection["ink"] = coverage
            result=engine._render_mz_material_phases(
                source,material_profile,seed,scale,cancel=cancel,include_debug=include_debug,
                optics=optics,final_color=current,glyph_coverage=coverage)
            material,debug=result if include_debug else (result,{})
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Przerwano przygotowanie bieżącej tablicy.")
        # Native HQ 8x can exceed the existing 96 MiB GPU pool with float MRT.
        # Choose the geometry stage up front, never retry a failed GL operation on CPU.
        gpu = backend if current and backend and backend.kind=="gpu" and scale <= 4 else None
        flat = current and not p.active() and not (model and (p.night_strength or p.night_light_strength
            or p.night_bloom_strength or p.night_iso_noise_strength or p.blur_strength or p.noise_strength
            or engine._has_active_traffic_headlight(p)))
        if flat:
            image, masks, st = material, glyphs, None
            maps = np.zeros((size[1],size[0],3),np.float32)
            valid = None
            receipt = dict(components=[],triangles=len(mesh.faces),flat=True)
        else:
            image,masks,valid,st,maps,receipt=_paint_plate(material,mesh,dim,p,scale,seed,glyphs,gpu,
                base.scene_cache.get('projection') if current and include_debug else None, formed=model)
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Przerwano przygotowanie bieżącej tablicy.")
        high=tuple(v*scale for v in size)
        unchanged_frame = (current and size == (w,h) and np.array_equal(geom["matrix"], np.eye(3))
                           and not geom.get("deferred_curve_strength"))
        def warp(field, border=0):
            if unchanged_frame:
                return field
            return engine._warp_mz_raster(field,geom,high,source_sample_scale=scale,
                                           center_aligned=True,border_value=border)
        if not flat:image[~valid]=geom["border_color_bgr"]
        warped=warp(image,tuple(geom["border_color_bgr"]))
        exposure = None
        if model is not None and p.motion_kmh:
            from .plate_exposure import projected_motion
            exposure = projected_motion(p,dim,(w,h),geom["matrix"],scale)
            warped = exposure.integrate(warped,geom["border_color_bgr"])
            receipt["exposure"] = dict(speed_kmh=p.motion_kmh, duration_ms=p.motion_ms,
                direction_deg=p.motion_direction, distance_mm=p.motion_kmh*p.motion_ms/3.6,
                delta_pixels=[float(v)/scale for v in exposure.delta], support="swept")
        if flat:
            working, screen = warped, None
        else:
            lights = None
            if model is not None:
                from .plate_optics import emitters
                lights = model.lighting(p,emitters(p,(h,w),include_disabled=True),seed)
            maps = warp(maps)
            if exposure is not None:
                maps = exposure.support(maps)
            if model is not None:
                from . import plate_air
                if plate_air.enabled(p):
                    air = plate_air.transport(p,seed,dim[1]/dim[0],high,lights,geometry=geom)
                    warped,transmission = plate_air.apply(warped,air)
                    maps[...,1] = 1.-(1.-maps[...,1])*transmission
                    receipt["air"] = dict(transmission_min=float(transmission.min()),
                                          transmission_mean=float(transmission.mean()),
                                          transmission_max=float(transmission.max()),
                                          transmission_sha256=_digest(transmission))
                    from ..training.plate_scene_profile import has_v8_effects
                    if has_v8_effects(p):
                        direction,strength = plate_air.wind(p)
                        receipt["air"].update(wind_angle_deg=direction,wind_strength=strength)
                        from . import precipitation
                        if precipitation.active(p):
                            items = precipitation.projected(p,seed,dim,high,lights,geometry=geom)
                            from .lamp_housing import physical
                            warped = precipitation.composite(warped,items,maps,physical=physical(p))
                            receipt["air"].update(rain_count=int((items[:,7]==0).sum()),
                                snow_count=int((items[:,7]==1).sum()),shutter_ms=p.motion_ms,
                                particle_sha256=_digest(items))
            working,maps,screen=camera(warped,maps,p,seed,scale,lights=lights)
            if model is not None:
                from .plate_relief import sensor
                working = sensor(working,p,seed,scale)
        identity = flat and unchanged_frame
        if identity:
            # The backend already produced the final mask/raster reduction.
            # Do not introduce a second reduction's rounding into a neutral view.
            cm = [m.copy() for m in base.masks]
        else:
            def swept(mask):
                projected = warp(mask)
                return exposure.support(projected) if exposure is not None else projected
            cm=[_reduce_image(swept(m),size,"area") for m in masks]
        pixels = base.image.copy() if identity and np.array_equal(source, working) else _reduce_image(working,size,q["downsample"])
        if p.detail_scale<1:
            pixels,geom["raster_detail"]=engine._apply_mz_detail_loss(pixels,p.detail_scale)
        if include_debug:
            if "contour_source_image" in debug:
                debug["contour_source_image"]=_reduce_image(debug["contour_source_image"],(w,h),"area")
            if debug.get("rain_edge_debug_mask") is not None:
                edge = debug["rain_edge_debug_mask"]
                debug["rain_edge_debug_mask"]=_reduce_image(warp(edge if flat else _sample(edge,st)),size,"area")
            if identity:
                debug["surface_coverage"] = np.ones((h,w),np.float32)
            else:
                coverage = np.ones(source.shape[:2],np.float32) if flat else valid.astype(np.float32)
                debug["surface_coverage"]=_reduce_image(swept(coverage),size,"area")
            # Only a few section polylines go to Tk. Never send the HQ mesh.
            debug["scene_tracks"] = _wire(mesh, dim, p, geom)
            debug["scene_receipt"] = receipt
    if not flat:
        maps=_reduce_image(maps,size,"area")
    visibility={name:np.ascontiguousarray(field) for name,field in zip(
        ("opaque","attenuation","refraction"),cv2.split(maps))}
    if model is not None:
        if p.plate_seal:
            from .plate_seal import MODEL
            receipt['plate_seal']=dict(model=MODEL,serial=model.seal_serial,placed=model.seal_rect is not None,
                                      rectangle_uv=list(map(float,model.seal_rect)) if model.seal_rect else None)
        from ..training.plate_scene_profile import has_format_lighting, lamp_layout
        if has_format_lighting(p):
            receipt["lighting"] = dict(layout=lamp_layout(p,model.geometry_id),
                                       selection=p.lamp_layout, double_layout=p.double_layout)
            from .lamp_housing import physical
            if physical(p):
                receipt['lighting'].update(model='housing_v1',lamps=[dict(
                    housing=getattr(p,f'lamp{i}_housing'),dirt=getattr(p,f'lamp{i}_dirt'),
                    damage=getattr(p,f'lamp{i}_damage')) for i in (1,2)],particle_optics='water_cap_v1')
    receipt.update(version=p.scene_version,camera_mask_sha256=screen,
                   layers={k:_digest(v) for k,v in visibility.items()},
                   parameters={s.key:getattr(p,s.key) for s in SCENE_PARAMETERS
                               if supported(s.key,p.scene_version)},strap_material=p.strap_material,
                   optical_labels="physical pre-refraction support; uncertain overlaps rejected",
                   projection="indexed triangles, local uv, z-buffer and residual camera homography")
    # These are physical plate corners. Full glyph boxes come from the mask
    # rasters and never from interpolation of this four-point polygon.
    points=mesh.project(dim,_capture_distance(p))[...,:2]
    corners=points[[0,0,-1,-1],[0,-1,-1,0]]*[w-1,h-1]
    rim=np.concatenate((points[0],points[-1],points[:,0],points[:,-1]))*[w-1,h-1]
    projected=engine._map_mz_geometry_points(rim,geom)
    extent=tuple(tuple(v) for v in (projected.min(axis=0),projected.max(axis=0)))
    geom["scene_version"]=p.scene_version
    if physical_ink(p):
        geom["capture_distance_plate_widths"] = _capture_distance(p)
    ref=copy.deepcopy(base.reference)
    ref.update(origin="AUG_SYNTH",effect_seed=int(seed),geometry=geom,scene=receipt,
               sampled_effects_delta={k:v for k,v in asdict(p).items() if v!=requested[k]},
               sampled_effects_base="procedural_manifest.config.effects",sampling_receipt=sampling,
               effect_stage=p.scene_version,plate_quad=engine._map_mz_geometry_points(corners,geom).tolist())
    ref["effect_execution"]=dict(material="CPU + OpenGL (optyka kropli)" if optics else "CPU/OpenCV",
                                 geometry=("CPU · płaska powierzchnia" if flat else
                                    "OpenGL · siatka 3D i bufor głębokości" if gpu else
                                    "CPU · siatka 3D i bufor głębokości" + (" (limit VRAM HQ)" if current and backend and backend.kind == "gpu" and scale > 4 else "")),
                                 reduction=q["downsample"],detail="MZ")
    ref["rasterization"].update(working_size=list(high),output_size=list(size),
        effect_evaluations=scale**2,pipeline=["native_material_phases",p.scene_version,"projection",
                                              "camera_medium","final_downsample","native_detail_degradation"])
    if current:
        ref["rasterization"]["pipeline"].insert(-2,"final_color")
        if model is not None:
            stages = ref["rasterization"]["pipeline"]
            stages[0] = "indexed_ink_materials"
            if exposure is not None:
                stages.insert(stages.index("camera_medium"), "global_shutter_motion")
            if "air" in receipt:
                stages.insert(stages.index("camera_medium"), "participating_medium")
        if flat:
            ref["scene"]["projection"] = "flat indexed surface, identity local UV, residual camera homography"
    if not identity:
        _mask_references(ref,cm)
    if working is source:
        working = source.copy()
    return Sample(pixels,cm,ref,base.raw_image,working,debug=debug,visibility=visibility,plate_extent=extent)

def _wire(mesh, dim, profile, geometry):
    from ..training.dataset_augmentation import _map_mz_geometry_points
    w,h = geometry["input_size"]
    ow,oh = geometry["output_size"]
    def section(points):
        plane = points[:,:2]/dim+.5
        xy = _map_mz_geometry_points(plane*[w,h],geometry)/[ow,oh]
        return np.column_stack((xy,points[:,2]/dim[0])).tolist()
    grid = mesh.positions
    lines = [section(grid[i]) for i in np.linspace(0,len(grid)-1,7,dtype=int)]
    lines.extend(section(grid[:,i]) for i in np.linspace(0,grid.shape[1]-1,13,dtype=int))
    straps = []
    for _,obj in strap_meshes(mesh,dim,profile):
        for i in (0,3,-1):
            straps.append(section(obj.positions[:,i]))
    return dict(plate=lines, straps=straps)
