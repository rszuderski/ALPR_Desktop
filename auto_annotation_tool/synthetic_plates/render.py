"""Raster and references from the same shapes; native MZ preparation/effects."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
import hashlib
import cv2
import numpy as np

from .grammar import ALPHABET, ASSETS, catalog, validate, canonical_hash
from .profiles import DEFAULT_GEOMETRY,geometry_spec,geometry_families,geometry_catalog,glyph_set,glyph_version,small_assets
from .eu_symbol import VERSION as EU_VERSION,paint_symbol,coverage_mask,blend,recipe as eu_recipe

RENDERER_VERSION="pl_procedural_ss_v2"
QC_VERSION="synthetic_mz_conservative_v1"
GEOMETRY_VERSION="synthetic_mz_geometry_v2"
SUPERSAMPLING=(1,2,4,8)


def render_quality(value=None):
    value=dict(value or {})
    scale=value.get("supersampling",4)
    if type(scale) is not int or scale not in SUPERSAMPLING:
        raise ValueError("Jakość renderowania: wybierz 1×, 2×, 4× lub 8×.")
    method=value.get("downsample","area")
    if method not in ("area","lanczos"):
        raise ValueError("Nieznany filtr końcowego próbkowania.")
    return dict(supersampling=scale,downsample=method)


def _reduce_image(image,size,method):
    if image.shape[1::-1]==tuple(size):return image.copy()
    return cv2.resize(image,tuple(size),interpolation=cv2.INTER_AREA if method=="area" else cv2.INTER_LANCZOS4)


def _check_sampling_memory(input_size,output_size,scale,mask_count):
    iw,ih=input_size;ow,oh=output_size
    work_in=iw*ih*scale*scale;work_out=ow*oh*scale*scale
    # Material effects are evaluated one native-sized phase at a time; the
    # high-resolution allocation is for RGB, independent masks and warp tiles.
    required=work_in*(6+mask_count)+work_out*8+iw*ih*360+64*1024**2
    if max(work_in,work_out)>8_388_608 or max(ow,oh)*scale>=32767:
        raise ValueError("Za duży raster roboczy. Zmniejsz supersampling lub obszar efektu.")
    from ..training.resource_monitor import sample_system_memory
    available=sample_system_memory().get("ram_available_mib")
    if available is not None and required>available*1024**2*.65:
        raise MemoryError(f"Za mało wolnego RAM: potrzeba około {math.ceil(required/1024**2)} MiB z rezerwą. Wolne {available:.0f} MiB. Zwolnij RAM.")


@lru_cache(maxsize=1)
def assets():
    return json.loads((ASSETS/catalog()["glyph_asset"]).read_text("utf-8"))


def _shapes(mask, contours, scale, xy=(0,0), value=255):
    points=[np.rint((np.asarray(c)+xy)*scale).astype(np.int32) for c in contours]
    cv2.fillPoly(mask,points,value,lineType=cv2.LINE_8)  # all rings, even-odd


def tight_box(mask):
    # Include every nonzero coverage pixel, including the antialiased edge.
    y,x=np.where(mask>0)
    if not len(x):raise ValueError("Znak zniknął z obrazu. Próbka nie zostanie zapisana.")
    return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]


def yolo_box(box,size):
    x1,y1,x2,y2=box;w,h=size
    return [(x1+x2)/2/w,(y1+y2)/2/h,(x2-x1)/w,(y2-y1)/h]


@dataclass
class Sample:
    image: np.ndarray
    masks: list
    reference: dict
    raw_image: np.ndarray | None = None
    working_image: np.ndarray | None = None
    working_masks: list | None = None
    debug: dict | None = None
    visibility: dict | None = None
    # Owned by this one exact base/snapshot. No cache in serialized provenance.
    scene_cache: dict = field(default_factory=dict, repr=False, compare=False)
    # Projected perimeter of a deformed sheet, before camera-space effects.
    plate_extent: tuple | None = None


def _render_clean_diagnostic(text,category,*,seed=0,eu_symbol_version=EU_VERSION,reference_only=False):
    number=validate(text,category)
    profile=catalog()["profiles"][category]
    family=next(f for f in profile["families"] if f["id"]==number.family)
    scale=4;w,h=[int(v*scale) for v in profile["size_mm"]]
    raw=None
    if not reference_only:
        raw=np.full((h,w,3),profile["background_rgb"][::-1],np.uint8)
        # Rounded substrate and inset outline; no seals or serial/security marks.
        substrate=np.zeros((h,w),np.uint8)
        r=int(profile["corner_radius_mm"]*scale)
        cv2.rectangle(substrate,(r,0),(w-r-1,h-1),255,-1)
        cv2.rectangle(substrate,(0,r),(w-1,h-r-1),255,-1)
        for x,y in ((r,r),(w-r-1,r),(w-r-1,h-r-1),(r,h-r-1)):
            cv2.circle(substrate,(x,y),r,255,-1)
        raw[substrate==0]=0
        i=int(profile["border_inset_mm"]*scale)
        cv2.rectangle(raw,(i,i),(w-i-1,h-i-1),profile["ink_rgb"][::-1],int(scale*profile["border_width_mm"]))
        def paint_decoration(contours,color,*,millimetres=True,offset=(0,0),coverage=False):
            points=[(np.asarray(c,dtype=float)+offset)*scale for c in contours]
            if coverage:blend(raw,coverage_mask(points,(h,w)),color)
            else:
                mask=np.zeros((h,w),np.uint8)
                cv2.fillPoly(mask,[np.rint(p).astype(np.int32) for p in points],255)
                raw[mask>0]=color
        paint_symbol(paint_decoration,DEFAULT_GEOMETRY,eu_symbol_version)
    layout=family["layout"];x=float(layout["first_x"]);masks=[];glyph_refs=[]
    all_text=number.prefix+number.suffix
    for index,ch in enumerate(all_text):
        glyph=assets()["glyphs"][ch]
        offset=(glyph["advance_mm"]-glyph["ink_width_mm"])/2
        contours=[(np.asarray(c)+[x+offset,profile["glyph_top_mm"]])*scale for c in glyph["contours"]]
        if reference_only:
            points=np.rint(np.concatenate(contours)).astype(int)
            raw_box=[*points.min(0).tolist(),*(points.max(0)+1).tolist()]
        else:
            mask=np.zeros((h,w),np.uint8)
            _shapes(mask,glyph["contours"],scale,(x+offset,profile["glyph_top_mm"]))
            raw[mask>0]=profile["ink_rgb"][::-1]
            masks.append(mask);raw_box=tight_box(mask)
        glyph_refs.append(dict(index=index,character=ch,class_id=ALPHABET.index(ch),
            glyph_asset=ch,position_mm=[x+offset,profile["glyph_top_mm"]],raw_bbox=raw_box))
        x+=glyph["advance_mm"]
        if index==len(number.prefix)-1:x+=layout["separator"]
        elif index<len(number.prefix)-1:x+=layout["prefix_gap"]
        elif index<len(all_text)-1:x+=layout["suffix_gap"]
    if category=="historic" and not reference_only:
        car=assets()["historic_car"];m=np.zeros((h,w),np.uint8)
        _shapes(m,car["contours"],scale,(x+24,32.5))
        if x+24+92>520:raise ValueError("Symbol zabytku wychodzi poza profil.")
        raw[m>0]=profile["ink_rgb"][::-1]
    quad=[[0,0],[w-1,0],[w-1,h-1],[0,h-1]]
    from ..rectification.plate_rectifier import PlateRectifier
    prep=PlateRectifier.mz_geometry(quad,(w,h),layout_gt="single_row")
    prep["layout_source"]="procedural_profile"
    matrix=np.asarray(prep["source_to_crop"]);size=tuple(prep["output_size"])
    crop=np.empty((size[1],size[0],3),np.uint8) if reference_only else cv2.warpPerspective(raw,matrix,size,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    cm=[] if reference_only else [cv2.warpPerspective(m,matrix,size,flags=cv2.INTER_LINEAR) for m in masks]
    ref=dict(text=text,category=category,grammar_family=number.family,prefix=number.prefix,
        profile_version=number.profile_version,renderer_version=RENDERER_VERSION,glyph_version=assets()["version"],
        reference_kind="synthetic_reference",plate_layout_gt="single_row",seed=int(seed),
        raw_size=[w,h],raw_quad_tl_tr_br_bl=quad,plate_quad=[[0,0],[255,0],[255,63],[0,63]],
        glyphs=glyph_refs,image_preparation=prep,origin="SYNTH_GENERATED",
        optical_scope="digital appearance model, no physical camera calibration",
        eu_symbol=eu_recipe(eu_symbol_version),
        source_recipe=dict(text=text,category=category,seed=int(seed),profile_version=number.profile_version,
                           renderer_version=RENDERER_VERSION,glyph_version=assets()["version"],eu_symbol=eu_recipe(eu_symbol_version)))
    for g,m in zip(glyph_refs,cm):g.update(bbox=tight_box(m),mask_sha256=hashlib.sha256(m.tobytes()).hexdigest(),
                                         mask_hash_encoding="uint8_c_order")
    return Sample(crop,cm,ref,raw)


def _vector_working_raster(sample,scale,*,raw=False,rim_only=False):
    """Draw the original contours directly through the native MZ matrix.

    No resized low-resolution raster is used as input. Fixed-point coordinates
    retain 1/256 of a working pixel; positive area reduction supplies coverage.
    """
    ref=sample.reference;profile=ref.get('physical_profile') or catalog()["profiles"][ref["category"]]
    glyphs=glyph_set(ref.get('geometry_id',DEFAULT_GEOMETRY),assets())
    fw,fh=ref["image_preparation"]["output_size"]
    w,h=ref["raw_size"]
    if raw and w*h*scale*scale>8_388_608:raise ValueError('Za duży fizyczny raster diagnostyczny.')
    image=np.zeros((h*scale,w*scale,3) if raw else (fh*scale,fw*scale,3),np.uint8)
    lift=np.array([[scale,0,(scale-1)/2],[0,scale,(scale-1)/2],[0,0,1.]],dtype=float)
    matrix=lift if raw else lift @ np.asarray(ref["image_preparation"]["source_to_crop"])
    def paint(contours,color=None,*,millimetres=False,offset=(0,0),coverage=False):
        mask=np.zeros(image.shape[:2],np.uint8)
        paths=[];floating=[]
        for contour in contours:
            pts=np.asarray(contour,dtype=float)+offset
            if millimetres:pts=pts*4
            q=np.column_stack((pts,np.ones(len(pts)))) @ matrix.T
            points=q[:,:2]/q[:,2,None]
            floating.append(points)
            paths.append(np.rint(points*256).astype(np.int32))
        if coverage:
            mask=coverage_mask(floating,image.shape[:2])
            if color is not None:blend(image,mask,color)
        else:
            cv2.fillPoly(mask,paths,255,lineType=cv2.LINE_8,shift=8)
            if color is not None:image[mask>0]=color
        return mask
    if rim_only:
        # Repaint only the blank margin, before shadow, wear and deposits.
        # The EU field overlaps the old outline and keeps its native coverage.
        from .plate_mesh import edge_distance, rim_coverage, RIM_SPAN
        rows,cols = image.shape[:2]
        y,x = np.ogrid[:rows,:cols]
        dims = ref['physical_size_mm']
        edge = edge_distance((x.astype('f')+.5)/cols,(y.astype('f')+.5)/rows,dims)
        pixel = max(dims[0]/cols,dims[1]/rows)
        crown = rim_coverage(edge,pixel)
        image[:] = profile['background_rgb'][::-1]
        blend(image,np.rint(crown*255).astype('uint8'),profile['ink_rgb'][::-1])
        image[edge<0.] = 0
        paint_symbol(paint,ref.get('geometry_id',DEFAULT_GEOMETRY),ref.get('eu_symbol',{}).get('version',EU_VERSION))
        margin = edge < RIM_SPAN+profile['border_width_mm']+pixel
        return margin,image[margin],crown[margin]
    return image,_paint_vector_scene(sample,paint)


def _paint_vector_scene(sample,paint):
    """One vector scene for CPU, GPU and viewport. Paint receives original paths."""
    ref=sample.reference;profile=ref.get('physical_profile') or catalog()["profiles"][ref["category"]]
    glyphs=glyph_set(ref.get('geometry_id',DEFAULT_GEOMETRY),assets())
    w,h=ref["raw_size"]
    r=profile["corner_radius_mm"]*4
    outline=[]
    for (cx,cy),a0 in zip(((r,r),(w-r-1,r),(w-r-1,h-r-1),(r,h-r-1)),(180,270,0,90)):
        for angle in np.linspace(a0,a0+90,46):
            a=math.radians(angle);outline.append([cx+r*math.cos(a),cy+r*math.sin(a)])
    paint([outline],profile["background_rgb"][::-1])
    i=profile["border_inset_mm"]*4;t=profile["border_width_mm"]*4/2
    def rect(x1,y1,x2,y2):return [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
    paint([rect(i-t,i-t,w-i-1+t,h-i-1+t),rect(i+t,i+t,w-i-1-t,h-i-1-t)],profile["ink_rgb"][::-1])
    paint_symbol(paint,ref.get('geometry_id',DEFAULT_GEOMETRY),ref.get('eu_symbol',{}).get('version',EU_VERSION))
    masks=[]
    for g in ref["glyphs"]:
        masks.append(paint(glyphs[g["character"]]["contours"],profile["ink_rgb"][::-1],
                           millimetres=True,offset=g["position_mm"]))
    if ref.get('historic_symbol'):
        sym=ref['historic_symbol'];source=assets()['historic_car'] if sym['kind']=='car' else small_assets()['historic_motorcycle']
        factor=np.array(sym['size_mm'])/np.array(source['size_mm'])
        paths=[(np.asarray(c)*factor).tolist() for c in source['contours']]
        paint(paths,profile['ink_rgb'][::-1],millimetres=True,offset=sym['position_mm'])
    elif ref["category"]=="historic" and ref.get('geometry_id',DEFAULT_GEOMETRY)==DEFAULT_GEOMETRY:
        last=ref["glyphs"][-1];glyph=glyphs[last["character"]]
        end=last["position_mm"][0]-(glyph["advance_mm"]-glyph["ink_width_mm"])/2+glyph["advance_mm"]
        paint(assets()["historic_car"]["contours"],profile["ink_rgb"][::-1],millimetres=True,offset=(end+24,32.5))
    return masks


def _render_profile_diagnostic(text,category,seed,geometry,eu_symbol_version=EU_VERSION,reference_only=False):
    """The same vector scene and native rectifier, with a dimensional layout."""
    number=validate(text,category,geometry=geometry)
    spec=geometry_spec(geometry,category)
    family=next(f for f in geometry_families(geometry,category) if f['id']==number.family)
    profile=dict(spec,background_rgb=catalog()['profiles'][category]['background_rgb'],
                 ink_rgb=catalog()['profiles'][category]['ink_rgb'])
    glyphs=glyph_set(geometry,assets());gw,gh=[round(v*4) for v in spec['size_mm']]
    quad=[[0,0],[gw-1,0],[gw-1,gh-1],[0,gh-1]]
    from ..rectification.plate_rectifier import PlateRectifier
    layout='two_row' if spec['rows']==2 else 'single_row'
    prep=PlateRectifier.mz_geometry(quad,(gw,gh),layout_gt=layout);prep['layout_source']='procedural_profile'
    fw,fh=prep['output_size'];refs=[];index=0
    for part in family['rows']:
        chars=number.prefix if part['part']=='prefix' else number.suffix
        x=part['x'];row_index=0 if spec['rows']==1 or part['part']=='prefix' else 1
        for col,ch in enumerate(chars):
            g=glyphs[ch];pos=[x+(g['advance_mm']-g['ink_width_mm'])/2,part['y']]
            refs.append(dict(index=index,character=ch,class_id=ALPHABET.index(ch),glyph_asset=ch,
                position_mm=pos,glyph_size_mm=[g['ink_width_mm'],g['height_mm']],row_index=row_index,
                row_position=index if spec['rows']==1 else col,reading_row=row_index+1,
                reading_col=index+1 if spec['rows']==1 else col+1,reading_index=index+1))
            index+=1;x+=g['advance_mm']+part['gap']
    version=glyph_version(geometry,assets())
    ref=dict(text=text,category=category,grammar_family=number.family,prefix=number.prefix,
        profile_version=number.profile_version,renderer_version=RENDERER_VERSION,glyph_version=version,
        reference_kind='synthetic_reference',plate_layout_gt=layout,seed=int(seed),raw_size=[gw,gh],
        raw_quad_tl_tr_br_bl=quad,plate_quad=[[0,0],[fw-1,0],[fw-1,fh-1],[0,fh-1]],glyphs=refs,
        image_preparation=prep,origin='SYNTH_GENERATED',geometry_id=geometry,physical_profile=profile,
        physical_size_mm=spec['size_mm'],row_count=spec['rows'],source_figure=family['source_figure'],
        optical_scope='digital appearance model, no physical camera calibration',eu_symbol=eu_recipe(eu_symbol_version),
        source_recipe=dict(text=text,category=category,seed=int(seed),profile_version=number.profile_version,
            renderer_version=RENDERER_VERSION,glyph_version=version,geometry_id=geometry,
            geometry_profile_version=geometry_catalog()['version'],palette='standard',eu_symbol=eu_recipe(eu_symbol_version)))
    if family.get('symbol'):ref['historic_symbol']=family['symbol']
    stub=Sample(np.empty((fh,fw,3),np.uint8),[],ref)
    if reference_only:
        for g in refs:
            points=np.concatenate([np.asarray(c)+g['position_mm'] for c in glyphs[g['character']]['contours']])*4
            points=np.rint(points).astype(int)
            g['raw_bbox']=[*points.min(0).tolist(),*(points.max(0)+1).tolist()]
        return stub
    raw,masks=_vector_working_raster(stub,1,raw=True)
    matrix=np.asarray(prep['source_to_crop']);size=(fw,fh)
    native=cv2.warpPerspective(raw,matrix,size,flags=cv2.INTER_LINEAR)
    cm=[cv2.warpPerspective(m,matrix,size,flags=cv2.INTER_LINEAR) for m in masks]
    for g,m in zip(refs,masks):g['raw_bbox']=tight_box(m)
    _mask_references(ref,cm)
    return Sample(native,cm,ref,raw)


def _mask_references(ref,masks):
    for g,mask in zip(ref["glyphs"],masks):
        g.update(bbox=tight_box(mask),mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                 mask_hash_encoding="uint8_c_order")


def render_clean(text,category,*,seed=0,quality=None,geometry=DEFAULT_GEOMETRY,eu_symbol_version=EU_VERSION,backend=None):
    q=render_quality(quality);scale=q["supersampling"]
    geometry_spec(geometry,category)
    gpu=backend is not None and backend.kind=='gpu'
    sample=_render_clean_diagnostic(text,category,seed=seed,eu_symbol_version=eu_symbol_version,reference_only=gpu) if geometry==DEFAULT_GEOMETRY else _render_profile_diagnostic(text,category,seed,geometry,eu_symbol_version,reference_only=gpu)
    if geometry==DEFAULT_GEOMETRY:
        sample.reference.update(geometry_id=geometry,physical_size_mm=[520,114],row_count=1)
        sample.reference['source_recipe'].update(geometry_id=geometry,palette='standard')
        for i,g in enumerate(sample.reference['glyphs']):
            g.update(row_index=0,row_position=i,reading_row=1,reading_col=i+1,reading_index=i+1)
    size=sample.image.shape[1::-1]
    if gpu:
        _check_sampling_memory(size,size,scale,len(sample.reference['glyphs']))
        sample.image,sample.masks,sample.working_image,sample.working_masks=backend.clean(sample,scale)
        if q['downsample']!='area':sample.image=_reduce_image(sample.working_image,size,q['downsample'])
        _mask_references(sample.reference,sample.masks)
    elif scale>1:
        _check_sampling_memory(size,size,scale,len(sample.masks))
        working,masks=_vector_working_raster(sample,scale)
        sample.image=_reduce_image(working,size,q["downsample"])
        sample.masks=[_reduce_image(mask,size,"area") for mask in masks]
        sample.working_image=working;sample.working_masks=masks
        _mask_references(sample.reference,sample.masks)
    sample.reference["rasterization"]=dict(**q,working_size=[v*scale for v in size],output_size=list(size),
        source="original_vector_contours" if scale>1 else "legacy_diagnostic_raster",
        source_raster_role="diagnostic_only" if scale>1 else "input",
        pixel_grid="native MZ centres; high=(logical+.5)*S-.5",
        mask_reduction="INTER_AREA, per-character coverage, bbox at coverage >= 1/255",
        renderer_version=RENDERER_VERSION)
    sample.reference["source_recipe"]["render_quality"]=q
    if backend is not None:
        sample.reference['backend']=dict(backend.description)
        sample.reference['source_recipe']['backend']=dict(backend.description)
        if gpu:sample.reference['rasterization'].update(source='original_vector_contours',source_raster_role='not_allocated',
            backend=backend.description['version'],coverage='even-odd polygon centres; EU 4x4 pixel coverage; positive area reduction')
    return sample


def with_effects(sample, profile, seed, *, cancel=None, sample_variation=True, include_debug=False,backend=None):
    from dataclasses import replace,asdict
    import copy
    import random
    from ..training.dataset_augmentation import (
        YoloObject,_render_mz_sample,_warp_mz_raster,_map_mz_geometry_points,
        _PREVIEW_RENDER_LOCK,_seed_transform,_jitter_augmentation_profile,
        _render_mz_material_phases,_apply_annotated_geometry,_curve_annotation_objects,_apply_mz_detail_loss)
    p=replace(profile,task_target="char").normalized()
    requested=asdict(p)
    h,w=sample.image.shape[:2]
    sampling={}
    if sample_variation:
        p=_jitter_augmentation_profile(p,random.Random(int(seed)),source_size=(w,h),receipt=sampling,
                                      source_layout=sample.reference.get('plate_layout_gt'))
    from ..training.plate_scene_profile import unified
    if hasattr(p, "scene_version") and (unified(p) or p.active()):
        from .plate_scene import render_scene
        return render_scene(sample, p, seed, requested, sampling, backend, cancel, include_debug)
    if hasattr(p, "scene_version"):
        from ..training.dataset_augmentation import AugmentationProfile
        p = AugmentationProfile(**{k:v for k,v in asdict(p).items() if k in AugmentationProfile.__dataclass_fields__})
    objects=[YoloObject(g["class_id"],yolo_box(g["bbox"],(w,h)),[]) for g in sample.reference["glyphs"]]
    q=render_quality(sample.reference.get("rasterization",{"supersampling":1}))
    scale=q["supersampling"]
    optics = backend if backend is not None and backend.kind == 'gpu' and p.rain_strength > .001 and p.rain_lens_strength > .001 else None
    def warp(array,geometry,output_size,**kwargs):
        if backend is not None and backend.kind=='gpu' and scale>1 and float(geometry.get('deferred_curve_strength',0))>.001:
            return backend.warp(array,geometry,output_size,scale=kwargs.get('source_sample_scale',1),border=kwargs.get('border_value',0))
        return _warp_mz_raster(array,geometry,output_size,**kwargs)
    with _PREVIEW_RENDER_LOCK:
        _seed_transform(None,seed)
        if scale==1:
            result=_render_mz_sample(sample.image,objects,p,seed,include_debug=include_debug,optics=optics,
                source_item=dict(plate_layout_gt=sample.reference['plate_layout_gt'],origin="SYNTH_GENERATED"))
            working=None
        else:
            # The existing logical geometry plan and acceptance rules remain
            # authoritative. Its low-res raster is only a disposable plan probe.
            planned_objects=_curve_annotation_objects(objects,p,w,h) if p.mz_work_area_mode=="original" else objects
            result=_apply_annotated_geometry(sample.image,planned_objects,replace(p,detail_scale=1.),seed,
                source_item=dict(plate_layout_gt=sample.reference['plate_layout_gt'],origin="SYNTH_GENERATED"))
            geometry=result["geometry"];geometry["deferred_curve_strength"]=float(p.plate_reflect_curve_strength)
            size=tuple(geometry["output_size"])
            _check_sampling_memory((w,h),size,scale,len(objects))
            processed=_render_mz_material_phases(sample.working_image,p,seed,scale,cancel=cancel,include_debug=include_debug,optics=optics)
            material,debug=processed if include_debug else (processed,{})
            working=warp(material,geometry,tuple(v*scale for v in size),
                source_sample_scale=scale,center_aligned=True,border_value=tuple(geometry["border_color_bgr"]))
            result["image"]=_reduce_image(working,size,q["downsample"])
            if p.detail_scale<1:
                result["image"],geometry["raster_detail"]=_apply_mz_detail_loss(result["image"],p.detail_scale)
            coverage_high=warp(np.ones(sample.working_image.shape[:2],np.float32),geometry,
                tuple(v*scale for v in size),source_sample_scale=scale,center_aligned=True)
            coverage=_reduce_image(coverage_high,size,"area")
            result["image"][coverage<=0]=geometry["border_color_bgr"]
            if include_debug:
                contour=debug.get("contour_source_image")
                if contour is not None:debug["contour_source_image"]=_reduce_image(contour,(w,h),"area")
                edge=debug.get("rain_edge_debug_mask")
                if edge is not None:
                    debug["rain_edge_debug_mask"]=_reduce_image(_warp_mz_raster(edge,geometry,
                        tuple(v*scale for v in size),source_sample_scale=scale,center_aligned=True),size,"area")
                debug["surface_coverage"]=coverage
            result["debug"]=debug
    geometry=copy.deepcopy(result["geometry"])
    # Original work area applies the same native bend during surface rendering.
    # Record that sampling field for the glyph masks too.
    geometry["deferred_curve_strength"]=float(p.plate_reflect_curve_strength)
    size=result["image"].shape[1::-1]
    if scale==1:cm=[_warp_mz_raster(m,geometry,size) for m in sample.masks]
    else:
        cm=[_reduce_image(warp(m,geometry,tuple(v*scale for v in size),
            source_sample_scale=scale,center_aligned=True),size,"area") for m in sample.working_masks]
    ref=copy.deepcopy(sample.reference)
    ref.update(origin="AUG_SYNTH",effect_seed=int(seed),geometry=geometry,
        sampled_effects_delta={k:v for k,v in asdict(p).items() if v!=requested[k]},
        sampled_effects_base="procedural_manifest.config.effects",sampling_receipt=sampling,
        effect_stage="native_rectified_crop_residual_distortion",
        plate_quad=_map_mz_geometry_points(np.array(ref["plate_quad"]),geometry).tolist())
    ref['effect_execution']=dict(material='CPU + OpenGL (optyka kropli)' if optics else 'existing CPU material phases',
        geometry='OpenGL homography + cylindrical sampling' if backend is not None and backend.kind=='gpu' and scale>1 and float(geometry.get('deferred_curve_strength',0))>.001 else 'CPU/OpenCV',
        reduction='CPU/OpenCV INTER_AREA' if q['downsample']=='area' else 'CPU/OpenCV LANCZOS4',detail='existing CPU native MZ degradation')
    ref["rasterization"].update(working_size=[v*scale for v in size],output_size=list(size),
        effect_units="native MZ pixels; same profile/seed per subpixel phase",
        effect_evaluations=scale*scale if scale>1 else 1,
        pipeline=["vector_rasterization_through_native_rectifier","native_material_phases",
                  "joint_high_resolution_geometry","final_downsample","native_detail_degradation"])
    _mask_references(ref,cm)
    return Sample(result["image"],cm,ref,sample.raw_image,working,debug=result.get("debug"))


@dataclass(frozen=True)
class QualificationPolicy:
    """Explicit v1 visibility proxy on the native MZ raster, not an OCR test.

    Sampling method constants remain fixed; thresholds are expressed explicitly.
    Batch policy selection/persistence is introduced separately. No silent bypass.
    """
    min_width: int = 2
    min_height: int = 8
    min_core_pixels: int = 6
    min_ring_pixels: int = 6
    min_median_contrast: float = 18.0
    pixel_contrast: float = 12.0
    min_contrasting_fraction: float = .65

    def __post_init__(self):
        for name in ('min_width','min_height','min_core_pixels','min_ring_pixels'):
            value=getattr(self,name)
            if type(value) is not int or value<1:raise ValueError(f'Nieprawidłowy próg: {name}')
        for name,maximum in (('min_median_contrast',255),('pixel_contrast',255),('min_contrasting_fraction',1)):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=maximum:
                raise ValueError(f'Nieprawidłowy próg: {name}')

    def thresholds(self):
        from dataclasses import asdict
        return dict(asdict(self),core_mask_threshold=160,ring_mask_threshold=64,
                    other_ink_exclusion_threshold=32,dilation_kernel=[5,5])


@dataclass(frozen=True)
class GeometryPolicy(QualificationPolicy):
    """Keep the original visibility measurements as diagnostics only."""


# Records without a policy predate the geometry-only rule.
DEFAULT_QUALIFICATION_POLICY=QualificationPolicy()
GEOMETRY_POLICY=GeometryPolicy()


QUALIFICATION_POLICY_SCHEMA='alpr.synthetic_qualification_policy.v1'


def qualification_policy_record(policy=None):
    """Full immutable-by-value recipe; canonical numeric representation."""
    policy=DEFAULT_QUALIFICATION_POLICY if policy is None else policy
    if not isinstance(policy,QualificationPolicy):raise TypeError('Expected QualificationPolicy')
    thresholds=policy.thresholds()
    for key in ('min_median_contrast','pixel_contrast','min_contrasting_fraction'):
        thresholds[key]=float(thresholds[key])
    geometry = isinstance(policy, GeometryPolicy)
    return dict(schema=QUALIFICATION_POLICY_SCHEMA,version=GEOMETRY_VERSION if geometry else QC_VERSION,
        scope='native_mz_procedural',enforcement='geometry' if geometry else 'reject',thresholds=thresholds)


def qualification_policy_from_record(record):
    """None means legacy/default settings, not a bypass of quality checks."""
    if record is None:return DEFAULT_QUALIFICATION_POLICY
    geometry=isinstance(record,dict) and record.get('version')==GEOMETRY_VERSION
    template=qualification_policy_record(GEOMETRY_POLICY if geometry else None)
    if not isinstance(record,dict) or set(record)!=set(template):
        raise ValueError('Nieprawidłowy zapis polityki kwalifikacji.')
    for key in ('schema','version','scope','enforcement'):
        if record[key]!=template[key]:raise ValueError(f'Nieobsługiwana polityka kwalifikacji: {key}')
    values=record['thresholds']
    if not isinstance(values,dict) or set(values)!=set(template['thresholds']):
        raise ValueError('Niekompletne progi kwalifikacji.')
    keys=tuple(QualificationPolicy.__dataclass_fields__)
    for key in set(values)-set(keys):
        if type(values[key]) is not type(template['thresholds'][key]) or values[key]!=template['thresholds'][key]:
            raise ValueError(f'Nie można zmienić metody pomiaru: {key}')
    policy=(GeometryPolicy if geometry else QualificationPolicy)(**{key:values[key] for key in keys})
    return policy


def qualification_policy_sha256(policy=None):
    return canonical_hash(qualification_policy_record(policy))


class SampleIntegrityError(ValueError):
    """Invalid raster/references; cannot be presented as a valid variant."""


class QualityRejected(ValueError):
    """Valid raster/references but failed TRAIN qualification."""


def evaluate_quality(sample, policy=None, *, measurement_sink=None):
    """Measure every safely measurable glyph without mutating sample or raster.

    Result is JSON serializable, with None for unavailable measurements. Keep
    legacy thresholds/decision for valid samples; separately detect corruption.
    The border rule remains mandatory. All threshold failures are explicit.
    """
    policy=DEFAULT_QUALIFICATION_POLICY if policy is None else policy
    if not isinstance(policy,QualificationPolicy):raise TypeError('Expected QualificationPolicy')
    limits=policy.thresholds()
    report=dict(policy=QC_VERSION,measurement_schema='alpr.synthetic_quality.v2',
        scope='native_mz_procedural',thresholds=limits,status='qualified',checks=[],
        enforcement='reject',qualification_policy_sha256=qualification_policy_sha256(policy),
        failures=[],geometric_clipping=False,minimum_dark_ink_contrast=policy.min_median_contrast,
        minimum_contrasting_fraction=policy.min_contrasting_fraction,
        interpretation='visibility/contrast proxy, not independent human reading verification')
    geometry_only = isinstance(policy,GeometryPolicy)
    if geometry_only:
        report.update(policy=GEOMETRY_VERSION, enforcement='geometry', observations=[],
                      interpretation='geometry and label integrity; visibility measurements are advisory')
    def failure(code,message,actual=None,required=None,integrity=False,index=None,character=None):
        item=dict(code=code,message=message,actual=actual,required=required,kind='integrity' if integrity else 'quality')
        if index is not None:item.update(index=index,character=character)
        report['failures'].append(item)
        return item
    def finish():
        failures=report['failures']
        report['status']='integrity_error' if any(f['kind']=='integrity' for f in failures) else 'rejected' if failures else 'qualified'
        report['reason']=next((f['message'] for f in failures if f['kind']=='integrity'),failures[0]['message'] if failures else '')
        return report
    ref=sample.reference;image=sample.image
    try:validate(ref['text'],ref['category'],geometry=ref.get('geometry_id',DEFAULT_GEOMETRY))
    except (ValueError,TypeError,KeyError) as exc:
        failure('INVALID_RECIPE',str(exc),integrity=True);return finish()
    if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8 or not image.size:
        failure('INVALID_RASTER','Nieprawidłowy raster BGR uint8.',integrity=True);return finish()
    text=ref['text'];glyphs=ref.get('glyphs',[]);masks=sample.masks
    if len(text)!=len(masks) or len(text)!=len(glyphs) or not text:
        failure('MISSING_GLYPHS','Brak kompletu masek lub referencji znaków.',actual=[len(text),len(masks),len(glyphs)],required=len(text),integrity=True);return finish()
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);h,w=gray.shape
    if any(not isinstance(m,np.ndarray) or m.shape!=gray.shape or m.dtype!=np.uint8 for m in masks):
        failure('INVALID_MASK','Maska znaku ma nieprawidłowy rozmiar lub typ.',integrity=True);return finish()
    scene=ref.get("scene")
    layers=getattr(sample,"visibility",None)
    if scene is not None or layers is not None or ref.get("geometry",{}).get("scene_version"):
        from ..training.plate_scene_profile import VERSION, UNIFIED
        if not (isinstance(scene,dict) and scene.get("version") in (VERSION, *UNIFIED)
                and scene["version"] == ref.get("geometry", {}).get("scene_version") and isinstance(scene.get("layers"),dict) and isinstance(layers,dict)
                and all(isinstance(layers.get(k),np.ndarray) and layers[k].shape==gray.shape
                        and layers[k].dtype==np.float32 and np.isfinite(layers[k]).all()
                        and hashlib.sha256(layers[k].tobytes()).hexdigest()==scene["layers"].get(k)
                        for k in ("opaque","attenuation","refraction"))):
            failure("INVALID_VISIBILITY", "Brak zgodnych masek widoczności sceny.", integrity=True)
            return finish()
    if geometry_only:
        try:
            quad=np.asarray(ref.get('plate_quad'),dtype='d')
            motion=np.asarray(((scene or {}).get('exposure') or {}).get('delta_pixels',[0.,0.]),dtype='d')
            if quad.shape!=(4,2) or motion.shape!=(2,) or not np.isfinite(quad).all() or not np.isfinite(motion).all():
                raise ValueError
            edge=np.roll(quad,-1,axis=0)-quad
            turns=edge[:,0]*np.roll(edge[:,1],-1)-edge[:,1]*np.roll(edge[:,0],-1)
            if (turns<=1.e-8).any():
                raise ValueError
            bounds=np.vstack((quad.min(axis=0),quad.max(axis=0)))
            if sample.plate_extent is not None:
                outline=np.asarray(sample.plate_extent,dtype='d')
                if outline.shape!=(2,2) or not np.isfinite(outline).all():
                    raise ValueError
                bounds[0]=np.minimum(bounds[0],outline[0])
                bounds[1]=np.maximum(bounds[1],outline[1])
            bounds[0]-=np.abs(motion)*.5
            bounds[1]+=np.abs(motion)*.5
        except (ValueError,TypeError):
            failure('INVALID_PLATE_QUAD','Nieprawidłowy obrys tablicy.',integrity=True)
            return finish()
        report['plate_bounds']=bounds.tolist()
        # Quad coordinates refer to pixel centres. The edge of the first pixel is -0.5.
        if (bounds[0]<-.5000001).any() or (bounds[1]>np.array([w,h])-.4999999).any():
            report['geometric_clipping']=True
            failure('PLATE_CLIPPING','Część tablicy wychodzi poza obraz.',bounds.tolist(),[w,h])
    all_ink=np.maximum.reduce(masks)
    for index,(ch,g,m) in enumerate(zip(text,glyphs,masks)):
        row=dict(index=index,character=ch,class_id=ALPHABET.index(ch),row=g.get('reading_row',g.get('row_index')),
            bbox=None,width=None,height=None,ink_pixels=None,ring_pixels=None,background_median=None,
            contrast_median=None,contrasting_fraction=None,measurement_status='NOT_MEASURABLE',status='PASS',failures=[])
        report['checks'].append(row)
        def fail(code,message,actual=None,required=None,integrity=False):
            if geometry_only and not integrity and code in {
                    'OCCLUSION_UNVERIFIED','REFRACTION_UNVERIFIED','CORE_PIXELS','RING_PIXELS',
                    'BBOX_WIDTH','BBOX_HEIGHT','MEDIAN_CONTRAST','CONTRAST_FRACTION'}:
                item=dict(code=code,actual=actual,required=required,kind='information',index=index,character=ch)
                report['observations'].append(item)
                row.setdefault('observations',[]).append(item)
                return
            row['failures'].append(failure(code,message,actual,required,integrity,index,ch))
            row['status']='FAIL'
        if ch!=g.get('character') or ALPHABET.index(ch)!=g.get('class_id') or index!=g.get('index'):
            fail('CLASS_REFERENCE_MISMATCH','Klasa lub indeks znaku nie odpowiada tekstowi.',integrity=True)
        try:box=tight_box(m)
        except ValueError as exc:
            fail('EMPTY_MASK',str(exc),integrity=True);continue
        row['bbox']=box;x1,y1,x2,y2=box
        row['width']=x2-x1;row['height']=y2-y1
        if list(g.get('bbox',[]))!=box or g.get('mask_sha256')!=hashlib.sha256(m.tobytes()).hexdigest():
            fail('MASK_REFERENCE_MISMATCH','Maska nie odpowiada zapisanej referencji znaku.',integrity=True)
        if x1<=0 or y1<=0 or x2>=w or y2>=h:
            report['geometric_clipping']=True
            fail('BORDER_CONTACT','Znak dotyka brzegu obrazu; możliwe obcięcie.',actual=box,required='inside raster',integrity=not geometry_only)
        core=m>=limits['core_mask_threshold']
        ring=(cv2.dilate((m>=limits['ring_mask_threshold']).astype('uint8'),np.ones((5,5),np.uint8))>0)&(all_ink<limits['other_ink_exclusion_threshold'])
        if layers is not None:
            # Occlusion changes visible support, never the physical annotation.
            ink = m > 0
            occulted = layers["opaque"] > 0
            bending = layers["refraction"] > 0
            row.update(physical_pixels=int(ink.sum()), visible_pixels=int((ink & ~occulted).sum()),
                       mean_transmission=float(1.-layers["attenuation"][ink].mean()),
                       refracted_pixels=int((ink & bending).sum()))
            core = core & ~occulted
            ring = ring & ~occulted
            if (ink & occulted).any():
                fail("OCCLUSION_UNVERIFIED", f"Znak {index+1} ({ch}) · zasłonięcie. Tylko podgląd.",
                     row["visible_pixels"],row["physical_pixels"])
            if row["refracted_pixels"]:
                fail("REFRACTION_UNVERIFIED", f"Znak {index+1} ({ch}) · załamanie światła. Tylko podgląd.",
                     row["refracted_pixels"],0)
        row['ink_pixels']=int(core.sum());row['ring_pixels']=int(ring.sum())
        for code,key,threshold in (('CORE_PIXELS','ink_pixels',policy.min_core_pixels),('BBOX_WIDTH','width',policy.min_width),('BBOX_HEIGHT','height',policy.min_height)):
            if row[key]<threshold:fail(code,'Za mało pikseli do zachowania referencji znaku.',row[key],threshold)
        if row['ring_pixels']<policy.min_ring_pixels:
            fail('RING_PIXELS','Brak widocznego otoczenia znaku.',row['ring_pixels'],policy.min_ring_pixels)
        if row['ring_pixels']:
            row['background_median']=float(np.median(gray[ring]))
        if row['ink_pixels'] and row['ring_pixels']:
            contrast=row['background_median']-gray[core].astype(float)
            row['contrast_median']=float(np.median(contrast))
            row['contrasting_fraction']=float(np.mean(contrast>=policy.pixel_contrast))
            row['measurement_status']='MEASURED'
            msg=f'Znak {index+1} ({ch}): zbyt mały kontrast lub silne zasłonięcie. Odrzucono całą próbkę.'
            if row['contrast_median']<policy.min_median_contrast:
                fail('MEDIAN_CONTRAST',msg,row['contrast_median'],policy.min_median_contrast)
            if row['contrasting_fraction']<policy.min_contrasting_fraction:
                fail('CONTRAST_FRACTION',msg,row['contrasting_fraction'],policy.min_contrasting_fraction)
        else:
            row['measurement_status']='NOT_MEASURABLE'
        if measurement_sink is not None:
            # The UI consumes the exact production selections, never a parallel
            # implementation of mask dilation, thresholding or contrast.
            def frozen(a):
                return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
            measured=row['measurement_status']=='MEASURED'
            measurement_sink(index,dict(core=frozen(core),ring=frozen(ring),
                gray=frozen(gray),contrast=frozen(contrast) if measured else None,
                clear=frozen(contrast>=policy.pixel_contrast) if measured else None))
        if row['status']=='PASS' and row['measurement_status']=='NOT_MEASURABLE':row['status']='NOT_MEASURABLE'
    return finish()


def inspect_quality(sample, policy=None):
    """Attach current receipt; permit a quality-rejected preview, not corruption."""
    sample.reference.pop('quality',None)
    result=evaluate_quality(sample,policy)
    if isinstance(sample.reference.get("scene"),dict):
        sample.reference["scene"]["optical_labels"]=(
            "physical pre-refraction support; optical effects recorded as observations"
            if result.get("enforcement")=="geometry" else "physical pre-refraction support; uncertain overlaps rejected")
    sample.reference['quality']=result
    if result['status']=='integrity_error':raise SampleIntegrityError(result['reason'])
    return result


def qualify(sample, policy=None):
    """Production gate: preserve all measured results, reject failed samples."""
    report=inspect_quality(sample,policy)
    if report['status']!='qualified':raise QualityRejected(report['reason'])
    return sample


def quality_status_text(report):
    if not report:return 'Brak pomiaru kwalifikacji.'
    status=report.get('status')
    if report.get("enforcement")=="geometry":
        return "Geometria poprawna" if status=="qualified" else report.get("reason") or "Nieprawidłowa geometria lub oznaczenia."
    if status=='qualified':return 'Kwalifikacja TRAIN: PASS (heurystyka jakości).'
    if status=='rejected':
        codes=', '.join(f"{row['character']} ({row['index']+1})" for row in report['checks'] if row['failures'])
        return 'Odrzucony do TRAIN — jakość obrazu. '+codes
    return 'Niespójność integralności — wariant niedopuszczalny.'


def format_quality_report(report):
    """Compact human-readable view of actual measurements, not fake values."""
    if not report:return 'Brak aktualnego pomiaru. Poczekaj na podgląd MZ.'
    p=report['thresholds']
    def fmt(v):return 'n/d' if v is None else f'{v:.2f}'
    lines=[quality_status_text(report),f"Polityka: {report['policy']} · raster MZ",'Kontrast: mediana tła minus jasność rdzenia (0–255).',
        f"Progi: bbox {p['min_width']}×{p['min_height']} px; rdzeń/tło {p['min_core_pixels']}/{p['min_ring_pixels']} px.",
        f"Maski: rdzeń ≥{p['core_mask_threshold']}, dylatacja ≥{p['ring_mask_threshold']} (5×5), tło <{p['other_ink_exclusion_threshold']}.",
        f"Mediana ≥{p['min_median_contrast']:g}; udział ≥{100*p['min_contrasting_fraction']:g}% pikseli o kontraście ≥{p['pixel_contrast']:g}.",'']
    for r in report['checks']:
        fraction=r['contrasting_fraction'];fraction='n/d' if fraction is None else f'{100*fraction:.2f}%'
        lines.append(f"{r['index']+1}. {r['character']} | {r['status']} | {r['width']}×{r['height']} px | rdzeń/tło {r['ink_pixels']}/{r['ring_pixels']} | mediana {fmt(r['contrast_median'])} | udział {fraction}")
        if "visible_pixels" in r:
            lines.append(f"    Widoczne piksele {r['visible_pixels']}/{r['physical_pixels']} · transmisja {r['mean_transmission']:.1%}")
        for f in r["failures"]:
            if f["code"].endswith("_UNVERIFIED"):
                lines.append("    "+f["message"])
            else:
                lines.append(f"    {f['code']}: {f['actual']} / wymagane {f['required']}")
    for f in report['failures']:
        if 'index' not in f:lines.append(f"{f['code']}: {f['message']}")
    lines.extend(['','Heurystyka widoczności — nie jest niezależnym testem OCR.'])
    return '\n'.join(lines)
