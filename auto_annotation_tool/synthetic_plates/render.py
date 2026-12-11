"""Raster and references from the same shapes; native MZ preparation/effects."""
from __future__ import annotations

from dataclasses import dataclass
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
        raise ValueError(f"Za mało wolnego RAM: potrzeba około {math.ceil(required/1024**2)} MiB z rezerwą. Zmniejsz supersampling lub zwolnij pamięć.")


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


def _vector_working_raster(sample,scale,*,raw=False):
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
        p=_jitter_augmentation_profile(p,random.Random(int(seed)),source_size=(w,h),receipt=sampling)
    objects=[YoloObject(g["class_id"],yolo_box(g["bbox"],(w,h)),[]) for g in sample.reference["glyphs"]]
    q=render_quality(sample.reference.get("rasterization",{"supersampling":1}))
    scale=q["supersampling"]
    def warp(array,geometry,output_size,**kwargs):
        if backend is not None and backend.kind=='gpu' and scale>1 and float(geometry.get('deferred_curve_strength',0))>.001:
            return backend.warp(array,geometry,output_size,scale=kwargs.get('source_sample_scale',1),border=kwargs.get('border_value',0))
        return _warp_mz_raster(array,geometry,output_size,**kwargs)
    with _PREVIEW_RENDER_LOCK:
        _seed_transform(None,seed)
        if scale==1:
            result=_render_mz_sample(sample.image,objects,p,seed,include_debug=include_debug,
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
            processed=_render_mz_material_phases(sample.working_image,p,seed,scale,cancel=cancel,include_debug=include_debug)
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
    ref['effect_execution']=dict(material='existing CPU material phases',
        geometry='OpenGL homography + cylindrical sampling' if backend is not None and backend.kind=='gpu' and scale>1 and float(geometry.get('deferred_curve_strength',0))>.001 else 'CPU/OpenCV',
        reduction='CPU/OpenCV INTER_AREA' if q['downsample']=='area' else 'CPU/OpenCV LANCZOS4',detail='existing CPU native MZ degradation')
    ref["rasterization"].update(working_size=[v*scale for v in size],output_size=list(size),
        effect_units="native MZ pixels; same profile/seed per subpixel phase",
        effect_evaluations=scale*scale if scale>1 else 1,
        pipeline=["vector_rasterization_through_native_rectifier","native_material_phases",
                  "joint_high_resolution_geometry","final_downsample","native_detail_degradation"])
    _mask_references(ref,cm)
    return Sample(result["image"],cm,ref,sample.raw_image,working,debug=result.get("debug"))


def qualify(sample):
    """Conservative whole-sample gate; latent references are never deleted.

    Contrast is a local numeric proxy, NOT a claim of OCR readability. Strong
    occlusion/blur may fail even when a human could still read the number.
    """
    ref=sample.reference;validate(ref["text"],ref["category"],geometry=ref.get('geometry_id',DEFAULT_GEOMETRY))
    image=sample.image
    if image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:raise ValueError("Nieprawidłowy raster RGB.")
    if len(ref["text"])!=len(sample.masks):raise ValueError("Brak maski znaku.")
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);h,w=gray.shape
    all_ink=np.maximum.reduce(sample.masks)
    checks=[]
    for ch,g,m in zip(ref["text"],ref["glyphs"],sample.masks):
        if m.shape!=gray.shape:raise ValueError("Maska znaku ma inny rozmiar niż raster.")
        if ch!=g["character"] or ALPHABET.index(ch)!=g["class_id"]:raise ValueError("Klasa znaku nie odpowiada tekstowi.")
        x1,y1,x2,y2=tight_box(m)
        if x1<=0 or y1<=0 or x2>=w or y2>=h:raise ValueError("Znak dotyka brzegu obrazu; możliwe obcięcie.")
        core=m>=160
        ring=(cv2.dilate((m>=64).astype("uint8"),np.ones((5,5),np.uint8))>0)&(all_ink<32)
        if core.sum()<6 or x2-x1<2 or y2-y1<8:raise ValueError("Za mało pikseli do zachowania referencji znaku.")
        if ring.sum()<6:raise ValueError("Brak widocznego otoczenia znaku.")
        background=float(np.median(gray[ring]))
        # All P0 profiles have dark ink. Absolute contrast would incorrectly
        # accept unrelated bright/noisy pixels as surviving dark characters.
        contrast=background-gray[core].astype(float)
        fraction=float(np.mean(contrast>=12))
        if np.median(contrast)<18 or fraction<.65:
            raise ValueError(f"Znak {g['index']+1}: zbyt mały kontrast lub silne zasłonięcie. Odrzucono całą próbkę.")
        checks.append(dict(index=g["index"],ink_pixels=int(core.sum()),contrast_median=float(np.median(contrast)),
                           contrasting_fraction=fraction))
    ref["quality"]=dict(policy=QC_VERSION,status="qualified",checks=checks,
        geometric_clipping=False,minimum_dark_ink_contrast=18,minimum_contrasting_fraction=.65,
        interpretation="visibility/contrast proxy, not independent human reading verification")
    return sample
