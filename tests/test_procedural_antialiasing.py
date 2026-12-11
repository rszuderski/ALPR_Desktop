"""Scoped raster/coverage/effect-unit contract. No research files modified."""
import copy
import json
from dataclasses import replace
import threading

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import render as r
from auto_annotation_tool.training import dataset_augmentation as a


@pytest.mark.parametrize("scale",[1,2,4,8])
@pytest.mark.parametrize("category,text",[("ordinary","WI1AM01"),("historic","DB08A"),("individual","W0RADIO")])
def test_quality_rasters_and_all_references(scale,category,text):
    sample=r.qualify(r.render_clean(text,category,seed=12,quality={"supersampling":scale}))
    assert sample.image.shape==(64,256,3)
    assert sample.reference["rasterization"]["working_size"]==[256*scale,64*scale]
    assert [g["character"] for g in sample.reference["glyphs"]]==list(text)
    assert [g["class_id"] for g in sample.reference["glyphs"]]==[r.ALPHABET.index(c) for c in text]
    for mask,g in zip(sample.masks,sample.reference["glyphs"]):
        y,x=np.nonzero(mask)
        assert g["bbox"]==[x.min(),y.min(),x.max()+1,y.max()+1]
        assert mask.dtype==np.uint8 and mask.shape==(64,256)


def test_high_resolution_does_not_upscale_old_256_bitmap(monkeypatch):
    expected=r.render_clean("WI11K","historic",quality={"supersampling":4})
    original=r._render_clean_diagnostic
    def black_diagnostic(*args,**kwargs):
        result=original(*args,**kwargs);result.image[:]=0
        for mask in result.masks:mask[:]=0
        return result
    monkeypatch.setattr(r,"_render_clean_diagnostic",black_diagnostic)
    actual=r.render_clean("WI11K","historic",quality={"supersampling":4})
    assert np.array_equal(actual.image,expected.image)
    assert all(np.array_equal(a,b) for a,b in zip(actual.masks,expected.masks))


def test_filter_changes_rgb_not_mask_support_or_boxes():
    area=r.render_clean("WI11K","historic",quality={"supersampling":4,"downsample":"area"})
    lanczos=r.render_clean("WI11K","historic",quality={"supersampling":4,"downsample":"lanczos"})
    assert not np.array_equal(area.image,lanczos.image)
    assert all(np.array_equal(a,b) for a,b in zip(area.masks,lanczos.masks))
    assert [g["bbox"] for g in area.reference["glyphs"]]==[g["bbox"] for g in lanczos.reference["glyphs"]]
    # Independent positive area integral of actual subpixels.
    for high,low in zip(area.working_masks,area.masks):
        mean=high.reshape(64,4,256,4).mean((1,3))
        assert np.max(np.abs(mean-low))<=.5


def test_high_resolution_joint_transform_has_exact_native_coordinates():
    sample=r.render_clean("WI11111","ordinary",quality={"supersampling":4})
    p=a.AugmentationProfile(task_target="char",randomness_mode="fixed",rotation_limit=2.3,perspective_horizontal=.055)
    out=r.qualify(r.with_effects(sample,p,31,sample_variation=False))
    geom=out.reference["geometry"];w,h=geom["output_size"]
    lift=np.array([[4,0,1.5],[0,4,1.5],[0,0,1.]])
    matrix=lift@np.asarray(geom["matrix"])@np.linalg.inv(lift)
    for source,actual in zip(sample.working_masks,out.masks):
        high=cv2.warpPerspective(source,matrix,(w*4,h*4),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        expected=cv2.resize(high,(w,h),interpolation=cv2.INTER_AREA)
        assert np.array_equal(actual,expected)
    points=np.column_stack((sample.reference["plate_quad"],np.ones(4)))@np.asarray(geom["matrix"]).T
    assert np.allclose(points[:,:2]/points[:,2,None],out.reference["plate_quad"])


@pytest.mark.parametrize("values",[{"blur_strength":.65},{"noise_strength":.14,"noise_grain_size":2},
                                  {"rain_strength":.3,"water_film_strength":.2}])
def test_effect_pixel_units_and_seed_are_independent_of_sampling(values):
    image=np.full((64,256,3),220,np.uint8);image[17:49,70:90]=25
    p=a.AugmentationProfile(task_target="char",randomness_mode="fixed",**values).normalized()
    native=a._render_mz_material(image,p,51,defer_curve_warp=True)
    for scale in (2,4):
        # A constant-within-pixel fixture isolates kernel/seed units from shape AA.
        high=np.repeat(np.repeat(image,scale,axis=0),scale,axis=1)
        actual=a._render_mz_material_phases(high,p,51,scale)
        assert np.array_equal(actual,np.repeat(np.repeat(native,scale,axis=0),scale,axis=1))
        assert np.array_equal(cv2.resize(actual,(256,64),interpolation=cv2.INTER_AREA),native)


def test_detail_degradation_stays_after_final_sampling():
    base=r.render_clean("WI11K","historic",quality={"supersampling":2})
    p=a.AugmentationProfile(task_target="char",randomness_mode="fixed",rotation_limit=2)
    sharp=r.with_effects(base,p,8,sample_variation=False,include_debug=True)
    degraded=r.with_effects(base,replace(p,detail_scale=.5),8,sample_variation=False)
    w,h=sharp.image.shape[1::-1]
    expected=cv2.resize(cv2.resize(sharp.image,(round(w*.5),round(h*.5)),interpolation=cv2.INTER_AREA),
                        (w,h),interpolation=cv2.INTER_LINEAR)
    # Native MZ keeps technical padding black after detail degradation; it is
    # not a continuation of the illuminated plate surface.
    outside=sharp.debug["surface_coverage"]<=0
    assert outside.any()
    expected[outside]=0
    assert np.array_equal(expected,degraded.image)
    assert [g["bbox"] for g in sharp.reference["glyphs"]]==[g["bbox"] for g in degraded.reference["glyphs"]]


def test_narrow_characters_survive_and_do_not_gain_filter_halos():
    samples=[r.render_clean("WI11111","ordinary",quality={"supersampling":s}) for s in (2,4,8)]
    for sample in samples:r.qualify(sample)
    for index in range(1,7):
        widths=[s.reference["glyphs"][index]["bbox"][2]-s.reference["glyphs"][index]["bbox"][0] for s in samples]
        assert max(widths)-min(widths)<=1
        assert min(widths)>2
        areas=[float(s.masks[index].sum()/255) for s in samples]
        assert max(areas)/min(areas)<1.17


def test_cancel_is_checked_between_native_phases():
    cancel=threading.Event();cancel.set()
    with pytest.raises(InterruptedError):
        a._render_mz_material_phases(np.zeros((256,1024,3),np.uint8),a.AugmentationProfile(),1,4,cancel=cancel)


def test_quality_is_part_of_recipe_and_validation():
    s2=r.render_clean("WI11K","historic",seed=3,quality={"supersampling":2})
    s4=r.render_clean("WI11K","historic",seed=3,quality={"supersampling":4})
    assert s2.reference["source_recipe"]!=s4.reference["source_recipe"]
    assert s4.reference["renderer_version"]=="pl_procedural_ss_v2"
    with pytest.raises(ValueError):r.render_clean("WI11K","historic",quality={"supersampling":3})


@pytest.mark.parametrize("mode",["original","auto"])
def test_native_editor_uses_same_raster_masks_and_surface_padding(tmp_path,mode):
    from auto_annotation_tool.synthetic_plates.batch import _write_sample
    base=r.render_clean("WI11K","historic",seed=8,quality={"supersampling":2})
    row=_write_sample(tmp_path,"preview",base)
    (tmp_path/"data.yaml").write_text("names: "+json.dumps(list(r.ALPHABET))+"\n","utf-8")
    recipe=dict(text="WI11K",category="historic",seed=8,quality={"supersampling":2})
    (tmp_path/"metadata_manifest.json").write_text(json.dumps(dict(items=[dict(row,
        plate_layout_gt="single_row",procedural_preview=recipe)])),"utf-8")
    profile=a.AugmentationProfile(task_target="char",randomness_mode="fixed",mz_work_area_mode=mode,
        geometry_scale=.8,rotation_limit=2,plate_reflect_curve_strength=.5,dark_relief_strength=.2,
        traffic_headlight_count=2,traffic_headlight_strength=.1,traffic_headlight_2_strength=.08)
    saved=r.with_effects(base,profile,21)
    ok,message,preview=a.preview_augmentation_image(tmp_path/row["image_path"],profile,sample_seed=21,include_contours=True)
    assert ok,message
    assert np.array_equal(preview["augmented_rgb"],cv2.cvtColor(saved.image,cv2.COLOR_BGR2RGB))
    outside=preview["surface_coverage"]<=0
    assert outside.sum()>50
    assert not np.any(preview["augmented_rgb"][outside])
    assert not np.any(preview["rain_edge_debug_mask"][outside])
    assert preview["contour_source_rgb"].shape==base.image.shape
    for glyph,annotation in zip(saved.reference["glyphs"],preview["augmented_annotations"]):
        assert glyph["class_id"]==annotation["class_id"]
        assert np.allclose(r.yolo_box(glyph["bbox"],saved.image.shape[1::-1]),annotation["bbox"])
