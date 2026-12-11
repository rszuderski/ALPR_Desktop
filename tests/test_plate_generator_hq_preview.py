import copy
from dataclasses import replace
from types import SimpleNamespace
import cv2,numpy as np,pytest
from auto_annotation_tool.gui.plate_generator_preview import prepare_view,hq_quality,screen_transform
from auto_annotation_tool.synthetic_plates import render as r
from auto_annotation_tool.synthetic_plates.backend import CPUBackend
from auto_annotation_tool.synthetic_plates.viewport import viewport
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile


@pytest.mark.parametrize('geometry,text', [('car_single','WI5404R'),('car_double','WI5404R'),
    ('car_reduced','W1A1'),('motorcycle','SBI8K88'),('moped','SBI8K88')])
def test_hq_is_existing_working_buffer_with_correct_coordinate_space(geometry,text):
    base=r.render_clean(text,'ordinary',geometry=geometry)
    original=copy.deepcopy(base.reference);pixel_before=base.image.copy()
    view=prepare_view(base,'hq')
    assert view.source.image is base.working_image
    assert view.dimensions==tuple(v*4 for v in base.image.shape[1::-1])
    assert view.coordinate_system=='mz_hq_before_reduction'
    assert np.allclose(view.quad,np.asarray(base.reference['plate_quad'])*4+1.5)
    assert np.allclose(view.boxes,np.asarray([x['bbox'] for x in base.reference['glyphs']])*4)
    assert base.reference==original
    assert np.array_equal(base.image,pixel_before)
    vector=prepare_view(base,'vector')
    assert vector.quad==base.reference['raw_quad_tl_tr_br_bl']
    assert vector.boxes==[g['raw_bbox'] for g in base.reference['glyphs']]


def test_hq_preserves_effects_before_only_final_degradation():
    base=r.render_clean('SBI8K88','ordinary',geometry='motorcycle')
    p=AugmentationProfile(task_target='char',dark_relief_strength=.1,night_light_strength=.04,
        rotation_limit=2,plate_reflect_curve_strength=.12,perspective_horizontal=.03,randomness_mode='fixed')
    a=r.with_effects(base,p,55,sample_variation=False)
    b=r.with_effects(base,replace(p,detail_scale=.6),55,sample_variation=False)
    assert np.array_equal(a.working_image,b.working_image)
    assert not np.array_equal(a.image,b.image)
    view=prepare_view(b,'hq')
    assert view.source.image is b.working_image
    assert view.dimensions==tuple(x*4 for x in b.image.shape[1::-1])
    assert np.allclose(view.quad,np.asarray(b.reference['plate_quad'])*4+1.5)


def test_mz_nearest_matches_saved_pixels_at_one_and_four(tmp_path):
    sample=r.render_clean('WI5404R','ordinary')
    cv2.imwrite(str(tmp_path/'MZ.png'),sample.image)
    png=cv2.imread(str(tmp_path/'MZ.png'))
    for scale in (1,4):
        view=prepare_view(sample,'pixels')
        result=viewport(view.source,tuple(x*scale for x in view.dimensions),(0,0),scale,view.raster_mode,CPUBackend())
        assert np.array_equal(result,np.repeat(np.repeat(png,scale,axis=0),scale,axis=1))


@pytest.mark.parametrize('scale',[1,2,4,8])
def test_integer_pixels_after_odd_resize_and_pan(scale):
    image=np.arange(12*8*3,dtype=np.uint8).reshape(8,12,3)
    sample=r.Sample(image,[],{})
    factor,(x,y)=screen_transform((12,8),(183,135),scale,(.31,-.27))
    assert float(x).is_integer() and float(y).is_integer()
    result=viewport(sample,(183,135),(x,y),factor,'pixels',CPUBackend())
    assert np.array_equal(result[y:y+8*scale,x:x+12*scale],np.repeat(np.repeat(image,scale,0),scale,1))


def test_lower_quality_hq_is_explicit_and_never_rewrites_recipe():
    for scale in (1,2,4,8):
        original={'supersampling':scale,'downsample':'area'}
        preview=hq_quality(original)
        assert preview['supersampling']==max(4,scale)
        assert original['supersampling']==scale
    base=r.render_clean('WI5404R','ordinary',quality={'supersampling':1})
    with pytest.raises(ValueError,match='Brak bufora HQ'):prepare_view(base,'hq')


def test_view_toggle_does_not_change_effect_recipe():
    from auto_annotation_tool.gui.synthetic_plate_generator import PlateGeneratorWindow
    class Var:
        def __init__(self,value):self.value=value
        def get(self):return self.value
        def set(self,value):self.value=value
    host=SimpleNamespace(show_effect=Var(True),preview_style=Var('Wzorzec wektorowy'),return_to_vector=False,
        profile=AugmentationProfile(),supersampling=Var('1×'),clean_percent=Var(23),zoom=3,pan=(1,2),draw=lambda:None)
    original=copy.deepcopy(host.profile)
    PlateGeneratorWindow._effect_view_changed(host)
    assert host.preview_style.get()=='Render HQ'
    host.show_effect.set(False);PlateGeneratorWindow._effect_view_changed(host)
    assert host.preview_style.get()=='Wzorzec wektorowy'
    assert host.profile==original and host.supersampling.get()=='1×' and host.clean_percent.get()==23
