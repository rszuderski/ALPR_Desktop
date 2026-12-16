"""A camera behind one pane: deposits, water, projection and export agree."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import glass_water
from auto_annotation_tool.training import mt_glass, mt_scene_profile
from auto_annotation_tool.training.augmentation_ranges import public_specs, unavailable_reason
from auto_annotation_tool.gui.z4_preset_deviation import active_parameters
from test_mt_frame_scene import frame, render


@pytest.mark.parametrize('effect',('mt_glass_insects','mt_glass_dust','mt_camera_drops'))
def test_each_layer_reacts_to_tilt_and_curve_independently(effect):
    p=frame(**{effect:60},mt_glass_tilt=4,mt_glass_curve=16)
    original=render(p)
    tilted=render(replace(p,mt_glass_tilt=75))
    curved=render(replace(p,mt_glass_curve=100))
    assert cv2.absdiff(original,tilted).mean()>.4
    assert cv2.absdiff(original,curved).mean()>.08
    assert np.array_equal(original,render(p))
    flat=replace(p,mt_glass_shape='flat')
    assert np.array_equal(render(flat),render(replace(flat,mt_glass_tilt=75,mt_glass_curve=100)))


def test_an_attached_mark_moves_and_foreshortens_without_being_reseeded():
    shape=(256,384)
    material=np.zeros(glass_water.PANE_ATLAS_SHAPE,'f')
    u0,v0=.19,.17
    cv2.circle(material,(round((u0+1)*256-.5),round((1-v0)*256-.5)),6,1.,-1)
    centers=[];heights=[]
    for angle in (0.,35.,75.):
        pane=('car',angle,0.)
        u,v,*_=glass_water.pane_projection(shape,pane)
        image=glass_water.pane_sample(material,u,v)
        y,x=np.nonzero(image>.3)
        center=np.array([np.sum(image*np.arange(shape[1]))/image.sum(),
                         np.sum(image*np.arange(shape[0])[:,None])/image.sum()])
        # Independent planar pinhole expression: no random or screen shift.
        a=np.radians(angle);depth=1.6-np.sin(a)*v0
        expected=[(.5+u0*1.6/depth)*shape[1]-.5,
                  shape[0]/2-np.cos(a)*v0*1.6/depth*shape[1]-.5]
        assert np.linalg.norm(center-expected)<1.2
        centers.append(center);heights.append(np.ptp(y))
    assert centers[2][1]>centers[0][1]+40
    assert heights[2]<heights[0]*.45


def test_inside_camera_sees_upper_glass_nearer_and_edges_wrapping_towards_it():
    # Independent depth ordering: the roof edge is behind the dashboard edge
    # in vehicle coordinates and therefore nearer to an interior camera.
    u=np.array([0.,0.]);v=np.array([.22,-.22])
    _,_,magnification,_=glass_water.pane_points(u,v,('car',50.,0.),(256,384))
    assert magnification[0]>magnification[1]
    normal=glass_water._pane_basis(u,v,('car',50.,0.))[0]
    assert np.all(normal[:,1]<0.)
    # Convex towards the road: centre is farther from the interior camera,
    # side edges wrap back towards it. Curvature keeps this sign separately.
    u=np.array([-.35,0.,.35]);v=np.zeros(3)
    _,_,scale,_=glass_water.pane_points(u,v,('car',35.,80.),(256,384))
    assert scale[0]==scale[2] and scale[0]>scale[1]


def test_curved_pane_projection_and_normals_describe_the_same_surface():
    shape=(320,512);pane=('car',52.,80.)
    u,v,normal,_,_,_,valid=glass_water.pane_projection(shape,pane)
    x,y,_,_=glass_water.pane_points(u,v,pane,shape)
    yy,xx=np.indices(shape)
    assert np.max(abs(x[valid]-xx[valid]))<.002
    assert np.max(abs(y[valid]-yy[valid]))<.002
    assert np.allclose(np.linalg.norm(normal,axis=-1),1.,atol=1.e-6)
    assert normal[160,60,0]>0 and normal[160,450,0]<0


def test_gravity_and_rivulet_reach_decrease_as_pane_reclines():
    u=np.array([-.2,.0,.2]);v=np.array([.1,.1,.1])
    speeds=[];extent=[]
    for tilt in (0.,35.,75.):
        pane=('car',tilt,0.)
        normal,du,dv,*_=glass_water._pane_basis(u,v,pane)
        assert np.allclose(du,0)
        assert np.allclose(-dv,np.cos(np.radians(tilt)))
        speeds.append(float(np.mean(-dv)))
        # Compare an isolated flow field; the photograph and optical glints
        # must not be able to make this test pass on their own.
        streaks=glass_water._pane_rivulets((256,384),.85,900,pane)
        assert streaks.max()>.3
        extent.append(float(streaks.sum()))
    assert speeds[2]<speeds[0]*.27
    assert extent[2]<extent[0]*.8


@pytest.mark.parametrize('effect',('mt_glass_insects','mt_glass_dust'))
def test_geometry_ranges_are_available_without_water(effect):
    p=frame(**{effect:20})
    active={s.key for s in active_parameters(p)}
    assert {'mt_glass_tilt','mt_glass_curve'}<=active
    for spec in public_specs('plate',spatial='mt'):
        if spec.key in ('mt_glass_tilt','mt_glass_curve'):
            assert not unavailable_reason(spec,p)
    assert not {'mt_glass_tilt','mt_glass_curve'}&{s.key for s in active_parameters(frame())}


def test_water_and_soil_keep_one_material_scale_and_cache_when_only_light_changes():
    p=frame(mt_camera_drops=70,mt_glass_dust=40,mt_glass_insects=10)
    a=mt_glass.film(768,512,p,901)
    b=mt_glass.soil_layer(768,512,p,901)
    assert a is mt_glass.film(1536,1024,replace(p,traffic_headlight_strength=.8),901)
    assert b is mt_glass.soil_layer(1536,1024,replace(p,night_light_strength=.6),901)
    assert not any(item.flags.writeable for item in b)
    before=[item.copy() for item in b]
    image=np.full((512,768,3),170,'uint8')
    mt_glass.soil(image,p,mt_scene_profile.optics(p),901,2)
    assert all(np.array_equal(x,y) for x,y in zip(before,b))


def test_extreme_panes_are_finite_and_refraction_remains_invertible():
    for tilt,curve in ((0,0),(0,100),(75,0),(75,100)):
        p=frame(mt_camera_drops=100,mt_glass_dust=100,mt_glass_insects=4,
                mt_glass_tilt=tilt,mt_glass_curve=curve)
        field,mask,normal,hit=mt_glass.film(384,256,p,900)
        assert all(np.isfinite(a).all() for a in (field,mask,normal))
        assert sum(np.abs(np.diff(field,axis=axis)).max() for axis in (0,1))<.781
        points=np.array([[30.,40.],[270.,40.],[270.,210.],[30.,210.]])
        assert np.isfinite(mt_glass.inverse(points,field,(384,256))).all()
        assert all(np.isfinite(a).all() for a in mt_glass.soil_layer(384,256,p,900))
