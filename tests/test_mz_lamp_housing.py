"""Emitter-space housing optics, legacy replay and shared volume transport."""
from dataclasses import replace
import json
import random

import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates import lamp_housing as housing,particle_optics,precipitation,render,plate_air,plate_relief
from auto_annotation_tool.synthetic_plates.backend import create_backend
from auto_annotation_tool.synthetic_plates.scene_view import Frame,Scene
from auto_annotation_tool.training.plate_scene_profile import current_scene,scene_record,SURFACE_V9,CURRENT
from auto_annotation_tool.training.dataset_augmentation import augmentation_profile_from_mapping,_jitter_augmentation_profile
from auto_annotation_tool.training.augmentation_ranges import RangeDraft,public_specs
from test_procedural_scene_view import camera,profile


def source(p,seed=77):
    return housing.decorate(((0.,0.,1.),(0.,0.,0.),(1.,1.,1.),1.,1.,0.),p,1,0,seed)


def test_new_defaults_legacy_roundtrip_and_optional_ranges():
    assert current_scene().lamp1_housing=='bulb'
    old=replace(profile(lamp1_enabled=True),scene_version=SURFACE_V9)
    record=scene_record(old)
    assert 'lamp1_housing' not in record and 'lamp1_dirt' not in record
    restored=augmentation_profile_from_mapping(record,target='char')
    assert restored.lamp1_housing=='legacy' and scene_record(restored)==record
    with pytest.raises(ValueError):replace(old,lamp1_housing='led').normalized()
    assert current_scene().scene_version==CURRENT and CURRENT!='pl_plate_surface_v9'
    specs={s.key:s for s in public_specs('char',spatial=old.scene_version)}
    draft=RangeDraft(current_scene(old))
    specs={s.key:s for s in public_specs('char',spatial=CURRENT)}
    draft.set(specs['lamp1_dirt'],True,60)
    draft.set_choices(specs['lamp1_housing'],['bulb','led'])
    updated=augmentation_profile_from_mapping(scene_record(draft.render_profile()),target='char')
    values=[_jitter_augmentation_profile(updated,random.Random(i)) for i in range(20)]
    assert {p.lamp1_housing for p in values}=={'bulb','led'}
    assert all(0<=p.lamp1_dirt<=60 for p in values) and any(p.lamp1_dirt>0 for p in values)
    assert all(p.lamp2_housing=='legacy' and p.lamp2_dirt==0 for p in values)


def test_v9_damage_and_lighting_replay_identically_when_upgraded_without_new_effects():
    base=render.render_clean('TPI309UU','ordinary',seed=77,quality={'supersampling':1})
    old=replace(profile(lamp1_enabled=True,night_strength=.91,air_rain=24,dent_mm=2,dent_count=3,
                        scratches=35,scratch_age=55,corrosion=22,edge_age=70),scene_version=SURFACE_V9)
    upgraded=current_scene(old)
    assert upgraded.lamp1_housing==upgraded.lamp2_housing=='legacy'
    a=render.with_effects(base,old,77);b=render.with_effects(base,upgraded,77)
    assert np.array_equal(a.image,b.image)
    assert all(np.array_equal(x,y) for x,y in zip(a.masks,b.masks))
    assert a.reference['scene']['layers']==b.reference['scene']['layers']


def test_emitter_pattern_stays_fixed_and_dirt_damage_only_reduce_light():
    p=current_scene()
    yy,xx=np.mgrid[-.9:.9:65j,-.9:.9:65j].astype('f')
    def field(**kwargs):return housing.response(source(replace(p,**kwargs)),xx,yy,-np.ones_like(xx),1.)
    clean=field()
    dirty=field(lamp1_dirt=65)
    damaged=field(lamp1_damage=65)
    assert np.array_equal(clean,field(lamp1_power=100))
    assert np.max(np.abs(clean-clean[:,::-1]))>.05
    assert (dirty<=clean+1e-6).all() and (damaged<=clean+1e-6).all()
    assert np.ptp(dirty/np.maximum(clean,1e-5))>.2
    assert np.count_nonzero(field(lamp1_damage=100))==0
    assert not np.array_equal(clean,field(lamp1_housing='led'))
    assert np.array_equal(clean,field(lamp2_dirt=100,lamp2_damage=100))


@pytest.mark.parametrize('kind',['legacy','bulb','led'])
def test_shader_matches_cpu_directional_transmission(kind):
    backend=create_backend('gpu');objects=[]
    try:
        ctx=backend.ctx;n=63
        vertex='#version 330\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0.,1.);}'
        fragment='#version 330\nout float result;\n'+housing.GLSL+f'\nvoid main(){{vec2 p=gl_FragCoord.xy/{n}.*2.-1.;result=housingResponse(0,vec3(p,-1.),vec3(0.,0.,-1.),1.);}}'
        program=ctx.program(vertex_shader=vertex,fragment_shader=fragment);objects.append(program)
        p=current_scene(lamp1_housing=kind,lamp1_dirt=53,lamp1_damage=37)
        emitter=source(p)
        program['fixture'].write(housing.packed([emitter],program['fixture'].array_length))
        target=ctx.texture((n,n),1,dtype='f4');objects.append(target)
        fbo=ctx.framebuffer([target]);objects.append(fbo)
        vao=ctx.vertex_array(program,[]);objects.append(vao)
        fbo.use();vao.render(vertices=3)
        got=np.frombuffer(target.read(),dtype='f4').reshape(n,n)
        yy,xx=np.mgrid[:n,:n].astype('f');xx=(xx+.5)/n*2-1;yy=(yy+.5)/n*2-1
        expected=housing.response(emitter,xx,yy,-np.ones_like(xx),1.)
        assert np.isfinite(got).all()
        assert np.max(np.abs(got-expected))<3e-5
    finally:
        for obj in reversed(objects):obj.release()
        backend.close()


def test_water_refraction_fresnel_and_absorption_match_cpu_gpu():
    image=np.full((90,140,3),210,dtype='uint8')
    image[:,::7]=15;image[::8]=70
    rows=np.float32([[49,43,9,-14,5,.9,.4,0,.7,.5,.3,.2],
                     [64,46,-7,9,4,.8,.5,0,.5,.7,.8,.3],
                     [92,50,2,-3,3,.6,.6,1,.8,.9,1.,.4]])
    maps=np.zeros((*image.shape[:2],3),'f')
    cpu=precipitation.composite(image,rows,maps,physical=True)
    assert np.count_nonzero(maps[...,2])>100
    assert not np.array_equal(cpu,precipitation.composite(image,rows))
    sx,sy,reflection,transmission=particle_optics.water(np.float32([0,1.8]),np.zeros(2,'f'),5.)
    assert reflection[0]==pytest.approx(.02037,abs=.0001) and reflection[1]>reflection[0]
    assert (reflection+transmission<1).all() and sx[0]==0 and sx[1]<0
    backend=create_backend('gpu')
    try:
        gpu=backend.photo_particles(image,rows,np.full(image.shape[:2],-2.,'f'),physical=True)
        assert np.max(np.abs(cpu.astype('f')-gpu))<=2
        assert np.mean(np.abs(cpu.astype('f')-gpu))<.04
        empty=backend.photo_particles(image,rows[:0],np.full(image.shape[:2],-2.,'f'),physical=True)
        assert np.array_equal(empty,image)
    finally:backend.close()


@pytest.mark.parametrize('device',['cpu','gpu'])
def test_housing_relights_surface_air_and_rain_without_rebuilding_geometry(device):
    base=render.render_clean('TPI309UU','ordinary',quality={'supersampling':1})
    p=current_scene(lamp1_enabled=True,lamp2_enabled=False,night_strength=.94,night_light_strength=0.,
                    air_fog=32,air_dust=18,air_rain=42,camera_snow=5,motion_ms=1.)
    backend=create_backend(device);scene=Scene(base,backend)
    try:
        frame=Frame(camera(),p,77,())
        clean=scene.draw(frame);model=scene.model;depths=scene.light_depths
        dirty=scene.draw(replace(frame,profile=replace(p,lamp1_dirt=80)))
        assert np.mean(np.abs(clean.astype('f')-dirty))>.1
        assert scene.model is model and all(a is b for a,b in zip(depths,scene.light_depths))
        failed=scene.draw(replace(frame,profile=replace(p,lamp1_damage=100)))
        off=scene.draw(replace(frame,profile=replace(p,lamp1_enabled=False)))
        assert np.max(np.abs(failed.astype('f')-off))<=1
        assert np.array_equal(clean,scene.draw(frame))
        if device=='gpu':assert scene.stats['reads']==scene.stats['frames']==5
    finally:
        scene.close()
        if device=='gpu':assert backend.allocated_bytes==0
        backend.close()
