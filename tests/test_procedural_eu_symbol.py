"""Figure 8 dimensions and true coverage, independent of character reference GT."""
import math,json,random
from pathlib import Path
import cv2,numpy as np,pytest
from auto_annotation_tool.synthetic_plates import eu_symbol as eu
from auto_annotation_tool.synthetic_plates.render import render_clean,qualify,with_effects,RENDERER_VERSION
from auto_annotation_tool.synthetic_plates.grammar import generate_number,canonical_hash
from auto_annotation_tool.synthetic_plates.profiles import combinations
from auto_annotation_tool.synthetic_plates.batch import generate_batch,verify_dataset,_write_sample
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile,preview_augmentation_image

@pytest.mark.parametrize('geometry,a,field,center,pl',[
 ('car_single',30,[7,7,40,100],[27,35],[13.5,70]),
 ('car_double',30,[7,7,40,100],[27,35],[13.5,70]),
 ('car_reduced',30,[7,7,40,100],[27,35],[13.5,70]),
 ('motorcycle',26,[7,7,35,70],[24.5,28],[11,49]),
 ('moped',22.5,[7,7,30,55],[22,22],[8.5,37])])
def test_twelve_regular_upright_stars_and_fig8_dimensions(geometry,a,field,center,pl):
    s=eu.symbol_geometry(geometry)
    assert s['field_mm']==field and s['circle_center_mm']==center and s['pl_origin_mm']==pl
    centers=np.asarray(s['star_centers_mm'])
    assert len(centers)==12 and len(s['stars'])==12
    assert np.allclose(np.linalg.norm(centers-center,axis=1),a/2)
    assert np.allclose(np.linalg.norm(np.roll(centers,-1,axis=0)-centers,axis=1),a*math.sin(math.pi/12))
    base=None
    for c,star in zip(centers,s['stars']):
        points=np.asarray(star)-c
        assert points.shape==(10,2)
        radii=np.linalg.norm(points,axis=1)
        assert np.allclose(radii[::2],radii[0]) and np.allclose(radii[1::2],radii[1])
        assert radii[1]/radii[0]==pytest.approx((3-math.sqrt(5))/2)
        assert np.ptp(points[:,0])==pytest.approx(a/6)
        assert points[0,0]==pytest.approx(0,abs=1e-12) and points[0,1]==pytest.approx(-radii[0])
        if base is not None:assert np.allclose(points,base)
        base=points
    p=np.asarray(s['p_contours'][0]);l=np.asarray(s['l_contours'][0])
    assert np.ptp(p[:,0])==pytest.approx(13.5) and np.ptp(p[:,1])==20
    assert np.ptp(l[:,0])==11.25 and s['l_offset_mm']+np.ptp(l[:,0])==27

def test_exact_star_coverage_keeps_area_at_different_pixel_phases():
    star=eu.regular_star([10,10],5)
    x=np.asarray(star)
    exact=abs(np.dot(x[:,0],np.roll(x[:,1],-1))-np.dot(x[:,1],np.roll(x[:,0],-1)))/2
    for dx,dy in [(0,0),(.13,.37),(.43,.71)]:
        points=x+[dx,dy];mask=eu.coverage_mask([points],(32,32))
        assert abs(float(mask.sum())/255-exact)<.025
        assert np.any((mask>0)&(mask<255))
        yy,xx=np.nonzero(mask)
        assert xx.min()>=math.ceil(points[:,0].min()-.5)
        assert xx.max()<=math.floor(points[:,0].max()+.5)

def test_symbol_tile_cache_is_bounded_and_immutable():
    assert eu._cached_tile.cache_info().maxsize==64
    star=tuple(tuple(v) for v in eu.regular_star([10,10],5))
    tile=eu._cached_tile((star,),(32,32))
    assert tile.nbytes==1024 and not tile.flags.writeable

@pytest.mark.parametrize('scale',[1,2,8])
def test_other_sampling_modes_keep_character_references(scale):
    old=render_clean('WI1234','ordinary',geometry='moped',quality={'supersampling':scale},eu_symbol_version=eu.LEGACY_VERSION)
    new=qualify(render_clean('WI1234','ordinary',geometry='moped',quality={'supersampling':scale}))
    assert old.reference['glyphs']==new.reference['glyphs']
    assert all(np.array_equal(a,b) for a,b in zip(old.masks,new.masks))
    assert new.reference['rasterization']['supersampling']==scale

@pytest.mark.parametrize('geometry,category',combinations())
def test_symbol_change_preserves_all_character_masks_and_only_changes_field(geometry,category):
    text=generate_number(category,random.Random(11),geometry=geometry).text
    old=render_clean(text,category,geometry=geometry,eu_symbol_version=eu.LEGACY_VERSION)
    new=qualify(render_clean(text,category,geometry=geometry))
    assert new.reference['glyphs']==old.reference['glyphs']
    assert all(np.array_equal(a,b) for a,b in zip(old.masks,new.masks))
    assert new.reference['plate_quad']==old.reference['plate_quad']
    assert new.reference['text']==text and len(new.reference['glyphs'])==len(text)
    assert new.reference['renderer_version']==RENDERER_VERSION=='pl_procedural_ss_v2'
    assert new.reference['source_recipe']['eu_symbol']['version']==eu.VERSION
    assert canonical_hash(old.reference['source_recipe'])!=canonical_hash(new.reference['source_recipe'])
    x,y,w,h=eu.symbol_geometry(geometry)['field_mm']
    pts=np.array([[[x*4,y*4],[(x+w)*4,(y+h)*4]]],np.float64)
    q=cv2.perspectiveTransform(pts,np.asarray(new.reference['image_preparation']['source_to_crop']))[0]
    x0,y0=np.floor(q.min(axis=0)).astype(int)-2;x1,y1=np.ceil(q.max(axis=0)).astype(int)+3
    different=np.any(new.image!=old.image,axis=2)
    assert different.any()
    different[max(0,y0):y1,max(0,x0):x1]=False
    assert not different.any()

def test_new_png_and_batch_receipts_are_versioned(tmp_path):
    cfg=dict(counts={'ordinary':1},seed=71,clean_percent=100,render_quality={'supersampling':4})
    result=generate_batch(tmp_path,'EU',cfg);root=Path(result['path'])
    verify_dataset(root)
    manifest=json.loads((root/'procedural_manifest.json').read_text('utf-8'))
    assert manifest['config']['eu_symbol_version']==eu.VERSION
    assert 'eu_symbol_fig8_v2.json' in manifest['config']['environment']['assets']
    row=json.loads((root/'metadata_manifest.json').read_text('utf-8'))['items'][0]
    ref=row['synthetic_reference']
    actual=render_clean(row['text'],row['category'],seed=ref['seed'])
    assert np.array_equal(cv2.imread(str(root/row['image_path'])),actual.image)
    assert len((root/row['label_path']).read_text('utf-8').splitlines())==len(row['text'])

def test_effect_editor_uses_the_same_symbol_version(tmp_path):
    base=render_clean('WI1234','ordinary',geometry='motorcycle')
    row=_write_sample(tmp_path,'plate',base)
    (tmp_path/'data.yaml').write_text('names: '+json.dumps(list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'))+'\n','utf-8')
    recipe=dict(text='WI1234',category='ordinary',seed=0,geometry='motorcycle',quality={'supersampling':4},eu_symbol_version=eu.VERSION)
    (tmp_path/'metadata_manifest.json').write_text(json.dumps(dict(items=[dict(row,plate_layout_gt='two_row',procedural_preview=recipe)])),'utf-8')
    p=AugmentationProfile(task_target='char',randomness_mode='fixed',rotation_limit=2,perspective_horizontal=.03)
    effect=with_effects(base,p,8)
    ok,message,preview=preview_augmentation_image(tmp_path/row['image_path'],p,sample_seed=8)
    assert ok,message
    assert np.array_equal(preview['augmented_rgb'],cv2.cvtColor(effect.image,cv2.COLOR_BGR2RGB))
