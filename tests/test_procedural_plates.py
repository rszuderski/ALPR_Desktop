"""Scoped contract checks, with independent statutory examples."""
import copy
import json
import random
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from auto_annotation_tool.synthetic_plates.grammar import (
    ALPHABET,CATEGORIES,SUFFIX_LETTERS,families,generate_number,plan_numbers,prefixes,validate,
)
from auto_annotation_tool.synthetic_plates.render import render_clean,with_effects,qualify,tight_box
from auto_annotation_tool.synthetic_plates.batch import generate_batch,verify_dataset,sha
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile


@pytest.mark.parametrize("category,text",[
    ("ordinary","WI00001"),("ordinary","WI0001A"),("ordinary","WI001AC"),
    ("ordinary","WI1A001"),("ordinary","WI1AC01"),
    ("ordinary","WPIA001"),("ordinary","WPI01AC"),("ordinary","WPI1A01"),
    ("ordinary","WPI01A1"),("ordinary","WPI1AC1"),("ordinary","WPIAC01"),
    ("ordinary","WPI00001"),("ordinary","WPI0001A"),("ordinary","WPI001AC"),
    ("ordinary","DB12345"),("ordinary","CCH12345"),("ordinary","CCE12345"),("ordinary","CCM12345"),
    ("ordinary","DWW12345"),("ordinary","LVB12345"),("ordinary","ONX12345"),
    ("ordinary","STR12345"),("ordinary","STN12345"),("ordinary","NOZ12345"),("ordinary","NOP12345"),
    ("historic","WI01A"),("historic","WI001"),("historic","WPI1A"),("historic","WPI01"),("historic","WPIA1"),
    ("individual","W0BIO"),("individual","W0BI0"),("individual","W0B1O"),("individual","W0B10"),
    ("individual","A9DOMY"),("individual","I0DOM1"),("individual","V0DO1Y"),("individual","J0DO12"),
    ("individual","W0RADIO"),("individual","W0RADI0"),("individual","W0RAD1O"),("individual","W0RAD10"),
])
def test_official_positive_examples(category,text):
    assert validate(text,category).text==text


@pytest.mark.parametrize("category,text",[
    ("ordinary","1WI2345"),("ordinary","ZZZ12345"),("ordinary","ZWI12345"),
    ("ordinary","AF12345"), # second province series not asserted as currently issued
    ("ordinary","WI00000"),("ordinary","WI0000A"),("ordinary","WI000AC"),
    ("ordinary","WI0A123"),("ordinary","WI1A000"),("ordinary","WI1AC00"),
    ("ordinary","WI0001B"),("ordinary","WI0001D"),("ordinary","WI0001I"),
    ("ordinary","WI0001O"),("ordinary","WI0001Z"),("ordinary","WI0001Q"),
    ("ordinary","WI1Ą001"),("ordinary","wi12345"),("ordinary","WI 12345"),
    ("historic","WI12345"),("historic","WI00A"),("historic","WPI0A"),
    ("historic","WI01Z"),("individual","10BIO"),("individual","Q0BIO"),
    ("individual","W012A"),("individual","W0B123"),("individual","W0R1DIO"),
    ("individual","W0ABCDE"),("individual","W0BAD"),("individual","W0DOM!"),
])
def test_independent_negative_examples(category,text):
    with pytest.raises(ValueError):validate(text,category)
    with pytest.raises(ValueError):render_clean(text,category)  # manual preview same gate


@pytest.mark.parametrize("category,expected",zip(CATEGORIES,(14,5,12)))
def test_thousand_numbers_and_every_family(category,expected):
    rng=random.Random(632);seen=set()
    fs=families(category);assert len(fs)==expected
    for i in range(1000):
        n=generate_number(category,rng,family=fs[i%len(fs)]["id"]);seen.add(n.family)
        assert n.text[0].isalpha() and n.text[0].isascii() and "Q" not in n.text
        if category=="historic":assert len(n.text)==5
        if category!="individual":
            assert not set(n.suffix)&set("BDIOZ")
            for group in __import__("re").findall(r"\d+",n.suffix):assert int(group)>0
    assert len(seen)==expected


def test_every_territorial_prefix_and_dictionary_links():
    assert len(prefixes())==437
    for prefix,row in prefixes().items():
        assert prefix[0]==row["province_letters"][0]
        assert prefix[1:] in row["suffixes"]
        assert validate(prefix+"12345","ordinary").prefix==prefix
    assert prefixes()["DWW"]["county"]=="wrocławski"
    assert prefixes()["LVB"]["county"]=="lubelski"
    assert prefixes()["ONX"]["county"]=="nyski"
    assert prefixes()["CCM"]["county"]=="chełmiński"
    assert prefixes()["STN"]["county"]=="tarnogórski"
    assert prefixes()["NOP"]["county"]=="olsztyński"


def test_finite_targeting_and_seed():
    config=dict(ordinary=20,historic=10,individual=10)
    a,report=plan_numbers(config,42,mode="targeted",targets={"B":8,"Q":20})
    b,_=plan_numbers(config,42,mode="targeted",targets={"B":8,"Q":20})
    assert a==b and len(set(n.text for n in a))==40
    assert report["unreachable"]=={"Q":20}
    assert report["planned_characters"]["B"]>=8
    assert {c:sum(n.category==c for n in a) for c in config}==config
    with pytest.raises(ValueError):plan_numbers({"ordinary":1},1,allowed_prefixes={"ordinary":["WXY"]})
    with pytest.raises(ValueError):plan_numbers({"ordinary":1},1,mode="balanced")
    _,suffix=plan_numbers({"ordinary":5},2,mode="targeted",targets={"B":5},target_scope="suffix")
    assert suffix["unreachable"]=={"B":5} and suffix["unmet"]=={"B":5}


@pytest.mark.parametrize("category,text",[("ordinary","WI11111"),("historic","WI01A"),("individual","W0BIO")])
def test_exact_render_and_glyph_derived_boxes(category,text):
    s=qualify(render_clean(text,category));repeat=render_clean(text,category)
    assert s.image.shape==(64,256,3) and np.array_equal(s.image,repeat.image)
    assert len(s.masks)==len(text)
    for g,m in zip(s.reference["glyphs"],s.masks):
        assert g["bbox"]==tight_box(m)
        assert g["class_id"]==ALPHABET.index(g["character"])
    if category=="historic":
        assert s.raw_image[50,1000,1]>150 and s.raw_image[50,1000,2]>150


def test_dimension_lines_do_not_remove_a_leg_or_change_dimensioned_f():
    from auto_annotation_tool.synthetic_plates.render import assets,_shapes
    mask=np.zeros((321,201),np.uint8)
    _shapes(mask,assets()["glyphs"]["A"]["contours"],4)
    # Independent material points: BOTH feet, top and bar; open lower counter.
    assert mask[75*4,5*4] and mask[75*4,42*4] and mask[4,23*4]
    assert mask[60*4,23*4] and not mask[75*4,23*4]
    mask[:]=0;_shapes(mask,assets()["glyphs"]["F"]["contours"],4)
    assert mask[40*4,37*4] and not mask[40*4,40*4]


@pytest.mark.parametrize("work_area",["auto","original"])
def test_effects_and_masks_share_warp(work_area):
    from auto_annotation_tool.training.dataset_augmentation import _warp_mz_raster
    base=render_clean("WA001AC","ordinary",quality={"supersampling":1})
    p=AugmentationProfile(task_target="char",rotation_limit=2,geometry_scale=.85,
        mz_work_area_mode=work_area,perspective_horizontal=.03,plate_reflect_curve_strength=.12)
    effect=qualify(with_effects(base,p,3))
    for original,mask,g in zip(base.masks,effect.masks,effect.reference["glyphs"]):
        expected=_warp_mz_raster(original,effect.reference["geometry"],effect.image.shape[1::-1])
        assert np.array_equal(expected,mask) and g["bbox"]==tight_box(expected)


def test_whole_sample_rejection_preserves_latent_references():
    base=render_clean("WA001AC","ordinary")
    effect=copy.deepcopy(base);effect.image[:]=0
    with pytest.raises(ValueError,match="kontrast|zasłonięcie"):qualify(effect)
    effect.image=np.random.default_rng(42).integers(0,256,effect.image.shape,dtype=np.uint8)
    with pytest.raises(ValueError,match="kontrast|zasłonięcie"):qualify(effect)
    assert len(effect.reference["glyphs"])==7
    with pytest.raises(ValueError):
        with_effects(base,AugmentationProfile(task_target="char",mz_work_area_mode="original",geometry_scale=1.8),3)


def test_stream_cancel_resume_reuse_and_train_only(tmp_path):
    stop=threading.Event()
    cfg=dict(counts=dict(ordinary=3,historic=3,individual=3),seed=3,clean_percent=100)
    def progress(_):stop.set()
    paused=generate_batch(tmp_path,"Batch",cfg,cancel=stop,progress=progress)
    assert paused["state"]=="paused" and not (Path(paused["path"])/"data.yaml").exists()
    stop.clear()
    ready=generate_batch(tmp_path,"Batch",cfg,cancel=stop)
    root=Path(ready["path"]);assert verify_dataset(root)["train"]==9
    before={str(p.relative_to(root)):sha(p) for p in root.rglob("*") if p.is_file()}
    assert generate_batch(tmp_path,"Batch",cfg)["reused"]
    assert before=={str(p.relative_to(root)):sha(p) for p in root.rglob("*") if p.is_file()}
    from auto_annotation_tool.training.source_inventory import build_source_inventory,validate_inventory
    inv=build_source_inventory(root,role="char");validate_inventory(inv,role="character")
    assert inv["status"]=="complete" and not inv["source_scene_hashes"] and len(inv["procedural_root_hashes"])==9
    metadata=json.loads((root/"metadata_manifest.json").read_text("utf-8"))
    row=metadata["items"][0]
    from auto_annotation_tool.synthetic_plates.provenance import require_train
    with pytest.raises(ValueError,match="TRAIN"):require_train(row,"val")
    from auto_annotation_tool.registry.source_purpose import require_records_allowed
    with pytest.raises(ValueError,match="TRAIN"):
        require_records_allowed([dict(row,split="val")],workspace=tmp_path/"empty_workspace")


def test_duplicate_variants_do_not_leave_orphan_files(tmp_path):
    result=generate_batch(tmp_path,"Repeat",dict(counts={"ordinary":1},seed=9,clean_percent=0,variants=2,
                                               effects={"randomness_mode":"fixed"}))
    assert result["summary"]["images"]==1 and result["summary"]["rejected"]==1
    assert verify_dataset(result["path"])["train"]==1


def test_full_effect_recipe_can_resume_from_json(tmp_path):
    from dataclasses import asdict
    config=dict(counts={"ordinary":2},seed=71,clean_percent=100,
                effects=asdict(AugmentationProfile(task_target="char").normalized()),
                context={"project":"","iteration":0})
    stop=threading.Event()
    paused=generate_batch(tmp_path,"Resume",config,cancel=stop,progress=lambda _:stop.set())
    saved=json.loads((Path(paused["path"])/"generation_config.json").read_text("utf-8"))
    result=generate_batch(tmp_path,"Resume",saved)
    assert result["summary"]["images"]==2


def test_invalid_budgets_are_not_silently_truncated():
    with pytest.raises(ValueError):plan_numbers({"ordinary":-1,"historic":2},0)
    with pytest.raises(ValueError):plan_numbers({"ordinary":1.5},0)
    with pytest.raises(ValueError):plan_numbers({"unknown":1},0)
    with pytest.raises(ValueError):plan_numbers({"ordinary":2},0,targets={"A":-1})


def test_interrupted_journal_tail_is_preserved_and_resumed(tmp_path):
    stop=threading.Event()
    cfg=dict(counts={"ordinary":2},seed=88,clean_percent=100)
    paused=generate_batch(tmp_path,"Interrupted",cfg,cancel=stop,progress=lambda _:stop.set())
    path=Path(paused["path"])
    with (path/"generation_journal.jsonl").open("ab") as f:f.write(b'{"request_id":')
    ready=generate_batch(tmp_path,"Interrupted",cfg)
    assert verify_dataset(ready["path"])["train"]==2
    fragments=list(Path(ready["path"]).glob("uncommitted_tail_*.bin"))
    assert len(fragments)==1 and fragments[0].read_bytes()==b'{"request_id":'


def test_unaccepted_v1_glyphs_cannot_reenter_training():
    from auto_annotation_tool.synthetic_plates.provenance import make_root,validate_root
    recipe=dict(text="WI12345",category="ordinary",seed=1,profile_version="pl_20261210",
        renderer_version="pl_procedural_v1",glyph_version="pl_official_digitisation_v1",assets_sha256="1"*64)
    with pytest.raises(ValueError,match="glifów v2"):validate_root(make_root(recipe))
