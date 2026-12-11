import csv
import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path
import pytest
from PIL import Image
from auto_annotation_tool.ranking.research_dataset import DatasetPackage, upgrade_reference_package


def pack_fixture(tmp_path, *, orientation=1, with_crops=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (40, 30), "#734923")
    exif = Image.Exif(); exif[274] = orientation
    data = io.BytesIO(); image.save(data, format="JPEG", exif=exif); original = data.getvalue()
    sha = hashlib.sha256(original).hexdigest()
    size = [30, 40] if orientation in (6, 8) else [40, 30]
    crop = io.BytesIO(); Image.new("RGB", (20, 10), "white").save(crop, format="PNG")
    crop_bytes = crop.getvalue()
    plates = [{"plate_id":"p1","source_file_sha256":sha,"source_annotation_id":"ann1",
               "ground_truth_text":"A","decision":"approved","crop_file":"images/p1.png",
               "crop_sha256":hashlib.sha256(crop_bytes).hexdigest(),
               "characters":[{"character":"A","bbox":[1,1,10,9],"reading_index":1,"reading_row":1,"reading_col":1}]}]
    scenes = [{"sha256":sha,"file":"DAY/scene.jpg","domain":"DAY",
               "image":{"oriented_size":size,"exif_orientation":orientation},
               "plates":[{"plate_id":"p1","source_annotation_id":"ann1","bbox":[1,1,20,10],
                          "quad":[[1,1],[20,1],[20,10],[1,10]],"pose_eligible":True,
                          "ocr_eligible":True,"ground_truth_text":"A","text_decision":"approved"}]}]
    contents = {"scenes/DAY/scene.jpg":original, "gt/scoring_reference.json":json.dumps(scenes).encode(),
                "gt/included_plates.json":json.dumps(plates).encode()}
    path=tmp_path/"fixture.zip"
    write_legacy(path, contents)
    root=tmp_path/"frozen";(root/"images").mkdir(parents=True);(root/"images/p1.png").write_bytes(crop_bytes)
    return path, root, contents


def write_legacy(path, contents, *, extra=None, wrong_sha=False):
    manifest=io.StringIO();writer=csv.DictWriter(manifest,fieldnames=["entry","sha256","bytes"]);writer.writeheader()
    for name,data in contents.items():
        writer.writerow({"entry":name,"sha256":"0"*64 if wrong_sha and name.startswith("scenes/") else hashlib.sha256(data).hexdigest(),"bytes":len(data)})
    with zipfile.ZipFile(path,"w") as z:
        for name,data in contents.items():z.writestr(name,data)
        z.writestr("MANIFEST_SHA256.csv",manifest.getvalue())
        if extra:z.writestr(*extra)


@pytest.mark.parametrize("orientation",[1,6,8])
def test_portable_roundtrip_keeps_original_and_native_gt_bytes(tmp_path,orientation):
    original,crops,contents=pack_fixture(tmp_path/"source",orientation=orientation)
    package=DatasetPackage(original)
    assert package.counts==dict(images=1,plates=1,pose_eligible=1,ocr_eligible=1,unreadable=0,characters=1)
    assert package.crop("p1") is None and package.missing_crops==["p1"]
    package.close()
    first=upgrade_reference_package(original,tmp_path/"different/moved.alprdataset",crop_root=crops)
    second=upgrade_reference_package(first,tmp_path/"third/again.alprdataset")
    for target in (first,second):
        p=DatasetPackage(target)
        assert p.crop("p1").size==(20,10)
        assert p.image(p.scenes[0]["sha256"]).size==((30,40) if orientation in (6,8) else (40,30))
        assert all(p.bytes(name)==data for name,data in contents.items())
        p.close()


@pytest.mark.parametrize("name",["../escape.txt","C:/file.txt","a\\b.txt","%252e%252e/x","CON.txt","a/../b","a//b"])
def test_rejects_unsafe_paths_without_extraction(tmp_path,name):
    path,_,contents=pack_fixture(tmp_path)
    contents[name]=b"unsafe"
    write_legacy(path,contents)
    with pytest.raises(ValueError):DatasetPackage(path)
    assert not (tmp_path.parent/"escape.txt").exists()


def test_sha_and_undeclared_entries_rejected(tmp_path):
    path,_,contents=pack_fixture(tmp_path)
    write_legacy(path,contents,wrong_sha=True)
    with pytest.raises(ValueError,match="SHA"):DatasetPackage(path)
    write_legacy(path,contents,extra=("undeclared.txt",b"x"))
    with pytest.raises(ValueError,match="manifest"):DatasetPackage(path)


def test_duplicate_windows_name_and_symlink_rejected(tmp_path):
    path,_,contents=pack_fixture(tmp_path)
    write_legacy(path,contents,extra=("SCENES/day/SCENE.jpg",b"duplicate"))
    with pytest.raises(ValueError,match="Duplicate"):DatasetPackage(path)
    link=zipfile.ZipInfo("link");link.create_system=3;link.external_attr=(stat.S_IFLNK|0o777)<<16
    write_legacy(path,contents,extra=(link,b"outside"))
    with pytest.raises(ValueError,match="Links"):DatasetPackage(path)


def test_reference_conflict_and_future_schema_fail_closed(tmp_path):
    path,crops,contents=pack_fixture(tmp_path)
    records=json.loads(contents["gt/included_plates.json"]);records[0]["source_file_sha256"]="0"*64
    contents["gt/included_plates.json"]=json.dumps(records).encode();write_legacy(path,contents)
    with pytest.raises(ValueError,match="reference"):DatasetPackage(path)
    path,crops,_=pack_fixture(tmp_path/"new")
    output=upgrade_reference_package(path,tmp_path/"version.alprdataset",crop_root=crops)
    with zipfile.ZipFile(output) as z:items={n:z.read(n) for n in z.namelist()}
    m=json.loads(items["package_manifest.json"]);m["schema_version"]=2
    items["package_manifest.json"]=json.dumps(m).encode()
    with zipfile.ZipFile(output,"w") as z:
        for n,b in items.items():z.writestr(n,b)
    with pytest.raises(ValueError,match="version"):DatasetPackage(output)


def test_no_overwrite_or_partial_package_after_wrong_crop(tmp_path):
    path,crops,_=pack_fixture(tmp_path)
    (crops/"images/p1.png").write_bytes(b"changed")
    dest=tmp_path/"result.alprdataset"
    with pytest.raises(ValueError,match="SHA"):
        upgrade_reference_package(path,dest,crop_root=crops)
    assert not dest.exists() and not list(tmp_path.glob("*.tmp"))
    dest.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):upgrade_reference_package(path,dest)
    assert dest.read_bytes()==b"preserve"


def test_negative_unreadable_and_pose_exception_are_distinct(tmp_path):
    path,_,contents=pack_fixture(tmp_path)
    scenes=json.loads(contents["gt/scoring_reference.json"]);plates=json.loads(contents["gt/included_plates.json"])
    scenes[0]["plates"][0].update(ground_truth_text=None,ocr_eligible=False,pose_eligible=False,text_decision="excluded_unreadable")
    plates[0].update(ground_truth_text=None,decision="excluded_unreadable",characters=[])
    contents["gt/scoring_reference.json"]=json.dumps(scenes).encode();contents["gt/included_plates.json"]=json.dumps(plates).encode()
    write_legacy(path,contents);p=DatasetPackage(path)
    assert p.counts["plates"]==1 and p.counts["pose_eligible"]==0 and p.counts["unreadable"]==1 and p.counts["ocr_eligible"]==0
    p.close()
    scenes[0]["plates"]=[];contents["gt/scoring_reference.json"]=json.dumps(scenes).encode();contents["gt/included_plates.json"]=b"[]"
    write_legacy(path,contents);p=DatasetPackage(path)
    assert p.counts["images"]==1 and p.counts["plates"]==0
    p.close()



def test_characteristics_are_computed_in_source_pixels_and_missing_population_is_na(tmp_path):
    path, _, contents = pack_fixture(tmp_path)
    package = DatasetPackage(path)
    try:
        value = package.characteristics()
        assert value['bbox_height_px'] == {'n': 1, 'min': 9, 'median': 9, 'max': 9}
        assert value['bbox_area_px2']['median'] == 171
        assert value['bbox_height_histogram'] == {'<16': 1, '16-31': 0, '32-63': 0, '64+': 0}
        assert value['selection_method'] == value['acquisition_origin'] == 'UNKNOWN'
        assert value['source_files']['gt/scoring_reference.json'] == hashlib.sha256(contents['gt/scoring_reference.json']).hexdigest()
    finally:
        package.close()
    scenes = json.loads(contents['gt/scoring_reference.json']); scenes[0]['plates'] = []
    contents['gt/scoring_reference.json'] = json.dumps(scenes).encode(); contents['gt/included_plates.json'] = b'[]'
    write_legacy(path, contents)
    package = DatasetPackage(path)
    try:
        value = package.characteristics()
        assert value['negative_scenes'] == 1
        assert value['bbox_height_px'] == {'n': 0, 'min': None, 'median': None, 'max': None}
    finally:
        package.close()
