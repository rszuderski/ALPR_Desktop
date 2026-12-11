"""Streaming, resumable TRAIN material and additive native YOLO composition."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import time
import sys

import cv2
import numpy as np
import yaml

from .grammar import ALPHABET,ASSETS,canonical_hash,plan_numbers
from .provenance import make_root
from .render import RENDERER_VERSION,render_clean,with_effects,qualify,yolo_box,render_quality
from .profiles import DEFAULT_GEOMETRY,canonical_entries
from .eu_symbol import VERSION as EU_VERSION,recipe as eu_recipe


def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    with temp.open("wb") as f:f.write(data);f.flush();os.fsync(f.fileno())
    temp.replace(path)


def json_bytes(data):
    return (json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def environment():
    versions={"python":sys.version.split()[0]}
    for package in ("numpy","opencv-python","Pillow","albumentations"):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    return dict(versions=versions,assets={p.name:sha(p) for p in ASSETS.glob("*.json")},
                generator_modules={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")},
                renderer_sha256=sha(Path(__file__).with_name("render.py")),
                effects_sha256=sha(Path(__file__).parents[1]/"training/dataset_augmentation.py"))


def _write_sample(root,stem,sample,folder="images/train",reject_hashes=()):
    qualify(sample)
    image=f"{folder}/{stem}.png"
    label=(f"labels/train/{stem}.txt" if folder=="images/train" else f"procedural_sources/{stem}.txt")
    ok,encoded=cv2.imencode(".png",sample.image)
    if not ok:raise ValueError("Nie udało się zakodować obrazu.")
    if hashlib.sha256(encoded.tobytes()).hexdigest() in reject_hashes:
        raise ValueError("Identyczny raster już występuje w tej partii.")
    lines=[" ".join([str(g["class_id"]),*[f"{v:.9f}" for v in yolo_box(g["bbox"],sample.image.shape[1::-1])]])
           for g in sample.reference["glyphs"]]
    atomic(root/image,encoded.tobytes());atomic(root/label,("\n".join(lines)+"\n").encode())
    return dict(image_path=image,label_path=label,image_sha256=sha(root/image),label_sha256=sha(root/label))


def _journal(root):
    path=root/"generation_journal.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():yield json.loads(line)


def _append(root,row):
    with (root/"generation_journal.jsonl").open("a",encoding="utf-8",newline="\n") as f:
        f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())


def _recover_uncommitted_tail(root):
    """Only an unfinished last write may be removed; preserve its exact bytes."""
    path=root/"generation_journal.jsonl"
    if not path.exists():return
    with path.open("rb") as stream:
        stream.seek(0,2);size=stream.tell()
        if not size:return
        stream.seek(size-1)
        if stream.read(1)==b"\n":return
        start=size;tail=b""
        while start and b"\n" not in tail:
            length=min(65536,start);start-=length;stream.seek(start);tail=stream.read(length)+tail
            if len(tail)>8*1024*1024:raise ValueError("Nie można bezpiecznie rozliczyć końca dziennika.")
        boundary=tail.rfind(b"\n")+1
        fragment=tail[boundary:];offset=start+boundary
    atomic(root/("uncommitted_tail_"+hashlib.sha256(fragment).hexdigest()[:16]+".bin"),fragment)
    with path.open("r+b") as stream:stream.truncate(offset);stream.flush();os.fsync(stream.fileno())


def _metadata_rows(root):
    seen_sources=set()
    for entry in _journal(root):
        if entry["status"]!="accepted":continue
        yield entry["item"]
        row=entry.get("source_item")
        if row and row["image_path"] not in seen_sources:
            seen_sources.add(row["image_path"]);yield row


def _stream_manifest(path,header,key,rows):
    """Keep a single reference in RAM, even for a large completed batch."""
    temp=path.with_name(path.name+".tmp")
    with temp.open("w",encoding="utf-8",newline="\n") as stream:
        stream.write("{")
        for name,value in header.items():
            stream.write(json.dumps(name)+":")
            json.dump(value,stream,ensure_ascii=False,allow_nan=False)
            stream.write(",")
        stream.write(json.dumps(key)+":[")
        first=True
        for row in rows:
            if not first:stream.write(",\n")
            json.dump(row,stream,ensure_ascii=False,allow_nan=False,separators=(",",":"));first=False
        stream.write("]}\n");stream.flush();os.fsync(stream.fileno())
    temp.replace(path)


def _summary(root,plan,config):
    bases=set();origins=Counter();categories=Counter();chars=Counter();positions=Counter();reasons=Counter()
    base_categories=Counter();category_characters={};target_chars=Counter();geometry_counts=Counter();combination_counts=Counter()
    for record in _journal(root):
        if record["status"]=="rejected":reasons[f"{record['category']}: {record['reason']}"]+=1;continue
        row=record["item"]
        if row["base_id"] not in bases:base_categories[row["category"]]+=1
        bases.add(row["base_id"]);origins[row["origin"]]+=1;categories[row["category"]]+=1
        chars.update(row["text"])
        geometry=row.get('geometry_id',DEFAULT_GEOMETRY)
        geometry_counts[geometry]+=1;combination_counts[geometry+'/'+row['category']]+=1
        target_chars.update(row["text"] if config.get("target_scope","number")=="number" else row["text"][len(row["synthetic_reference"]["prefix"]):])
        category_characters.setdefault(row["category"],Counter()).update(row["text"])
        for i,c in enumerate(row["text"]):positions[f"{row['category']}:{i}:{c}"]+=1
    return dict(base_plates=len(bases),base_categories=dict(base_categories),images=sum(origins.values()),
        origins=dict(origins),categories=dict(categories),characters={c:chars[c] for c in ALPHABET},
        category_characters={k:dict(v) for k,v in category_characters.items()},
        position_counts=dict(positions),rejections=dict(reasons),rejected=sum(reasons.values()),
        requested_categories=config["counts"],requested_entries=plan.get('requested_entries',[]),plan=plan,
        geometry_counts=dict(geometry_counts),combination_counts=dict(combination_counts),
        unmet_targets={c:max(0,n-target_chars[c]) for c,n in config.get("targets",{}).items() if n>target_chars[c]})


def _publish(root,final,plan,config,*,partial=False):
    stats=_summary(root,plan,config)
    if not stats["images"]:raise ValueError("Nie powstała żadna kwalifikowana próbka. Popraw parametry efektów.")
    # Metadata describes native image/label references, not a second registry.
    _stream_manifest(root/"metadata_manifest.json",dict(schema="alpr.dataset_metadata.v1",
        dataset_type="char_yolo_detect",origin_summary=stats,
        procedural_batch_id=canonical_hash(config),context=config.get("context",{})),"items",_metadata_rows(root))
    if stats["origins"].get("AUG_SYNTH"):
        _stream_manifest(root/"augmentation_manifest.json",dict(schema="alpr.augmentation.v1",
            stats=dict(completion_ok=True,generated=stats["origins"]["AUG_SYNTH"]),source_kind="procedural",procedural_batch=True),
            "generated_files",(r["augmentation"] for r in _journal(root) if r.get("augmentation")))
    atomic(root/"procedural_manifest.json",json_bytes(dict(schema="alpr.procedural_batch.v1",
        state="partial" if partial else "complete",batch_id=canonical_hash(config),config=config,summary=stats,
        metadata_sha256=sha(root/"metadata_manifest.json"),journal_sha256=sha(root/"generation_journal.jsonl"))))
    for s in ("train","val","test"):
        for kind in ("images","labels"):(root/kind/s).mkdir(parents=True,exist_ok=True)
    # No absolute YAML path; portable alongside the copied dataset.
    configuration=dict(train="images/train",val="images/val",test="images/test",nc=36,names=list(ALPHABET))
    verify_dataset(root,configuration=configuration)
    atomic(root/"data.yaml",yaml.safe_dump(configuration,allow_unicode=True,sort_keys=False).encode())
    root.rename(final)
    return dict(path=str(final),state="partial" if partial else "complete",summary=stats)


def generate_batch(parent,name,config,*,cancel=None,progress=None,publish_partial=False,backend=None):
    # Reuse the application's interprocess file lock. It has no daemon or
    # network side effects; one writer prevents conflicting journals/revisions.
    from alpr_worker.common import file_lock
    parent=Path(parent).resolve()
    from .backend import create_backend
    owned=backend is None
    backend=backend or create_backend(config.get('backend','cpu'))
    config=dict(config)
    try:
        expected=config.get('execution_backend')
        if expected is not None and expected!=backend.description:
            raise ValueError('Partia wymaga zapisanego urządzenia i wersji renderera. Nie zmieniono backendu ani istniejących obrazów.')
        config['execution_backend']=dict(backend.description)
        with file_lock(parent/".procedural_writer.lock"):
            return _generate_batch(parent,name,config,cancel=cancel,progress=progress,publish_partial=publish_partial,backend=backend)
    finally:
        if owned:backend.close()


def _generate_batch(parent,name,config,*,cancel=None,progress=None,publish_partial=False,backend=None):
    """Same recipe reuses or resumes; partial image/label pairs are never ready."""
    config=json.loads(json.dumps(config,ensure_ascii=False,allow_nan=False))
    expected_environment=config.pop("environment",None)
    config.setdefault("seed",0);config.setdefault("mode","random");config.setdefault("targets",{})
    config.setdefault("variants",1);config.setdefault("clean_percent",50);config.setdefault("effects",{})
    config["render_quality"]=render_quality(config.get("render_quality"))
    config.setdefault('eu_symbol_version',EU_VERSION)
    eu_recipe(config['eu_symbol_version'])
    if 'entries' in config:
        config['entries']=canonical_entries(config['entries'])
        config['counts']=dict(Counter({c:sum(r['count'] for r in config['entries'] if r['category']==c)
            for c in {r['category'] for r in config['entries']}}))
    if not 0<=int(config["clean_percent"])<=100 or not 1<=int(config["variants"])<=20:
        raise ValueError("Udział czystych tablic: 0–100%; warianty po efektach: 1–20.")
    if not re.fullmatch(r"[\w -]{1,80}",name) or name.endswith((".", " ")):
        raise ValueError("Nazwa zbioru: 1–80 liter, cyfr, spacji, '-' lub '_'.")
    env=environment()
    if expected_environment is not None and expected_environment!=env:
        raise ValueError("Zmienił się renderer, profil lub biblioteki. Nie można wznowić starej partii innym środowiskiem.")
    config["environment"]=env
    identity=canonical_hash(config);parent=Path(parent).resolve()
    final=parent/f"{name}_{identity[:12]}";root=parent/f".{name}_{identity[:12]}.pending"
    if final.exists():
        stored=read(final/"procedural_manifest.json")
        if stored["config"]!=config:raise ValueError("Istniejąca partia ma inną recepturę.")
        verify_dataset(final)
        return dict(path=str(final),state=stored["state"],summary=stored["summary"],reused=True)
    numbers,plan=plan_numbers(config["counts"],config["seed"],mode=config["mode"],targets=config["targets"],
        train_histogram=config.get("train_histogram"),allowed_prefixes=config.get("allowed_prefixes"),
        target_scope=config.get("target_scope","number"),entries=config.get('entries'))
    if root.exists() and not (root/"generation_config.json").exists() and any(root.iterdir()):
        raise ValueError("Katalog roboczy nie ma receptury tej partii. Nie zmieniono jego zawartości.")
    root.mkdir(parents=True,exist_ok=True)
    checkpoint=root/"generation_config.json"
    if checkpoint.exists() and read(checkpoint)!=config:raise ValueError("Nie można wznowić partii inną recepturą.")
    atomic(checkpoint,json_bytes(config))
    _recover_uncommitted_tail(root)
    for asset in ASSETS.glob("*.json"):
        if sha(asset)!=env["assets"][asset.name]:raise ValueError("Zasoby profilu zmieniły się podczas przygotowania.")
        atomic(root/"recipe_assets"/asset.name,asset.read_bytes())
    done=set();digests=set()
    for entry in _journal(root):
        done.add(entry["request_id"])
        if entry["status"]=="accepted":
            for row in (entry["item"],entry.get("source_item")):
                if not row:continue
                for key,digest in (("image_path","image_sha256"),("label_path","label_sha256")):
                    if sha(root/row[key])!=row[digest]:raise ValueError("Zmieniono pliki wznawianej partii.")
            digests.add(entry["item"]["image_sha256"])
    from ..training.dataset_augmentation import augmentation_profile_from_mapping
    effect_profile=augmentation_profile_from_mapping(config["effects"],target="char")
    started=time.perf_counter();processed=0;category_index=Counter()
    quotas={(r['geometry'],r['category']):r['count'] for r in plan['requested_entries']}
    total_requests=sum(round(n*int(config["clean_percent"])/100)+
        (n-round(n*int(config["clean_percent"])/100))*int(config["variants"]) for n in quotas.values())
    for i,number in enumerate(numbers):
        key=(number.geometry,number.category);category_index[key]+=1
        clean_count=round(quotas[key]*int(config["clean_percent"])/100)
        clean=category_index[key]<=clean_count
        requests=[0] if clean else list(range(1,int(config["variants"])+1))
        sample_seed=int(canonical_hash(dict(batch=identity,index=i))[:8],16) & 0x7fffffff
        if all(f"{i}:{v}" in done for v in requests):continue
        if cancel and cancel.is_set():
            return _publish(root,final,plan,config,partial=True) if publish_partial else dict(path=str(root),state="paused",summary=_summary(root,plan,config))
        base=qualify(render_clean(number.text,number.category,seed=sample_seed,quality=config["render_quality"],geometry=number.geometry,
                                 eu_symbol_version=config['eu_symbol_version'],backend=backend))
        recipe=dict(base.reference["source_recipe"],assets_sha256=canonical_hash(env["assets"]))
        proot=make_root(recipe);base_id="synth-"+proot["sha256"]
        source_item=None
        for variant in requests:
            request_id=f"{i}:{variant}"
            if request_id in done:continue
            if cancel and cancel.is_set():
                return _publish(root,final,plan,config,partial=True) if publish_partial else dict(path=str(root),state="paused",summary=_summary(root,plan,config))
            entry=dict(request_id=request_id,category=number.category,geometry_id=number.geometry)
            result=None
            try:
                result=base if not variant else with_effects(base,effect_profile,sample_seed+variant,cancel=cancel,backend=backend)
                qualify(result)
                stem=f"syn_{proot['sha256'][:24]}_{identity[:8]}_{variant:02d}"
                files=_write_sample(root,stem,result,reject_hashes=digests)
                digests.add(files["image_sha256"])
                item=dict(files,pid=stem,crop_id=stem,base_id=base_id,group_id=base_id,source_group_id=base_id,
                    text=number.text,plate_text=number.text,category=number.category,geometry_id=number.geometry,split="train",
                    material_origin="synthetic",origin="AUG_SYNTH" if variant else "SYNTH_GENERATED",
                    procedural_root=proot,provenance=dict(procedural_root=proot,material_origin="synthetic"),
                    synthetic_reference=result.reference,variant_index=variant,
                    plate_layout_gt=result.reference['plate_layout_gt'],image_preparation=result.reference["image_preparation"],
                    layout=dict(plate_layout_gt=result.reference['plate_layout_gt'],plate_text_reading_order=number.text,
                        row_count=result.reference['row_count'],character_rows=[g['reading_row'] for g in result.reference['glyphs']]))
                entry.update(status="accepted",item=item)
                if variant:
                    if source_item is None:
                        src=_write_sample(root,"base_"+proot["sha256"][:24],base,folder="procedural_sources")
                        source_item=dict(src,procedural_root=proot,split="train",material_origin="synthetic",
                                         origin="SYNTH_GENERATED",base_id=base_id,reference_only=True)
                    entry["source_item"]=source_item
                    entry["augmentation"]=dict(image=files["image_path"],label=files["label_path"],
                        source_image=source_item["image_path"],source_label=source_item["label_path"],
                        source_image_sha256=source_item["image_sha256"],source_label_sha256=source_item["label_sha256"],
                        output_image_sha256=files["image_sha256"],output_label_sha256=files["label_sha256"],
                        procedural_root=proot,origin="AUG_SYNTH",seed=sample_seed+variant,
                        geometry=result.reference["geometry"])
            except InterruptedError:
                return _publish(root,final,plan,config,partial=True) if publish_partial else dict(path=str(root),state="paused",summary=_summary(root,plan,config))
            except (ValueError,MemoryError) as exc:
                entry.update(status="rejected",reason=str(exc),text=number.text,procedural_root=proot,
                    variant_index=variant,effect_seed=sample_seed+variant,latent_reference=base.reference,
                    result_reference=result.reference if result is not None else None)
            _append(root,entry);processed+=1
            if progress:progress(dict(completed=len(done)+processed,total=total_requests,category=number.category,
                                     status=entry["status"],reason=entry.get("reason","")))
    result=_publish(root,final,plan,config)
    result["elapsed_seconds"]=time.perf_counter()-started
    return result


def verify_dataset(root,*,configuration=None):
    root=Path(root);cfg=configuration or yaml.safe_load((root/"data.yaml").read_text("utf-8-sig"))
    names=cfg.get("names");names=[names[k] for k in sorted(names,key=lambda x:int(x))] if isinstance(names,dict) else names
    if list(map(str,names or []))!=list(ALPHABET) or cfg.get("kpt_shape"):raise ValueError("Dataset nie ma obowiązującej mapy 36 klas MZ.")
    receipt=read(root/"procedural_manifest.json") if (root/"procedural_manifest.json").is_file() else {}
    if receipt.get("metadata_sha256") and not (root/"procedural_composition.json").exists():
        if sha(root/"metadata_manifest.json")!=receipt["metadata_sha256"] or sha(root/"generation_journal.jsonl")!=receipt["journal_sha256"]:
            raise ValueError("Manifest lub dziennik partii został zmieniony.")
        rows=_metadata_rows(root)
    else:
        rows=iter(read(root/"metadata_manifest.json")["items"])
    counts=Counter()
    declared=set()
    from .provenance import require_train
    for row in rows:
        image=root/row["image_path"];label=root/row["label_path"]
        if not image.resolve().is_relative_to(root.resolve()) or not label.resolve().is_relative_to(root.resolve()):
            raise ValueError("Ścieżka próbki wychodzi poza dataset.")
        if row.get("procedural_root"):
            require_train(row,row["split"])
            if sha(image)!=row["image_sha256"] or sha(label)!=row["label_sha256"]:raise ValueError("Zmiana obrazu lub etykiet syntetyka.")
        if row.get("reference_only"):continue
        declared.add(row["image_path"])
        arr=cv2.imdecode(np.fromfile(image,dtype=np.uint8),cv2.IMREAD_COLOR)
        if arr is None:raise ValueError("Nie można odczytać obrazu: "+image.name)
        lines=[l.split() for l in label.read_text("utf-8").splitlines() if l.strip()]
        for line in lines:
            if len(line)!=5 or not 0<=int(line[0])<36:raise ValueError("Nieprawidłowa etykieta YOLO.")
            x,y,w,h=map(float,line[1:])
            # Existing native YOLO labels use six decimals; centre/size rounding
            # can move an edge by 0.0000005. Preserve those bytes, do not edit GT.
            tolerance=1e-8 if row.get("procedural_root") else 1e-6
            if not (w>0 and h>0 and x-w/2>=-tolerance and y-h/2>=-tolerance and x+w/2<=1+tolerance and y+h/2<=1+tolerance):
                raise ValueError("Ramka znaku wychodzi poza raster.")
        if row.get("procedural_root"):
            from .grammar import validate
            validate(row["text"],row["category"],geometry=row.get('geometry_id',DEFAULT_GEOMETRY))
            if "".join(ALPHABET[int(l[0])] for l in lines)!=row["text"]:raise ValueError("GT nie odpowiada klasom znaków.")
            h,w=arr.shape[:2]
            for line,g in zip(lines,row["synthetic_reference"]["glyphs"]):
                if not np.allclose(list(map(float,line[1:])),yolo_box(g["bbox"],(w,h)),atol=1e-8):
                    raise ValueError("Etykieta nie odpowiada zapisanej geometrii.")
        counts[row["split"]]+=1
    actual={p.relative_to(root).as_posix() for s in ("train","val","test") for p in (root/"images"/s).rglob("*") if p.is_file()}
    if actual!=declared:raise ValueError("Pliki datasetu nie odpowiadają manifestowi.")
    return dict(counts,total=sum(counts.values()))


def train_histogram(root):
    """No reading of VAL/TEST references to choose new synthetic content."""
    counts=Counter()
    for p in (Path(root)/"labels/train").rglob("*.txt"):
        for line in p.read_text("utf-8").splitlines():
            if line.strip():
                index=int(line.split()[0])
                if not 0<=index<36:raise ValueError("Nieprawidłowa klasa w TRAIN.")
                counts[ALPHABET[index]]+=1
    if not counts:raise ValueError("Brak etykiet TRAIN. Najpierw przygotuj rzeczywisty wariant w PZ1.")
    return dict(counts)


def compose_train(source,batch,destination,*,workspace=None,cancel=None,progress=None):
    from alpr_worker.common import file_lock
    with file_lock(Path(destination).resolve().parent/".procedural_writer.lock"):
        return _compose_train(source,batch,destination,workspace=workspace,cancel=cancel,progress=progress)


def _compose_train(source,batch,destination,*,workspace=None,cancel=None,progress=None):
    """New native variant; no split recalculation, no changes to input files."""
    source,batch,destination=map(lambda p:Path(p).resolve(),(source,batch,destination))
    if destination.exists() or any(destination.is_relative_to(p) or p.is_relative_to(destination) for p in (source,batch)):
        raise ValueError("Wariant mieszany wymaga nowego, osobnego katalogu.")
    from ..registry.source_purpose import require_dataset_allowed,require_inventory_allowed
    from ..training.source_inventory import build_source_inventory,_resolve_scene
    from ..training.train_composition import split_inventory
    require_dataset_allowed(source,workspace=workspace);verify_dataset(batch)
    cfg=yaml.safe_load((source/"data.yaml").read_text("utf-8-sig"))
    source_manifests={p.name:sha(p) for p in source.iterdir() if p.is_file() and p.suffix.lower() in (".json",".yaml",".yml")}
    names=cfg.get("names");names=[names[k] for k in sorted(names,key=lambda x:int(x))] if isinstance(names,dict) else names
    if list(map(str,names or []))!=list(ALPHABET):raise ValueError("Rzeczywisty dataset ma inne ID klas znaków.")
    for split in ("train","val","test"):
        if cfg.get(split,f"images/{split}")!=f"images/{split}":raise ValueError("Najpierw utwórz natywny wariant podziału danych w PZ1.")
    frozen=split_inventory(source)
    if not any(r["split"]=="train" for r in frozen):raise ValueError("Brak rzeczywistego TRAIN.")
    inv=build_source_inventory(source,role="char")
    if inv["status"]!="complete":raise ValueError("Nie potwierdzono pochodzenia rzeczywistego materiału.")
    if not any("train" in r["splits"] for r in inv["source_scene_hashes"]):
        raise ValueError("Wariant mieszany wymaga rzeczywistych źródeł w TRAIN.")
    new=read(batch/"metadata_manifest.json");base=read(source/"metadata_manifest.json")
    existing={r.get("base_id") for r in base.get("items",[]) if r.get("procedural_root")}
    if existing & {r.get("base_id") for r in new["items"]}:raise ValueError("Ta partia jest już obecna w wybranym materiale.")
    existing_hashes={r["image_sha256"] for r in frozen}
    if existing_hashes & {r["image_sha256"] for r in new["items"] if not r.get("reference_only")}:
        raise ValueError("Część syntetyków ma identyczny raster jak próbki obecnego datasetu. Nie dodano duplikatów.")
    pending=destination.with_name("."+destination.name+".pending")
    if pending.exists():raise ValueError("Pozostał niedokończony wariant o tej nazwie. Wybierz inną nazwę.")
    pending.mkdir(parents=True)
    # Copy native files (not a new splitter); hashes freeze both source and output.
    for p in source.rglob("*"):
        if cancel and cancel.is_set():return dict(state="paused",path=str(pending))
        if p.is_symlink():raise ValueError("Dataset zawiera dowiązanie symboliczne.")
        if p.is_file():
            if p.suffix==".cache" or p.name=="data.yaml":continue
            q=pending/p.relative_to(source);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    for row in new["items"]:
        if cancel and cancel.is_set():return dict(state="paused",path=str(pending))
        for key,digest in (("image_path","image_sha256"),("label_path","label_sha256")):
            p=batch/row[key];q=pending/row[key]
            if q.exists():
                if sha(q)!=row[digest]:raise ValueError("Kolizja nazw w wariancie.")
            else:
                q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
            if sha(q)!=row[digest]:raise ValueError("Niezgodność kopiowanego syntetyka.")
    base["items"].extend(new["items"]);base["procedural_additions"]=new["origin_summary"]
    atomic(pending/"metadata_manifest.json",json_bytes(base))
    old_aug=read(source/"augmentation_manifest.json") if (source/"augmentation_manifest.json").exists() else {}
    new_aug=read(batch/"augmentation_manifest.json") if (batch/"augmentation_manifest.json").exists() else {}
    if new_aug.get("generated_files"):
        old_aug.setdefault("generated_files",[]).extend(new_aug["generated_files"])
        atomic(pending/"augmentation_manifest.json",json_bytes(old_aug))
    # Old inventory is a snapshot, not authoritative for an extended variant.
    for row in frozen:
        for key,digest in (("image","image_sha256"),("label","label_sha256")):
            if sha(source/row[key])!=row[digest] or sha(pending/row[key])!=row[digest]:
                raise ValueError("Materiał rzeczywisty zmienił się podczas przygotowania wariantu.")
    if source_manifests!={p.name:sha(p) for p in source.iterdir() if p.is_file() and p.suffix.lower() in (".json",".yaml",".yml")}:
        raise ValueError("Manifest lub konfiguracja źródła zmieniły się podczas przygotowania wariantu.")
    output_cfg={k:v for k,v in cfg.items() if k!="path"}
    output_cfg.update(names=list(ALPHABET),nc=36)
    inventory=build_source_inventory(pending,role="char")
    atomic(pending/"training_source_hashes.json",json_bytes(inventory))
    atomic(pending/"procedural_composition.json",json_bytes(dict(schema="alpr.procedural_composition.v1",
        source_dataset=str(source),batch=str(batch),source_inventory=frozen,addition=new["origin_summary"],
        val_test_unchanged=True,source_config_sha256=sha(source/"data.yaml"))))
    counts=verify_dataset(pending,configuration=output_cfg)
    require_inventory_allowed(inventory,workspace=workspace)
    atomic(pending/"data.yaml",yaml.safe_dump(output_cfg,allow_unicode=True,sort_keys=False).encode())
    pending.rename(destination)
    return dict(state="complete",path=str(destination),counts=counts,summary=new["origin_summary"])
