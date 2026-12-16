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
from .render import (RENDERER_VERSION,render_clean,with_effects,qualify,yolo_box,render_quality,
    inspect_quality,SampleIntegrityError,QualityRejected,qualification_policy_record,
    qualification_policy_from_record,qualification_policy_sha256)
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
                sampling_modules={name:sha(Path(__file__).parents[1]/"training"/name)
                                  for name in ("augmentation_ranges.py","plate_scene_profile.py","pz1_effect_presets.py","pz1_effect_sets.py")},
                effects_sha256=sha(Path(__file__).parents[1]/"training/dataset_augmentation.py"))


class DuplicateRasterError(ValueError):
    pass


class NoQualifiedSamplesError(ValueError):
    """A completed, accounted quality rejection; never a renderer/I/O failure."""
    def __init__(self,message,directory):
        super().__init__(message)
        self.directory=str(Path(directory).resolve())


def _write_sample(root,stem,sample,folder="images/train",reject_hashes=(),*,policy=None):
    qualify(sample,policy)
    return _write_sample_files(root,stem,sample,folder,reject_hashes)


def _write_preview_sample(root,sample,*,policy=None):
    """Ephemeral editor input, never a published training dataset."""
    root=Path(root)
    if not root.name.startswith('alpr-procedural-preview-'):
        raise ValueError('Zapis podglądu wymaga dedykowanego katalogu tymczasowego.')
    inspect_quality(sample,policy)
    return _write_sample_files(root,'preview',sample,'images/train',())


def _write_sample_files(root,stem,sample,folder,reject_hashes):
    image=f"{folder}/{stem}.png"
    label=(f"labels/{folder.split('/')[-1]}/{stem}.txt" if folder.startswith("images/") else f"procedural_sources/{stem}.txt")
    ok,encoded=cv2.imencode(".png",sample.image)
    if not ok:raise ValueError("Nie udało się zakodować obrazu.")
    pixels = encoded.tobytes()
    image_hash = hashlib.sha256(pixels).hexdigest()
    if image_hash in reject_hashes:
        raise DuplicateRasterError("Identyczny raster już występuje w tej partii.")
    lines=[" ".join([str(g["class_id"]),*[f"{v:.9f}" for v in yolo_box(g["bbox"],sample.image.shape[1::-1])]])
           for g in sample.reference["glyphs"]]
    labels = ("\n".join(lines)+"\n").encode()
    label_hash = hashlib.sha256(labels).hexdigest()
    # A previous interruption may have left one member of a pair without a
    # journal entry. Reuse an identical file, never overwrite a different one.
    pair = ((root/image, pixels, image_hash), (root/label, labels, label_hash))
    for path, _, digest in pair:
        if path.exists() and sha(path) != digest:
            raise SampleIntegrityError(f"Zmieniono pliki wznawianej partii. {path.name}")
    for path, data, digest in pair:
        if not path.exists():
            atomic(path, data)
            if sha(path) != digest:
                raise SampleIntegrityError(f"Niespójny zapis próbki. {path.name}")
    return dict(image_path=image,label_path=label,image_sha256=image_hash,label_sha256=label_hash)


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


def _preset_slots(config, total):
    if not config.get("effect_presets"):
        return None
    from ..training.pz1_effect_presets import distribution
    population = config.get('population')
    role = 'train'
    if population:
        role = next(job['role'] for job in population['allocation']['jobs']
                    if job['job_id']==population['job_id'])
    return distribution(config, role, total)


def _request_schedule(numbers,plan,config,slots=None):
    if slots is None:
        slots = _preset_slots(config,len(numbers))
    if slots is not None:
        for i,number in enumerate(numbers):
            yield i,number,[int(slots[i] is not None)]
        return
    quotas={(r['geometry'],r['category']):r['count'] for r in plan['requested_entries']}
    seen=Counter()
    for i,number in enumerate(numbers):
        key=(number.geometry,number.category);seen[key]+=1
        clean_count=round(quotas[key]*int(config['clean_percent'])/100)
        variants=[0] if seen[key]<=clean_count else range(1,int(config['variants'])+1)
        yield i,number,variants


def _planned_requests(numbers,plan,config):
    chars=Counter();geometries=Counter();total=0
    for _,number,variants in _request_schedule(numbers,plan,config):
        count=len(variants);total+=count;geometries[number.geometry]+=count
        for symbol,n in Counter(number.text).items():chars[symbol]+=n*count
    return dict(planned_requests=total,planned_output_characters=dict(chars),planned_requests_by_geometry=dict(geometries))


def _qualification_accounting(root,plan,config):
    """Stream the journal; distinguish planned requests from rendered outputs.

    One rejected plate loses all of its requested glyphs. A failing glyph is
    counted once per affected request, even if several criteria fail; a base
    rejection may block multiple variants without rendering them.
    """
    processed=Counter();rendered=Counter();accepted=Counter();lost=Counter();causes=Counter()
    reasons=Counter();criteria=Counter();geometries={};by_stage=Counter();seen=set()
    requests=outputs=accepted_n=rejected_n=0
    policy_id=qualification_policy_sha256(qualification_policy_from_record(config['qualification_policy']))
    for row in _journal(root):
        rid=row['request_id']
        if rid in seen or row.get('qualification_policy_sha256')!=policy_id:
            raise ValueError('Niespójne rozliczenie prób lub polityki kwalifikacji.')
        seen.add(rid);requests+=1
        text=row['text'];processed.update(text)
        g=geometries.setdefault(row['geometry_id'],Counter())
        g['processed']+=1
        if row['rendered_output']:
            rendered.update(text);outputs+=1;g['rendered']+=1
        if row['status']=='accepted':
            accepted.update(row['item']['text']);accepted_n+=1;g['accepted']+=1
        elif row['status']=='rejected':
            lost.update(text);rejected_n+=1;g['rejected']+=1
            reasons[row['reason_code']]+=1;by_stage[row['failure_stage']]+=1
            if row['reason_code'] in ('QUALITY_REJECTED_BASE','QUALITY_REJECTED_OUTPUT'):
                failed={}
                for failure in (row.get('qualification') or {}).get('failures',[]):
                    if failure.get('kind')!='quality':continue
                    criteria[failure['code']]+=1
                    if 'index' in failure and 'character' in failure:failed[failure['index']]=failure['character']
                causes.update(failed.values())
        else:raise ValueError('Nieznany status próby w dzienniku.')
    planned=Counter(plan['planned_output_characters']);planned_n=plan['planned_requests']
    if requests>planned_n or any(processed[c]>planned[c] for c in processed) or accepted+lost!=processed:
        raise ValueError('Liczby znaków w dzienniku nie odpowiadają planowi.')
    for name,count in plan['planned_requests_by_geometry'].items():
        g=geometries.setdefault(name,Counter());g['planned']=count;g['unprocessed']=count-g['processed']
        if g['unprocessed']<0:raise ValueError('Niezgodny bilans geometrii.')
    def histogram(values):return {c:int(values.get(c,0)) for c in ALPHABET}
    return dict(schema='alpr.procedural_qualification_accounting.v1',policy_sha256=policy_id,
        planned_requests=planned_n,processed_requests=requests,rendered_outputs=outputs,
        accepted_outputs=accepted_n,rejected_requests=rejected_n,unprocessed_requests=planned_n-requests,
        planned_output_characters=histogram(planned),processed_requested_characters=histogram(processed),
        rendered_output_characters=histogram(rendered),accepted_characters=histogram(accepted),
        lost_requested_characters=histogram(lost),unprocessed_requested_characters=histogram(planned-processed),
        quality_failure_glyphs_by_request=histogram(causes),quality_failure_criteria_by_request=dict(criteria),
        rejected_by_reason=dict(reasons),rejected_by_stage=dict(by_stage),
        by_geometry={k:{field:int(v[field]) for field in ('planned','processed','rendered','accepted','rejected','unprocessed')} for k,v in geometries.items()},
        base_train_histogram_used_for_planning=config.get('train_histogram'),
        interpretation='Counts of procedural additions only. Base-gate failures count as blocked requests, not rendered effect images. No combined TRAIN histogram unless material is actually composed.')


def _save_qualification_summary(root,plan,config,state):
    stats=_summary(root,plan,config)
    if state in ('complete','partial') and not stats['images']:state='no_qualified_output'
    atomic(root/'qualification_summary.json',json_bytes(dict(schema='alpr.procedural_qualification_summary.v1',
        state=state,batch_id=canonical_hash(config),summary=stats)))
    return stats


def _pause_batch(root,final,plan,config,publish_partial):
    if publish_partial and any(row['status']=='accepted' for row in _journal(root)):
        return _publish(root,final,plan,config,partial=True)
    return dict(path=str(root),state='paused',summary=_save_qualification_summary(root,plan,config,'paused'))


def _record_fatal(root,plan,config,entry,stage,exc,sample=None):
    # A fatal attempt is not a completed/rejected request: resume may retry it.
    # Preserve the last fatal event separately from journal accounting.
    reason='INTEGRITY_ERROR' if isinstance(exc,SampleIntegrityError) else 'RESOURCE_ERROR' if isinstance(exc,MemoryError) else 'IO_ERROR' if isinstance(exc,OSError) else 'RENDER_OR_RUNTIME_ERROR'
    record=dict(schema='alpr.procedural_fatal_attempt.v1',stage=stage,reason_code=reason,
        reason=str(exc),exception_type=type(exc).__name__,request=dict(entry),
        qualification=(sample.reference.get('quality') if sample is not None else None))
    try:
        atomic(root/'last_generation_failure.json',json_bytes(record))
        _save_qualification_summary(root,plan,config,'failed')
    except Exception as report_error:
        # A full disk or damaged journal may prevent recording; do not mask the original failure.
        if hasattr(exc,'add_note'):exc.add_note('Nie zapisano raportu awarii: '+str(report_error))


def _summary(root,plan,config):
    bases=set();origins=Counter();categories=Counter();chars=Counter();positions=Counter();reasons=Counter()
    base_categories=Counter();category_characters={};target_chars=Counter();geometry_counts=Counter();combination_counts=Counter()
    accounting=_qualification_accounting(root,plan,config)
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
        qualification_policy=config['qualification_policy'],qualification_accounting=accounting,
        unmet_targets={c:max(0,n-target_chars[c]) for c,n in config.get("targets",{}).items() if n>target_chars[c]})


def _publish(root,final,plan,config,*,partial=False):
    stats=_save_qualification_summary(root,plan,config,'partial' if partial else 'complete')
    if not stats["images"]:
        population=config.get('population')
        if population:
            role=next(job['role'] for job in population['allocation']['jobs'] if job['job_id']==population['job_id'])
            a=stats['qualification_accounting']
            raise NoQualifiedSamplesError(f"{role.upper()} — nie przyjęto obrazów. Wykonano {a['processed_requests']} z {a['planned_requests']} prób, "
                f"przyjęto {a['accepted_outputs']}, odrzucono {a['rejected_requests']}. "
                "Nie powstała żadna kwalifikowana próbka. Szczegóły: "+str(root/'qualification_summary.json'),root)
        raise NoQualifiedSamplesError('Nie powstała żadna kwalifikowana próbka. Rozliczenie: '+str(root/'qualification_summary.json'),root)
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
        metadata_sha256=sha(root/"metadata_manifest.json"),journal_sha256=sha(root/"generation_journal.jsonl"),
        qualification_summary_sha256=sha(root/'qualification_summary.json'))))
    for s in ("train","val","test"):
        for kind in ("images","labels"):(root/kind/s).mkdir(parents=True,exist_ok=True)
    # No absolute YAML path; portable alongside the copied dataset.
    configuration=dict(train="images/train",val="images/val",test="images/test",nc=36,names=list(ALPHABET))
    verify_dataset(root,configuration=configuration)
    atomic(root/"data.yaml",yaml.safe_dump(configuration,allow_unicode=True,sort_keys=False).encode())
    root.rename(final)
    return dict(path=str(final),state="partial" if partial else "complete",summary=stats)


def generate_batch(parent,name,config,*,cancel=None,progress=None,publish_partial=False,backend=None,stop_when=None,effect_schedule=None):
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
            return _generate_batch(parent,name,config,cancel=cancel,progress=progress,publish_partial=publish_partial,backend=backend,
                                   stop_when=stop_when,effect_schedule=effect_schedule)
    finally:
        if owned:backend.close()


def _request_seed(identity, index):
    """Derive the original deterministic base seed for an immutable batch."""
    digest = canonical_hash(dict(batch=identity, index=index))
    return int(digest[:8], 16) & 0x7fffffff


def _assigned_render(root,base,schedule,policy,backend,cancel,on_attempt=None):
    from copy import copy
    from ..training.dataset_augmentation import augmentation_profile_from_mapping
    pending=schedule.state['pending']
    chosen=schedule.configuration['items'][pending['index']]['profile']
    profile=augmentation_profile_from_mapping(chosen['effects'],target='char')
    # Replay an interrupted final attempt with its original seed; do not
    # silently consume a second allocation or retry in an easier profile.
    trials=pending['trials'];start=len(trials)
    if trials and (trials[-1]['status']=='accepted' or start==schedule.configuration['attempt_limit']):start-=1
    for attempt in range(start,schedule.configuration['attempt_limit']):
        if on_attempt:on_attempt()
        if cancel and cancel.is_set():raise InterruptedError('Generowanie wstrzymane.')
        seed=schedule.effect_seed(attempt)
        try:result=copy(base) if chosen['no_effects'] else with_effects(base,profile,seed,cancel=cancel,backend=backend)
        except ValueError as exc:
            if isinstance(exc,(SampleIntegrityError,QualityRejected)):raise
            schedule.trial(attempt,dict(status='rejected',reason_code='RENDER_GEOMETRY_ERROR',reason=str(exc)))
            if attempt+1==schedule.configuration['attempt_limit']:raise
            continue
        quality=inspect_quality(result,policy)
        raw=lambda sample:hashlib.sha256(sample.image.tobytes()).hexdigest()
        masks=lambda sample:hashlib.sha256(b''.join(m.tobytes() for m in sample.masks)).hexdigest()
        execution=dict(profile_id=chosen['id'],profile_version=chosen['version'],name=chosen['name'],
            set_sha256=schedule.configuration['sha256'],ordinal=pending['ordinal'],attempt=attempt,effect_seed=seed,
            explicit_no_effects=chosen['no_effects'],base_raster_sha256=raw(base),output_raster_sha256=raw(result),
            base_shape=list(base.image.shape),output_shape=list(result.image.shape),
            base_masks_sha256=masks(base),output_masks_sha256=masks(result),
            raster_changed=base.image.shape!=result.image.shape or not np.array_equal(base.image,result.image),
            sampling_receipt=result.reference.get('sampling_receipt',{}))
        result.reference=dict(result.reference,effect_execution=execution)
        outcome=dict(status='accepted' if quality['status']=='qualified' else 'rejected',quality=quality,execution=execution)
        if outcome['status']=='rejected':
            name=f'effect_attempts/{pending["ordinal"]:08d}_{attempt:03d}.png'
            ok,pixels=cv2.imencode('.png',result.image)
            if not ok:raise ValueError('Nie można zapisać podglądu odrzuconej próbki.')
            atomic(root/name,pixels.tobytes())
            outcome.update(preview=name,reference=result.reference)
        schedule.trial(attempt,outcome)
        if outcome['status']=='accepted':break
    return result,quality,execution


def _generate_batch(parent,name,config,*,cancel=None,progress=None,publish_partial=False,backend=None,stop_when=None,effect_schedule=None):
    """Same recipe reuses or resumes; partial image/label pairs are never ready."""
    config=json.loads(json.dumps(config,ensure_ascii=False,allow_nan=False))
    expected_environment=config.pop("environment",None)
    config.setdefault("seed",0);config.setdefault("mode","random");config.setdefault("targets",{})
    config.setdefault("variants",1);config.setdefault("clean_percent",50);config.setdefault("effects",{})
    if config.get('effect_set'):
        from ..training.pz1_effect_sets import validate,Schedule
        config['effect_set']=validate(config['effect_set'],resources=True)
        if config['clean_percent']!=0 or config.get('effect_presets'):
            raise ValueError('Zestaw profili sam określa udział obrazów bez efektów.')
    config["render_quality"]=render_quality(config.get("render_quality"))
    policy=qualification_policy_from_record(config.get('qualification_policy'))
    config['qualification_policy']=qualification_policy_record(policy)
    policy_id=qualification_policy_sha256(policy)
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
        if effect_schedule:
            for entry in _journal(final):effect_schedule.acknowledge(entry)
        return dict(path=str(final),state=stored["state"],summary=stored["summary"],reused=True)
    population=config.get('population')
    allocation=job=None;role='train'
    if population:
        from ..training.pz1_protocol import validate_allocation
        from .grammar import Number
        allocation=validate_allocation(population['allocation'])
        job=next((j for j in allocation['jobs'] if j['job_id']==population['job_id']),None)
        if not job or any(config.get(k)!=v for k,v in job['config'].items()):
            raise ValueError('Receptura partii nie odpowiada zamrożonej populacji.')
        numbers=[Number(**n) for n in job['numbers']];plan=dict(job['number_plan']);role=job['role']
    else:
        numbers,plan=plan_numbers(config["counts"],config["seed"],mode=config["mode"],targets=config["targets"],
            train_histogram=config.get("train_histogram"),allowed_prefixes=config.get("allowed_prefixes"),
            target_scope=config.get("target_scope","number"),entries=config.get('entries'),
            reserved_hashes=config.get('reserved_number_hashes',()),unique_text=bool(config.get('unique_numbers',False)))
    plan.update(_planned_requests(numbers,plan,config))
    if root.exists() and not (root/"generation_config.json").exists() and any(root.iterdir()):
        raise ValueError("Katalog roboczy nie ma receptury tej partii. Nie zmieniono jego zawartości.")
    root.mkdir(parents=True,exist_ok=True)
    if config.get('effect_set') and effect_schedule is None:
        effect_schedule=Schedule(root/'effect_schedule',config['effect_set'])
    if effect_schedule and effect_schedule.configuration!=config.get('effect_set'):
        raise ValueError('Harmonogram efektów nie odpowiada recepturze PZ1.')
    checkpoint=root/"generation_config.json"
    if checkpoint.exists() and read(checkpoint)!=config:raise ValueError("Nie można wznowić partii inną recepturą.")
    atomic(checkpoint,json_bytes(config))
    if allocation:
        from ..training.pz1_protocol import ALLOCATION_FILE
        atomic(root/ALLOCATION_FILE,json_bytes(allocation))
    _recover_uncommitted_tail(root)
    for asset in ASSETS.glob("*.json"):
        if sha(asset)!=env["assets"][asset.name]:raise ValueError("Zasoby profilu zmieniły się podczas przygotowania.")
        atomic(root/"recipe_assets"/asset.name,asset.read_bytes())
    done=set();digests=set()
    for entry in _journal(root):
        request_id=entry['request_id']
        if request_id in done or entry.get('qualification_policy_sha256')!=policy_id or entry.get('status') not in ('accepted','rejected'):
            raise ValueError('Niespójny dziennik wznawianej partii lub polityka kwalifikacji.')
        done.add(request_id)
        if effect_schedule:effect_schedule.acknowledge(entry)
        if entry["status"]=="accepted":
            quality=entry['item']['synthetic_reference'].get('quality',{})
            if quality.get('status')!='qualified' or quality.get('qualification_policy_sha256')!=policy_id:
                raise ValueError('Przyjęta próbka nie ma zgodnego wyniku kwalifikacji.')
            for row in (entry["item"],entry.get("source_item")):
                if not row:continue
                for key,digest in (("image_path","image_sha256"),("label_path","label_sha256")):
                    if sha(root/row[key])!=row[digest]:raise ValueError("Zmieniono pliki wznawianej partii.")
            digests.add(entry["item"]["image_sha256"])
    from ..training.dataset_augmentation import augmentation_profile_from_mapping
    # Dynamic TRAIN may already have met its accepted-label goal immediately
    # before an interruption. Publish that same journal prefix on recovery.
    if stop_when and stop_when():return _publish(root,final,plan,config,partial=len(done)<plan['planned_requests'])
    effect_profile=augmentation_profile_from_mapping(config["effects"],target="char")
    slots = _preset_slots(config,len(numbers))
    profiles = [(row['name'], canonical_hash(row['effects']),
                 augmentation_profile_from_mapping(row['effects'],target='char'))
                for row in config.get('effect_presets',())]
    started=time.perf_counter();processed=0
    total_requests=plan['planned_requests']
    for i,number,requests in _request_schedule(numbers,plan,config,slots):
        preset = None
        if slots is not None and slots[i] is not None:
            preset_name, digest, effect_profile = profiles[slots[i]]
            preset = dict(name=preset_name,profile_sha256=digest,index=slots[i])
        sample_seed = _request_seed(canonical_hash(dict(seed=config['seed'],stream='base')) if effect_schedule else identity, i)
        if all(f"{i}:{v}" in done for v in requests):continue
        if cancel and cancel.is_set():return _pause_batch(root,final,plan,config,publish_partial)
        base=None
        base_entry=dict(base_index=i,category=number.category,geometry_id=number.geometry,text=number.text,
            base_seed=sample_seed,qualification_policy_sha256=policy_id)
        try:
            base=render_clean(number.text,number.category,seed=sample_seed,quality=config['render_quality'],
                geometry=number.geometry,eu_symbol_version=config['eu_symbol_version'],backend=backend)
            base_quality=inspect_quality(base,policy)
            recipe=dict(base.reference['source_recipe'],assets_sha256=canonical_hash(env['assets']))
            if allocation:
                from ..training.pz1_protocol import assignment
                recipe['population_assignment']=assignment(allocation,job,asdict(number))
            proot=make_root(recipe);base_id='synth-'+proot['sha256']
        except InterruptedError:
            return _pause_batch(root,final,plan,config,publish_partial)
        except Exception as exc:
            _record_fatal(root,plan,config,base_entry,'base_render_or_integrity',exc,base);raise
        source_item=None
        for variant in requests:
            request_id=f'{i}:{variant}'
            if request_id in done:continue
            if cancel and cancel.is_set():return _pause_batch(root,final,plan,config,publish_partial)
            entry=dict(base_entry,request_id=request_id,variant_index=variant,effect_seed=sample_seed+variant,
                procedural_root=proot,rendered_output=False,qualification=None,qualification_stage=None)
            if effect_schedule:
                assignment=effect_schedule.begin(identity+':'+request_id)
                chosen=effect_schedule.configuration['items'][assignment['index']]['profile']
                entry['effect_assignment']={k:v for k,v in assignment.items() if k not in ('trials','next_balances')}
                preset=dict(name=chosen['name'],profile_id=chosen['id'],version=chosen['version'],
                            profile_sha256=chosen['version'],index=assignment['index'],set_sha256=config['effect_set']['sha256'])
            if preset:
                entry['effect_preset']=preset
            result=None;stage='base_quality'
            if base_quality['status']!='qualified':
                entry.update(status='rejected',reason=base_quality['reason'],reason_code='QUALITY_REJECTED_BASE',
                    failure_stage=stage,qualification=base_quality,qualification_stage='base',rendered_output=variant==0,
                    latent_reference=base.reference,result_reference=base.reference if variant==0 else None)
            else:
                try:
                    stage='effect_render'
                    if effect_schedule:
                        on_attempt=(lambda:progress(dict(completed=len(done)+processed,total=total_requests,category=number.category,
                                                         status='rendering',reason=''))) if progress else None
                        result,report,execution=_assigned_render(root,base,effect_schedule,policy,backend,cancel,on_attempt)
                        entry.update(effect_execution=execution,effect_seed=execution['effect_seed'])
                    else:result=base if not variant else with_effects(base,effect_profile,sample_seed+variant,cancel=cancel,backend=backend)
                    if preset:
                        result.reference['sampled_effects_base']=(f"procedural_manifest.config.effect_set.items[{assignment['index']}].profile.effects" if effect_schedule else
                                                                f"procedural_manifest.config.effect_presets[{slots[i]}].effects")
                    entry['rendered_output']=True
                    stage='output_quality'
                    report=inspect_quality(result,policy)
                    entry.update(qualification=report,qualification_stage='output')
                    if report['status']!='qualified':
                        entry.update(status='rejected',reason=report['reason'],reason_code='QUALITY_REJECTED_OUTPUT',
                            failure_stage=stage,latent_reference=base.reference,result_reference=result.reference)
                    else:
                        stem=f"syn_{proot['sha256'][:24]}_{identity[:8]}_{variant:02d}"
                        stage='write_output'
                        files=_write_sample(root,stem,result,folder='images/'+role,reject_hashes=digests,policy=policy)
                        item=dict(files,pid=stem,crop_id=stem,base_id=base_id,group_id=base_id,source_group_id=base_id,
                            text=number.text,plate_text=number.text,category=number.category,geometry_id=number.geometry,split=role,
                            material_origin='synthetic',origin='AUG_SYNTH' if variant else 'SYNTH_GENERATED',
                            procedural_root=proot,provenance=dict(procedural_root=proot,material_origin='synthetic'),
                            synthetic_reference=result.reference,variant_index=variant,
                            plate_layout_gt=result.reference['plate_layout_gt'],image_preparation=result.reference['image_preparation'],
                            layout=dict(plate_layout_gt=result.reference['plate_layout_gt'],plate_text_reading_order=number.text,
                                row_count=result.reference['row_count'],character_rows=[g['reading_row'] for g in result.reference['glyphs']]))
                        if variant and not (effect_schedule and chosen['no_effects']):
                            stage='write_reference'
                            if source_item is None:
                                src=_write_sample(root,'base_'+proot['sha256'][:24],base,folder='procedural_sources',policy=policy)
                                source_item=dict(src,procedural_root=proot,split=role,material_origin='synthetic',
                                    origin='SYNTH_GENERATED',base_id=base_id,reference_only=True)
                            entry['source_item']=source_item
                            entry['augmentation']=dict(image=files['image_path'],label=files['label_path'],
                                source_image=source_item['image_path'],source_label=source_item['label_path'],
                                source_image_sha256=source_item['image_sha256'],source_label_sha256=source_item['label_sha256'],
                                output_image_sha256=files['image_sha256'],output_label_sha256=files['label_sha256'],
                                procedural_root=proot,origin='AUG_SYNTH',seed=sample_seed+variant,
                                geometry=result.reference['geometry'])
                        if preset:
                            item['effect_preset']=preset
                            if 'augmentation' in entry:entry['augmentation']['effect_preset']=preset
                        if effect_schedule:
                            item['effect_execution']=execution
                            if chosen['no_effects'] or not execution['raster_changed']:
                                item.update(origin='SYNTH_GENERATED',variant_index=0)
                        # Commit a journal acceptance only after both file pairs exist.
                        entry.update(status='accepted',item=item)
                        digests.add(files['image_sha256'])
                except InterruptedError:
                    if stage!='effect_render':
                        exc=RuntimeError('Przerwanie w czasie zapisu; wymaga wznowienia.')
                        _record_fatal(root,plan,config,entry,stage,exc,result);raise exc
                    return _pause_batch(root,final,plan,config,publish_partial)
                except DuplicateRasterError as exc:
                    if stage!='write_output':_record_fatal(root,plan,config,entry,stage,exc,result);raise
                    entry.update(status='rejected',reason=str(exc),reason_code='DUPLICATE_RASTER',failure_stage=stage,
                        latent_reference=base.reference,result_reference=result.reference)
                except Exception as exc:
                    if stage=='effect_render' and isinstance(exc,ValueError) and not isinstance(exc,(SampleIntegrityError,QualityRejected)):
                        entry.update(status='rejected',reason=str(exc),reason_code='RENDER_GEOMETRY_ERROR',failure_stage=stage,
                            latent_reference=base.reference,result_reference=None)
                    else:
                        _record_fatal(root,plan,config,entry,stage,exc,result);raise
            try:
                _append(root,entry)
            except OSError as exc:
                _record_fatal(root,plan,config,entry,'write_journal',exc,result)
                raise
            if effect_schedule:effect_schedule.acknowledge(entry)
            processed+=1
            if progress:progress(dict(completed=len(done)+processed,total=total_requests,category=number.category,
                status=entry['status'],reason=entry.get('reason','')))
            if stop_when and stop_when():return _publish(root,final,plan,config,partial=len(done)+processed<total_requests)
    result=_publish(root,final,plan,config)
    result["elapsed_seconds"]=time.perf_counter()-started
    return result


def verify_dataset(root,*,configuration=None):
    if (Path(root)/'dynamic_train_manifest.json').is_file():
        from ..training.dynamic_mz_data import verify_revision
        record=verify_revision(root)
        return dict(train=len(record['train']),val=len(record['val']),test=0)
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
    policy_id=None
    if not (root/'procedural_composition.json').exists() and 'qualification_policy' in receipt.get('config',{}):
        policy_id=qualification_policy_sha256(qualification_policy_from_record(receipt['config']['qualification_policy']))
        if canonical_hash(receipt['config'])!=receipt.get('batch_id'):
            raise ValueError('Zmieniono zapisaną recepturę partii.')
        if sha(root/'qualification_summary.json')!=receipt.get('qualification_summary_sha256'):
            raise ValueError('Zmieniono rozliczenie kwalifikacji partii.')
    counts=Counter()
    declared=set()
    from .provenance import require_train
    from ..training.pz1_protocol import load_allocation,allocation_index
    allocation=load_allocation(root)
    allocation_lookup=allocation_index(allocation)
    for row in rows:
        image=root/row["image_path"];label=root/row["label_path"]
        if not image.resolve().is_relative_to(root.resolve()) or not label.resolve().is_relative_to(root.resolve()):
            raise ValueError("Ścieżka próbki wychodzi poza dataset.")
        if row.get("procedural_root"):
            require_train(row,row["split"],allocation=allocation,allocation_lookup=allocation_lookup)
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
            if policy_id is not None:
                quality=row['synthetic_reference'].get('quality',{})
                if quality.get('status')!='qualified' or quality.get('qualification_policy_sha256')!=policy_id:
                    raise ValueError('Próbka nie ma zgodnego dopuszczenia do TRAIN.')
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


def compose_train(source,batch,destination,*,workspace=None,cancel=None,progress=None,pz1_receipt=None,guard=None,reference_context=None):
    from alpr_worker.common import file_lock
    with file_lock(Path(destination).resolve().parent/".procedural_writer.lock"):
        if reference_context is not None:
            from ..training.dynamic_mz_data import compose_reference
            if guard:guard()
            return compose_reference(source,batch,destination,reference_context)
        return _compose_train(source,batch,destination,workspace=workspace,cancel=cancel,progress=progress,pz1_receipt=pz1_receipt,guard=guard)


def _compose_train(source,batch,destination,*,workspace=None,cancel=None,progress=None,pz1_receipt=None,guard=None):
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
    empty_real_train=False
    if pz1_receipt is not None and pz1_receipt['plan'].get('schema')=='alpr.pz1_unified_plan.v2':
        from ..training.pz1_unified_plan import validate_plan
        bound_plan=validate_plan(pz1_receipt['plan'])
        empty_real_train=(bound_plan.get('protocol')=='synthetic_train_real_evaluation' and not bound_plan['real_image_budget'])
    if not any(r["split"]=="train" for r in frozen) and not empty_real_train:raise ValueError("Brak rzeczywistego TRAIN.")
    inv=build_source_inventory(source,role="char")
    if inv["status"]!="complete":raise ValueError("Nie potwierdzono pochodzenia rzeczywistego materiału.")
    if not any("train" in r["splits"] for r in inv["source_scene_hashes"]) and not empty_real_train:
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
    prior=pending/'procedural_composition.json'
    if prior.exists():
        saved=pending/'_pz1_source_reports'/('inherited_composition_'+sha(prior)+'.json')
        saved.parent.mkdir(parents=True,exist_ok=True)
        if not saved.exists():shutil.copy2(prior,saved)
    atomic(pending/"procedural_composition.json",json_bytes(dict(schema="alpr.procedural_composition.v1",
        source_dataset=str(source),batch=str(batch),source_inventory=frozen,addition=new["origin_summary"],
        val_test_unchanged=True,source_config_sha256=sha(source/"data.yaml"))))
    if pz1_receipt is not None:
        from ..training.pz1_procedural_plan import finalize_pending
        finalize_pending(pending,source,batch,pz1_receipt,frozen)
    counts=verify_dataset(pending,configuration=output_cfg)
    inventory=build_source_inventory(pending,role="char")
    atomic(pending/"training_source_hashes.json",json_bytes(inventory))
    require_inventory_allowed(inventory,workspace=workspace)
    if guard:guard()
    atomic(pending/"data.yaml",yaml.safe_dump(output_cfg,allow_unicode=True,sort_keys=False).encode())
    pending.rename(destination)
    return dict(state="complete",path=str(destination),counts=counts,summary=new["origin_summary"])
