"""Frozen PZ1 procedural addition; calls the existing generator and composer.

3B2A intentionally does not reconcile two different augmentation plans or
replace the real-source balancing algorithm. Only mixed original/procedural
TRAIN, with a native, provenance-complete real base, is admitted here.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import hashlib
import json
import uuid
from datetime import datetime

SCHEMA='alpr.pz1_procedural_plan.v1'


def clone(value):
    return json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def binding(source,context,ratios=None):
    p=Path(source).resolve()
    if p.is_file():p=p.parent
    if not p.is_dir():raise ValueError('Wskaż istniejące źródło MZ.')
    if ratios is not None:
        ratios={k:round(float(ratios[k]),8) for k in ('train','val','test')}
        if any(v<0 or v>1 for v in ratios.values()) or abs(sum(ratios.values())-1)>1e-6:
            raise ValueError('Nieprawidłowy podział bazowego datasetu.')
    return dict(source=str(p),context=clone(context),ratios=ratios)


def _integer(value,name,low,high):
    if type(value) is not int or not low<=value<=high:
        raise ValueError(f'{name}: wymagana liczba całkowita {low}–{high}.')
    return value


def normalize_config(config,source_binding):
    from ..synthetic_plates.profiles import canonical_entries
    from ..synthetic_plates.grammar import ALPHABET,available_prefixes
    from ..synthetic_plates.render import render_quality,qualification_policy_record,qualification_policy_from_record
    from ..training.dataset_augmentation import augmentation_profile_from_mapping
    from dataclasses import asdict
    cfg=clone(config)
    cfg.pop('histogram_source',None)  # Actual TRAIN is resolved by PZ1, never by the dialog.
    allowed={'entries','seed','mode','targets','clean_percent','variants','effects','render_quality','context','backend','qualification_policy'}
    if "plate_shares" in cfg:
        from .pz1_plate_shares import check
        allowed.add("plate_shares")
        check(cfg["plate_shares"],cfg["entries"])
    if "effect_presets" in cfg:
        from .pz1_effect_presets import normalize
        allowed.add("effect_presets")
        cfg["effect_presets"]=normalize(cfg["effect_presets"])
        if cfg.get('variants')!=1 or cfg.get("clean_percent")!=0:
            raise ValueError("Każdy obraz może otrzymać jeden preset.")
    if set(cfg)!=allowed:raise ValueError('Konfiguracja generatora nie jest kompletną nową recepturą PZ1.')
    if cfg['context']!=source_binding['context']:raise ValueError('Inny kontekst konfiguracji generatora.')
    cfg['entries']=canonical_entries(cfg['entries'])
    n=sum(row['count'] for row in cfg['entries'])
    if not 1<=n<=100000:raise ValueError('Ustaw od 1 do 100000 baz.')
    for row in cfg['entries']:
        available_prefixes(row['category'],row['prefixes'],row['geometry'])
    _integer(cfg['seed'],'Seed',0,2**63-1)
    _integer(cfg['clean_percent'],'Czyste tablice (%)',0,100)
    _integer(cfg['variants'],'Warianty',1,20)
    if cfg['mode'] not in ('random','balanced','targeted'):raise ValueError('Nieznany dobór numerów.')
    if not isinstance(cfg['targets'],dict) or not set(cfg['targets'])<=set(ALPHABET):raise ValueError('Nieznana klasa MZ.')
    for k,n in cfg['targets'].items():_integer(n,'Cel '+k,0,20000000)
    if cfg['mode']=='targeted' and not any(cfg['targets'].values()):raise ValueError('Tryb ukierunkowany wymaga celu znakowego.')
    if cfg['mode']!='targeted' and any(cfg['targets'].values()):raise ValueError('Cele znakowe są używane wyłącznie w trybie ukierunkowanym.')
    if cfg['backend'] not in ('auto','cpu','gpu'):raise ValueError('Nieznany backend.')
    cfg['render_quality']=render_quality(cfg['render_quality'])
    cfg['qualification_policy']=qualification_policy_record(qualification_policy_from_record(cfg['qualification_policy']))
    from .plate_scene_profile import scene_record
    cfg['effects']=scene_record(augmentation_profile_from_mapping(cfg['effects'],target='char'))
    return clone(cfg)


def planned_requests(config):
    clean=sum(round(row['count']*config['clean_percent']/100) for row in config['entries'])
    bases=sum(row['count'] for row in config['entries'])
    return clean+(bases-clean)*config['variants']


def create_plan(config,source_binding):
    cfg=normalize_config(config,source_binding)
    payload=dict(schema=SCHEMA,binding=clone(source_binding),config=cfg,
        composition='mixed_original_procedural',planned_requests=planned_requests(cfg))
    return dict(payload,sha256=fingerprint(payload))


def validate_plan(plan,source_binding):
    if not isinstance(plan,dict):raise ValueError('Brak konfiguracji nowych tablic.')
    if plan.get('binding')!=source_binding:raise ValueError('Zmieniono źródło, podział albo projekt — zatwierdź konfigurację nowych tablic ponownie.')
    normalized=create_plan(plan['config'],source_binding)
    if normalized!=plan:raise ValueError('Plan nowych tablic jest niespójny. Zatwierdź go ponownie.')
    return normalized


def allocate_paths(parent):
    parent=Path(parent).resolve();token=uuid.uuid4().hex[:8]
    stamp=datetime.now().strftime('%y%m%d_%H%M%S')
    # The native dataset browser scans immediate child dirs; intermediate
    # batches and a newly prepared split live under an internal parent.
    parts=parent/'_pz1_parts'
    return parts,parts/('B_'+token),parent/(f'Chars_PZ1_{stamp}_{token}')


def _read_optional(path):
    return json.loads(path.read_text('utf-8-sig')) if path.is_file() else {}


def _source_snapshot(root,rows=None):
    from .train_composition import split_inventory,sha
    root=Path(root).resolve()
    rows=split_inventory(root) if rows is None else rows
    rows=sorted(rows,key=lambda r:(r['split'],r['image']))
    manifests={p.name:sha(p) for p in sorted(root.iterdir()) if p.is_file() and p.suffix.lower() in ('.json','.yaml','.yml')}
    return dict(split_sha256=fingerprint(rows),manifests=manifests,
        holdout_sha256=fingerprint([r for r in rows if r['split']!='train']),
        counts={k:sum(r['split']==k for r in rows) for k in ('train','val','test')})


def _require_original_native_base(root,workspace,*,allow_empty_train=False,allow_known_derivatives=False):
    from .source_inventory import build_source_inventory
    from ..registry.source_purpose import require_dataset_allowed,require_inventory_allowed
    from .train_composition import split_inventory
    from ..synthetic_plates.batch import verify_dataset
    root=Path(root).resolve()
    if not (root/'data.yaml').is_file() or not (root/'metadata_manifest.json').is_file():
        raise ValueError('Nowe tablice wymagają natywnego splitu MZ z manifestem pochodzenia.')
    for split in ('train','val','test'):
        if not (root/'images'/split).is_dir() or not (root/'labels'/split).is_dir():
            raise ValueError('Brak natywnej części splitu: '+split)
    metadata=_read_optional(root/'metadata_manifest.json')
    aug=_read_optional(root/'augmentation_manifest.json')
    if allow_known_derivatives:
        from .pz1_protocol import verify_real_evaluation
        verify_real_evaluation(root,workspace=workspace,allow_empty_train=allow_empty_train)
        return _source_snapshot(root)
    if (aug.get('generated_files') or (root/'procedural_composition.json').exists()
            or (root/'train_composition.json').exists() or (root/'procedural_manifest.json').exists()
            or any(r.get('procedural_root') or r.get('reference_only') or str(r.get('material_origin','')).lower()=='synthetic'
                   or str(r.get('origin','')).upper() in ('SYNTH_GENERATED','AUG_SYNTH','AUG_REAL') for r in metadata.get('items',[]))):
        raise ValueError('3B2A wymaga rzeczywistej bazy bez wcześniejszych syntetyków. Wskaż pierwotny split.')
    old_report=_read_optional(root/'mz_training_variant_manifest.json')
    if old_report and (old_report.get('generated_images',0) or old_report.get('representation_required',False)):
        raise ValueError('Wybierz pierwotny split bez zrealizowanego planu doreprezentowania.')
    verify_dataset(root)
    rows=split_inventory(root)
    if not allow_empty_train and not any(r['split']=='train' for r in rows):raise ValueError('Brak rzeczywistego TRAIN.')
    if any(not any(r['split']==split for r in rows) for split in ('val','test')):
        raise ValueError('Brak rzeczywistej populacji VAL lub TEST.')
    require_dataset_allowed(root,workspace=workspace)
    inventory=build_source_inventory(root,role='char')
    require_inventory_allowed(inventory,workspace=workspace)
    if inventory.get('procedural_root_hashes') or not inventory['source_scene_hashes']:
        raise ValueError('Materiał bazowy nie jest wyłącznie rzeczywisty.')
    expected=Counter((r['image_sha256'],r['split']) for r in rows)
    actual=Counter((r['sha256'],r['split']) for r in inventory['artifact_hashes'])
    if expected!=actual:raise ValueError('YAML i fizyczny split wskazują różne rastry.')
    return _source_snapshot(root,rows)


def require_bound_split(source,plan):
    from ..synthetic_plates.batch import sha
    from ..dataset_split_assignment import assignment_sha256
    source=Path(source).resolve();bound=plan['binding'];original=Path(bound['source']).resolve()
    if bound.get('source_revision'):
        actual=[]
        for expected in bound['source_revision']:
            try:
                stat=(original/expected[0]).stat();actual.append([expected[0],stat.st_mtime_ns,stat.st_size])
            except OSError:actual.append([expected[0],None])
        if actual!=bound['source_revision']:raise ValueError('Materiał bazowy zmienił się po zatwierdzeniu konfiguracji PZ1.')
    if bound['ratios'] is None:
        if source!=original:raise ValueError('Gotowy split nie odpowiada zatwierdzonemu źródłu.')
        return
    assignment=_read_optional(source/'split_assignment_manifest.json')
    if (source==original or not assignment or assignment.get('assignment_sha256')!=assignment_sha256(assignment)
            or assignment.get('source_manifest_sha256')!=sha(original/'metadata_manifest.json')):
        raise ValueError('Nowy split nie ma potwierdzonego pochodzenia z wybranej bazy MZ.')
    if {k:round(float(v),8) for k,v in assignment['ratios'].items()}!=bound['ratios']:
        raise ValueError('Podział nowej bazy nie odpowiada zatwierdzonym proporcjom.')


def execute_plan(source,plan,parts,destination,*,workspace=None,progress=None,guard=None):
    """Use exactly one native procedural generation and composition.

    All arguments are captured by the Tk caller before it starts its existing
    worker. This function reads no Tk variables and mutates no input dataset.
    """
    from . import pz1_unified_plan as unified
    if plan.get('schema') in (unified.SCHEMA,unified.PROTOCOL_SCHEMA):
        return unified.execute(source,plan,parts,destination,workspace=workspace,progress=progress,guard=guard)
    from ..synthetic_plates.batch import generate_batch,compose_train,train_histogram,sha
    from ..synthetic_plates.grammar import ALPHABET
    source=Path(source).resolve();parts=Path(parts).resolve();destination=Path(destination).resolve()
    plan=validate_plan(plan,plan['binding'])
    if guard:guard()
    if destination.exists() or destination==source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError('Wariant musi mieć nową, odrębną ścieżkę.')
    if parts==source or parts.is_relative_to(source):raise ValueError('Katalog roboczy nie może znajdować się w źródle.')
    require_bound_split(source,plan)
    snapshot=_require_original_native_base(source,workspace)
    raw_before=train_histogram(source);before={c:int(raw_before.get(c,0)) for c in ALPHABET}
    config=clone(plan['config'])
    config['pz1_base_fingerprint_sha256']=fingerprint(snapshot)
    if config['mode']=='balanced':config['train_histogram']=before
    def emit(message,value=0):
        if progress:progress(message,value)
    parts.mkdir(parents=True,exist_ok=True)
    emit('PZ1: generowanie nowych tablic wyłącznie dla TRAIN…',0)
    def on_progress(row):
        done,total=row['completed'],row['total']
        emit(f'Nowe tablice: {done}/{total} prób · {row["status"]}',100*done/max(1,total))
    result=generate_batch(parts,'PZ1_PL',config,progress=on_progress,publish_partial=False)
    if result.get('state')!='complete':raise ValueError('Nie ukończono partii proceduralnej.')
    batch=Path(result['path']);stats=result['summary'];account=stats['qualification_accounting']
    if account['planned_requests']!=plan['planned_requests'] or account['unprocessed_requests'] or not account['accepted_outputs']:
        raise ValueError('Brak kompletnego rozliczenia nowych tablic.')
    if _source_snapshot(source)!=snapshot:raise ValueError('Bazowy split zmienił się podczas generowania.')
    require_bound_split(source,plan)
    if guard:guard()
    receipt=dict(schema='alpr.pz1_procedural_execution.v1',plan=plan,source_split=snapshot,
        source_split_path=str(source),train_before=before,batch_manifest_sha256=sha(batch/'procedural_manifest.json'),
        qualification_accounting=account,unmet_targets=stats.get('unmet_targets',{}))
    emit('PZ1: dołączam zakwalifikowane tablice; zachowuję VAL i TEST…',0)
    merged=compose_train(source,batch,destination,workspace=workspace,pz1_receipt=receipt,guard=guard)
    if merged.get('state')!='complete':raise ValueError('Nie ukończono kompozycji TRAIN.')
    if guard:guard()
    counts=merged['counts'];actual={k:int(counts.get(k,0)) for k in ('train','val','test')};added=account['accepted_outputs']
    return dict(dataset_path=merged['path'],counts=dict(actual,total=counts['total']),
        message=f'PZ1: dodano {added} nowych tablic do TRAIN ({account["rejected_requests"]} odrzuconych prób); VAL i TEST bez zmian.',
        augmented=True,generated=added,requested_extra=account['planned_requests'],
        base_total=sum(snapshot['counts'].values()),augmented_total=counts['total'],
        procedural_pz1=dict(accepted=added,rejected=account['rejected_requests'],planned=account['planned_requests'],
            unmet_targets=stats.get('unmet_targets',{})))


def finalize_pending(pending,source,batch,receipt,frozen):
    """Called by the existing composer BEFORE publishing data.yaml/rename.
    Preserve inherited reports as source evidence, never present them as final.
    """
    from . import pz1_unified_plan as unified
    if receipt.get('schema')==unified.RECEIPT_SCHEMA:
        return unified.finalize_pending(pending,source,batch,receipt,frozen)
    from ..synthetic_plates.batch import read,atomic,json_bytes,train_histogram,sha
    from ..synthetic_plates.grammar import ALPHABET
    pending=Path(pending);source=Path(source);batch=Path(batch)
    if _source_snapshot(source,frozen)!=receipt['source_split']:
        raise ValueError('Niezgodny zamrożony split źródłowy.')
    if sha(batch/'procedural_manifest.json')!=receipt['batch_manifest_sha256']:
        raise ValueError('Zmieniono manifest partii proceduralnej.')
    comp=read(pending/'procedural_composition.json');account=receipt['qualification_accounting']
    if comp['addition']['qualification_accounting']!=account:raise ValueError('Niezgodny bilans partii.')
    before=receipt['train_before'];added=account['accepted_characters'];raw=train_histogram(pending)
    after={c:int(raw.get(c,0)) for c in ALPHABET}
    if after!={c:int(before.get(c,0))+int(added.get(c,0)) for c in ALPHABET}:
        raise ValueError('Histogram końcowego TRAIN nie odpowiada bazie i przyjętym syntetykom.')
    for split in ('val','test'):
        expected={r[k]:r[d] for r in frozen if r['split']==split for k,d in (('image','image_sha256'),('label','label_sha256'))}
        actual={p.relative_to(pending).as_posix():sha(p) for kind in ('images','labels')
                for p in (pending/kind/split).rglob('*') if p.is_file() and p.suffix!='.cache'}
        if actual!=expected:raise ValueError('Zmieniono pliki '+split+' w składanym wariancie.')
    base_counts=receipt['source_split']['counts'];accepted=account['accepted_outputs']
    counts=dict(originals_in_train=base_counts['train'],procedural_in_train=accepted,
        real_augmentation_in_train=0,train=base_counts['train']+accepted,val=base_counts['val'],test=base_counts['test'])
    record=dict(receipt,train_after=after,counts=counts,val_test_unchanged=True)
    comp['pz1_execution']=record
    atomic(pending/'procedural_composition.json',json_bytes(comp))
    # Original source-only diagnostics belong to the unchanged base, not to
    # the composed population. Move only COPIES inside the pending result.
    for name in ('mz_training_variant_manifest.json','analysis'):
        old=pending/name
        if old.exists():
            dst=pending/'_pz1_source_reports'/name;dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.exists():raise ValueError('Kolizja archiwum raportów bazowych.')
            old.rename(dst)
    metadata=read(pending/'metadata_manifest.json')
    metadata.update(augmentation_mode='procedural_pz1',requested_images=account['planned_requests'],generated_images=accepted,
        plate_count=counts['train']+counts['val']+counts['test'])
    # Total glyph count is no longer the count of the original base alone.
    metadata['character_count']=sum(sum(bool(line.strip()) for line in p.read_text('utf-8-sig').splitlines())
        for s in ('train','val','test') for p in (pending/'labels'/s).rglob('*.txt'))
    metadata['pz1_procedural_execution_sha256']=fingerprint(record)
    atomic(pending/'metadata_manifest.json',json_bytes(metadata))
