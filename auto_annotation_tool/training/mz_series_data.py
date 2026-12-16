"""Read-only qualification of current MZ inputs; never opens TEST artifacts."""
from __future__ import annotations

from collections import Counter,defaultdict
from pathlib import Path
import json,math,statistics

from ..synthetic_plates.grammar import ALPHABET,canonical_hash
from ..synthetic_plates.batch import sha
from ..ranking.mz_whole_plate_evaluation import approved_manifest_text
from .dynamic_mz_data import sealed,save,checked
from .dynamic_mz_policy import validate_names

SCHEMA='alpr.mz_series_data_audit.v1'
SNAPSHOT='alpr.mz_series_population.v1'


def _origin(row):
    p=row.get('provenance') or {};origin=row.get('material_origin') or p.get('material_origin')
    if row.get('procedural_root') or origin=='synthetic' or str(row.get('origin','')).upper() in ('SYNTH_GENERATED','AUG_SYNTH'):return 'synthetic'
    if row.get('variant_index',0) or str(row.get('origin','')).upper()=='AUG_REAL' or origin in ('augmentation','real_augmentation'):return 'derivative'
    return 'original' if origin=='original' else 'unknown'


def _source(row):
    p=row.get('provenance') or {}
    return str(row.get('source_file_sha256') or p.get('source_file_sha256') or p.get('source_image_id') or '').lower().removeprefix('img-sha256-').removeprefix('src-sha256-')


def _group(row):
    p=row.get('provenance') or {}
    return row.get('source_group_id') or row.get('group_id') or row.get('dataset_group') or row.get('session_group') or p.get('session_group') or p.get('dataset_group')


def _path(root,value):
    result=(root/str(value)).resolve()
    if not result.is_relative_to(root):raise ValueError('external_path')
    if {'test','final500','final176'}&{p.lower() for p in result.relative_to(root).parts}:raise ValueError('protected_path')
    if not result.is_file():raise ValueError('missing_file')
    return result


def label_counts(path):
    counts=Counter()
    for line in path.read_text('utf8').splitlines():
        parts=line.split()
        if not parts:continue
        if len(parts)!=5:raise ValueError('invalid_label')
        cls=int(parts[0]);values=list(map(float,parts[1:]))
        if not 0<=cls<36 or any(not math.isfinite(v) or not 0<=v<=1 for v in values) or min(values[2:])<=0:raise ValueError('invalid_label')
        counts[ALPHABET[cls]]+=1
    return counts


def difficulty(row):
    p=row.get('provenance') or {};notes=row.get('scene_classification') or p.get('scene_classification') or {}
    if not isinstance(notes,dict):notes={}
    result={k:notes.get(k,'Nie ustalono') for k in ('day_night','glare','motion_blur','angle','dirt','occlusion')}
    metrics=row.get('source_plate_metrics') or p.get('source_plate_metrics') or {}
    height=metrics.get('bbox_height_px')
    result['source_plate_height']='Nie ustalono' if not isinstance(height,(int,float)) else '<16 px' if height<16 else '16–31 px' if height<32 else '≥32 px'
    layout=row.get('plate_layout_gt') or (row.get('layout') or {}).get('plate_layout')
    result['layout']=layout or 'Nie ustalono'
    return result


def class_summary(rows,min_instances=20):
    result=[]
    for c in ALPHABET:
        matching=[r for r in rows if r.get('label_occurrences',{}).get(c,0)]
        groups=Counter()
        for r in matching:
            if r.get('group_id'):groups[r['group_id']]+=r['label_occurrences'][c]
        count=sum(r['label_occurrences'][c] for r in matching)
        result.append(dict(character=c,occurrences=count,plates=len(matching),sources=len({r['source_sha256'] for r in matching}),
            groups=len(groups),unverified_group_plates=sum(not r.get('group_id') for r in matching),
            largest_group_share=max(groups.values())/count if count and groups and all(r.get('group_id') for r in matching) else None,
            status='absent' if not count else 'low_count' if count<min_instances else 'enough_instances_group_review_required'))
    return result


def audit_dataset(directory,*,workspace=None,min_instances=20,blocked=None,relations=None):
    root=Path(directory).resolve();manifest=root/'metadata_manifest.json'
    payload=json.loads(manifest.read_text('utf-8-sig'));rows=payload.get('items',[]);manifest_hash=sha(manifest)
    technical=[]
    try:
        import yaml
        validate_names(yaml.safe_load((root/'data.yaml').read_text('utf-8-sig')).get('names'))
    except (OSError,ValueError,TypeError,AttributeError):technical.append('class_map_unverified')
    from ..registry.source_purpose import SourcePurposeStore
    if workspace is None:
        from ..config import CONFIG
        workspace=CONFIG.WORKSPACE_DIR
    store=SourcePurposeStore(workspace)
    if blocked is None:blocked=store.blocked()
    if relations is None:
        relations={}
        if store.database.db_path.is_file():
            with store.database.read_connection() as connection:relations=store._relations(connection)
    groups={}
    for token in {_source(r) for r in rows}-{''}:
        if token not in groups:
            related=store._closure({token},relations);identity=canonical_hash(sorted(related))
            if len(related)>1:
                for member in related:groups[member]=identity
    blocked={key:set(blocked.get(key,())) for key in ('train','val')}
    # Metadata from TEST is used only as an exclusion index; its files stay closed.
    owners=defaultdict(set)
    for row in rows:
        for token in (_source(row),str(_group(row) or ''),groups.get(_source(row),''),str(row.get('image_sha256') or '')):
            if token:owners[token].add(row.get('split','flat'))
    records=[];excluded=Counter();origins=Counter();role_counts=Counter()
    for index,row in enumerate(rows):
        if row.get('reference_only'):continue
        role=row.get('split','flat');role_counts[role]+=1
        if role=='test':continue
        origin=_origin(row);origins[origin]+=1;source=_source(row);group=_group(row)
        item=dict(id=canonical_hash(dict(manifest=manifest_hash,index=index)),split=role,origin=origin,
                  source_sha256=source,group_id=str(group) if group is not None else None,
                  image_path=row.get('image_path'),label_path=row.get('label_path'),difficulty=difficulty(row),reasons=list(technical))
        reasons=item['reasons']
        if origin!='original':reasons.append('non_original_'+origin)
        if len(source)!=64 or any(c not in '0123456789abcdef' for c in source):reasons.append('unproved_source')
        denied=blocked['val'] if role=='val' else blocked['train']|blocked['val']
        if source in denied or row.get('image_sha256') in denied:reasons.append('reserved_source')
        tokens=(source,str(group or ''),groups.get(source,''),str(row.get('image_sha256') or ''))
        if any(len(owners[t]-{'flat'})>1 for t in tokens if t):reasons.append('cross_split_group')
        if group is None:reasons.append('independent_group_unverified')
        raw=(row.get('layout') or {}).get('plate_text_reading_order') or ''.join(str(r.get('character') or '') for r in row.get('characters',[]))
        try:
            p=row.get('provenance') or {}
            from ..plate_ground_truth import full_plate_ground_truth
            attrs=dict(p,**row)
            if any(c in str(raw)+str(attrs.get('ground_truth_original_reference') or '') for c in '*?•'):raise ValueError('partial')
            text=approved_manifest_text(row)
            expected=full_plate_ground_truth(attrs)
            if not text or set(text)-set(ALPHABET) or not expected or text!=expected:raise ValueError('partial')
            proof=row.get('mz_project_sample') or {}
            external_verified=False
            if proof:
                checked(proof,'alpr.mz_project_sample.v1')
                binding=payload.get('mz_project_binding') or {}
                external_verified=(proof.get('project_id')==binding.get('project_id') and proof.get('source_revision')==binding.get('source_revision')
                    and proof.get('full_text_sha256')==canonical_hash(text) and proof.get('image_sha256')==row.get('image_sha256')
                    and proof.get('effective_status') in ('approved','accepted_external_reference'))
            if not payload.get('gold_source_contract_sha256') or not (attrs.get('ground_truth_source') in ('manual_z2','manual_z3','source_xml','cvat_import') or external_verified):
                reasons.append('annotation_verification_unproved')
            item['text_sha256']=canonical_hash(text);item['characters']=dict(Counter(text))
        except (ValueError,TypeError,KeyError):reasons.append('missing_or_partial_transcription')
        # Do not open reserved or non-original artifacts merely to count exclusions.
        if not any(r in reasons for r in ('reserved_source','unproved_source','non_original_synthetic','non_original_derivative','non_original_unknown')):
            try:
                image=_path(root,row['image_path']);label=_path(root,row['label_path'])
                item.update(image_sha256=sha(image),label_sha256=sha(label))
                for key in ('image_sha256','label_sha256'):
                    if row.get(key) and row[key]!=item[key]:reasons.append('changed_'+key)
                counts=label_counts(label);item['label_occurrences']=dict(counts)
                if item.get('characters') is not None and counts!=Counter(item['characters']):reasons.append('text_label_mismatch')
            except (OSError,ValueError,KeyError) as error:reasons.append(str(error) if isinstance(error,ValueError) else 'missing_or_unreadable_file')
        item['qualified']=not reasons
        for reason in set(reasons):excluded[reason]+=1
        records.append(item)
    val=[r for r in records if r['split']=='val' and r['qualified']]
    candidates=[r for r in records if r['origin']=='original' and r.get('image_sha256') and not set(r['reasons'])-{'independent_group_unverified'}]
    histogram=class_summary(val,min_instances)
    counts=[r['occurrences'] for r in histogram]
    issues=[]
    if not val:issues.append('no_qualified_real_val')
    if any(n<min_instances for n in counts):issues.append('class_coverage_requires_review')
    if sha(manifest)!=manifest_hash:raise ValueError('Manifest zmienił się podczas kontroli.')
    result=sealed(dict(schema=SCHEMA,manifest=str(manifest),manifest_sha256=manifest_hash,roles=dict(role_counts),origins=dict(origins),
                       excluded=dict(excluded),records=records,qualified_val=len(val),original_candidates=len(candidates),
                       val_sources=len({r['source_sha256'] for r in val}),val_groups=len({r['group_id'] for r in val}),
                       classes=histogram,candidate_classes=class_summary(candidates,min_instances),
                       minimum=min(counts),median=statistics.median(counts),maximum=max(counts),
                       difficulty={key:dict(Counter(r['difficulty'][key] for r in val)) for key in difficulty({})},
                       readiness='NO_GO' if not val or len(val)!=role_counts.get('val',0) else 'REVIEW_REQUIRED',
                       issues=issues,scale_note='approximately_1000_is_orientation_not_a_quota',test_artifacts_opened=0,
                       registry_relations_sha256=canonical_hash({k:sorted(v) for k,v in sorted(relations.items())}),
                       difficulty_policy='source annotations; bbox height thresholds 16/32 px; absent values unknown; labels can overlap'))
    return result


def freeze_population(audit,destination):
    checked(audit,SCHEMA)
    if not audit['qualified_val']:raise ValueError('Brak zakwalifikowanego rzeczywistego VAL.')
    selected=[r for r in audit['records'] if r['qualified'] and r['split'] in ('train','val')]
    root=Path(audit['manifest']).parent
    if sha(Path(audit['manifest']))!=audit['manifest_sha256']:raise ValueError('Manifest zmienił się po kontroli.')
    for r in selected:
        for name,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
            if sha(_path(root,r[name]))!=r[digest]:raise ValueError('Dane zmieniły się po kontroli: '+name)
    from .dynamic_mz_data import runtime_fingerprint
    frozen=sealed(dict(schema=SNAPSHOT,source=str(root),audit_sha256=audit['sha256'],items=selected,
                       implementation=runtime_fingerprint()))
    save(Path(destination),frozen);return frozen
