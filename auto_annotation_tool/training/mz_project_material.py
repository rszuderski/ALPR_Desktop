"""Current project AZ qualification for a new, isolated PZ3/PZ1 working export.

No registry writes, gate decisions, historical model results or TEST file reads.
"""
from __future__ import annotations

from collections import Counter,defaultdict
from copy import deepcopy
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import json,math,sqlite3

from ..synthetic_plates.grammar import ALPHABET,canonical_hash
from ..synthetic_plates.batch import sha,read
from .dynamic_mz_data import sealed,checked

BINDING='alpr.mz_project_source.v1'
SCOPE='alpr.mz_project_qualified_scope.v1'


@contextmanager
def connection(workspace):
    db=Path(workspace)/'_registry/alpr_registry.sqlite3'
    c=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row
    try:yield c
    finally:c.close()


def project(workspace,*,project_id=None,name=None):
    workspace=Path(workspace).resolve()
    with connection(workspace) as c:
        row=c.execute('SELECT * FROM projects WHERE '+('project_id' if project_id else 'campaign_key')+'=?',(project_id or name,)).fetchone()
    if row is None:raise ValueError('Brak tożsamości projektu w rejestrze.')
    row=dict(row);registry=read(workspace/'campaigns_registry.json')
    state=registry.get('projects',{}).get(row['campaign_key'])
    if not state or state.get('folder_name')!=row['folder_name']:raise ValueError('Niezgodne powiązanie projektu z katalogiem.')
    root=workspace/'9_projects'/row['folder_name']
    descriptor=read(root/'_campaign_state/project.json')
    if descriptor.get('name')!=row['campaign_key']:raise ValueError('Opis katalogu należy do innego projektu.')
    return dict(project_id=row['project_id'],name=row['campaign_key'],root=str(root),workspace=str(workspace),
                iteration=int(state.get('current_iteration') or 1),stage=state.get('current_step'),
                operator_stage_status=state.get('step3_status'),operator_substep=state.get('step3_substep'))


def paths(context):
    root=Path(context['root']);iteration=context['iteration']
    ingest=root/'_campaign_state/ingest'/f'iter_{iteration:03d}_manifest.json'
    state=read(root/'_campaign_state/project.json')['project']
    metadata=Path(state.get('step3_preview_dir') or root/'3_cropped_characters/project_resources')/'metadata.json'
    if not metadata.is_relative_to(root):raise ValueError('Źródło AZ wskazuje katalog poza wybranym projektem.')
    if not metadata.is_file() or not ingest.is_file():raise ValueError('Brak bieżącego źródła AZ lub przypisania fotografii projektu.')
    return ingest,metadata


def revision(context):
    ingest,metadata=paths(context);db=Path(context['workspace'])/'_registry/alpr_registry.sqlite3';wal=db.with_name(db.name+'-wal')
    token=tuple((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in (db,ingest,metadata) if p.is_file())
    if wal.is_file():token+=((str(wal),wal.stat().st_size,wal.stat().st_mtime_ns),)
    return _revision(context['project_id'],context['iteration'],context['workspace'],token)


@lru_cache(maxsize=12)
def _revision(project_id,iteration,workspace,token):
    with connection(workspace) as c:
        rows=[list(r) for r in c.execute('''SELECT p.crop_id,a.az_revision_id,a.payload_sha256,pa.effective_status
            FROM project_crop_members p LEFT JOIN project_crop_az pa ON pa.project_id=p.project_id AND pa.crop_id=p.crop_id
            LEFT JOIN az_revisions a USING(az_revision_id) WHERE p.project_id=?
            AND EXISTS (SELECT 1 FROM iteration_crop_members im WHERE im.project_id=p.project_id AND im.crop_id=p.crop_id AND im.iteration_num=?)
            ORDER BY p.crop_id''',(project_id,iteration))]
    identities={Path(name).name:sha(Path(name)) for name,_,_ in token if Path(name).suffix=='.json'}
    return canonical_hash(dict(project_id=project_id,iteration=iteration,az=rows,source_files=identities))


def source_assignments(context):
    ingest,_=paths(context);manifest=read(ingest)
    if not manifest.get('source_assignment_committed'):raise ValueError('Brak zapisanego podziału fotografii projektu.')
    result={}
    for row in manifest.get('selected_images',[]):
        role=row.get('assigned_split')
        if role not in ('train','val','test'):continue
        for key in ('content_sha256','source_identity_sha256'):
            value=row.get(key)
            if value in result and result[value]!=role:raise ValueError('Sprzeczne przypisania tego samego źródła.')
            if value:result[value]=role
    return result


def validate_binding(binding,workspace,*,project_id=None):
    checked(binding,BINDING)
    if project_id and binding['project_id']!=project_id:raise ValueError('Zbiór należy do innego projektu.')
    context=project(workspace,project_id=binding['project_id'])
    if context['iteration']!=binding['iteration'] or revision(context)!=binding['source_revision']:
        raise ValueError('Eksport nie odpowiada bieżącej rewizji AZ. Utwórz aktualny eksport w Z3/PZ3.')
    return context


def qualify(context,progress=None):
    """One exclusive primary reason per crop; only allowed complete crops opened."""
    from ..registry.source_purpose import SourcePurposeStore
    from ..registry.az_revision_store import compute_az_payload_sha256
    from ..plate_ground_truth import full_plate_ground_truth,character_reference_text
    from ..gui import z3_dataset_provenance as provenance
    from .mz_series_data import class_summary,difficulty
    from PIL import Image
    workspace=Path(context['workspace']);ingest,meta_path=paths(context);source_revision=revision(context)
    manifest=read(ingest);metadata=read(meta_path);meta_by_id={v.get('crop_id'):(k,v) for k,v in metadata.items() if v.get('crop_id')}
    sources={h:r for r in manifest.get('selected_images',[]) for h in (r['source_identity_sha256'],r['content_sha256'])}
    store=SourcePurposeStore(workspace);blocked=store.blocked()
    with connection(workspace) as c:
        rows=[dict(r) for r in c.execute('''SELECT pc.*,si.canonical_sha256,pa.az_revision_id,pa.effective_status,
            ar.payload_sha256,ar.source_kind,ar.source_status,ar.trust_state,ar.origin_project_id,ar.origin_iteration,
            ar.created_at AS az_created_at,ia.relative_path,ia.external_path,ia.sha256 AS crop_sha256
            FROM project_crop_members pm JOIN plate_crops pc USING(crop_id) JOIN source_images si USING(source_image_id)
            LEFT JOIN project_crop_az pa ON pa.project_id=pm.project_id AND pa.crop_id=pm.crop_id
            LEFT JOIN az_revisions ar USING(az_revision_id)
            LEFT JOIN crop_artifacts ca ON ca.crop_id=pc.crop_id AND ca.is_primary=1
            LEFT JOIN image_artifacts ia USING(artifact_id) WHERE pm.project_id=?
            AND EXISTS (SELECT 1 FROM iteration_crop_members im WHERE im.project_id=pm.project_id AND im.crop_id=pm.crop_id AND im.iteration_num=?)
            ORDER BY pc.crop_id''',(context['project_id'],context['iteration']))]
        records=[];entries=[]
        for row in rows:
            key,original=meta_by_id.get(row['crop_id'],('',{}));source=sources.get(row['canonical_sha256'],{})
            role=source.get('assigned_split');group=source.get('dataset_group')
            report=dict(crop_id=row['crop_id'],object_id=canonical_hash([row['canonical_sha256'],row['source_annotation_id']]),
                source_sha256=row['canonical_sha256'],source_kind=row['source_kind'],effective_status=row['effective_status'],
                split=role,group_id=group,az_revision_id=row['az_revision_id'],primary_reason=None,notes=[])
            records.append(report)
            def reject(reason):report['primary_reason']=reason
            identities={row['canonical_sha256'],row['crop_sha256']}
            if role=='test' or identities&blocked['val']:reject('protected_test');continue
            if row['effective_status'] not in ('approved','accepted_external_reference'):
                reject(row['effective_status'] or 'no_az');continue
            if not source:reject('missing_project_source_link');continue
            if role not in ('train','val'):reject('missing_source_assignment');continue
            if role=='train' and identities&blocked['train']:reject('reserved_train');continue
            if not group:reject('unverified_source_group');continue
            if not original:reject('missing_crop_metadata');continue
            if original.get('material_origin')!='original':reject('non_original');continue
            attrs=dict(original.get('plate_attributes') or {},**original)
            raw=str(attrs.get('ground_truth_original_reference') or '')
            if attrs.get('ground_truth_completeness') in ('partial','ambiguous') or any(ch in raw for ch in '*?'):
                reject('partial_or_ambiguous_transcription');continue
            expected=full_plate_ground_truth(attrs)
            if not expected:reject('full_transcription_unverified');continue
            if attrs.get('ground_truth_source') not in ('manual_z2','manual_z3','external_reference','cvat_import','source_xml'):
                reject('transcription_origin_unverified');continue
            payload=json.loads(c.execute('SELECT payload_json FROM az_revisions WHERE az_revision_id=?',(row['az_revision_id'],)).fetchone()[0])
            if compute_az_payload_sha256(payload)!=row['payload_sha256'] or payload['crop_identity_sha256']!=row['identity_sha256']:
                reject('az_identity_mismatch');continue
            if (original.get('az_reuse') or {}).get('az_revision_id')!=row['az_revision_id']:
                reject('metadata_az_revision_stale');continue
            candidates=[meta_path.parent/'images'/(key+ext) for ext in ('.png','.jpg','.jpeg','.bmp','.webp')]
            if row.get('relative_path'):candidates.append(workspace/row['relative_path'])
            if row.get('external_path'):candidates.append(Path(row['external_path']))
            image=next((p for p in candidates if p.is_file()),None)
            if image is None:reject('missing_crop_file');continue
            digest=sha(image)
            if digest!=row['crop_sha256']:reject('crop_sha_mismatch');continue
            try:
                with Image.open(image) as raster:w,h=raster.size;raster.verify()
            except (OSError,ValueError):reject('unreadable_crop');continue
            if [w,h]!=[original.get('plate_image_width'),original.get('plate_image_height')]:reject('crop_dimensions_mismatch');continue
            data=deepcopy(original);chars=data.get('characters') or []
            if not chars or any(ch.get('character') not in ALPHABET or len(ch.get('character',''))!=1 or len(ch.get('bbox',[]))!=4 or
                not all(math.isfinite(float(v)) for v in ch['bbox']) or not (0<=ch['bbox'][0]<ch['bbox'][2]<=w and 0<=ch['bbox'][1]<ch['bbox'][3]<=h) for ch in chars):
                reject('invalid_character_geometry');continue
            current=sorted((r['character'],r['bbox']) for r in chars)
            stored=sorted((r['character'],[v*[w,h,w,h][i] for i,v in enumerate(r['bbox'])]) for r in payload['characters'])
            if len(current)!=len(stored) or any(a!=b or any(abs(x-y)>1e-5 for x,y in zip(ab,bb)) for (a,ab),(b,bb) in zip(current,stored)):
                reject('az_character_geometry_mismatch');continue
            # A visual 2R? suggestion is not an operator-confirmed row layout.
            declared=(payload.get('layout') or {})
            fixed_layout={'1R':'single_row','2R':'two_row'}.get(declared.get('kind')) if declared.get('confirmed') else None
            ordered,issue,layout=character_reference_text(chars,fixed_layout)
            if issue or ordered!=expected:reject('text_or_reading_order_mismatch');continue
            # GT order is supplied by the approved AZ/reference, never by the
            # prediction decoder whose mistakes the experiment should measure.
            canonical_chars=[];row_counts=Counter()
            for index,reference in enumerate(payload['characters'],1):
                box=[v*[w,h,w,h][i] for i,v in enumerate(reference['bbox'])]
                matching=[ch for ch in chars if ch['character']==reference['character'] and all(abs(x-y)<=1e-5 for x,y in zip(ch['bbox'],box))]
                if len(matching)!=1:break
                row_number=max(1,int(reference.get('row') or 1));row_counts[row_number]+=1
                canonical_chars.append(dict(matching[0],reading_row=row_number,reading_col=row_counts[row_number],reading_index=index))
            chars=canonical_chars
            if ''.join(ch['character'] for ch in chars)!=expected:reject('reading_order_conflict');continue
            data.update(characters=chars,dataset_group=group,source_file_sha256=row['canonical_sha256'],
                source_image_id='img-sha256-'+row['canonical_sha256'],source_annotation_id=row['source_annotation_id'],
                material_origin='original',ground_truth_completeness='full',plate_layout=layout,
                layout_row_count=2 if layout=='two_row' else 1)
            proof=sealed(dict(schema='alpr.mz_project_sample.v1',project_id=context['project_id'],source_revision=source_revision,
                crop_id=row['crop_id'],source_sha256=row['canonical_sha256'],az_revision_id=row['az_revision_id'],
                az_payload_sha256=row['payload_sha256'],effective_status=row['effective_status'],image_sha256=digest,
                source_split=role,group_id=group,full_text_sha256=canonical_hash(expected),geometry_tolerance_px=1e-5))
            data['mz_project_sample']=proof
            prov=provenance.classify_plate_dataset_provenance(None,data,meta_path=meta_path,source_bucket='local_manual' if row['effective_status']=='approved' else 'auto')
            report.update(image_sha256=digest,image_path=str(image),origin='original',characters=len(chars),
                label_occurrences=dict(Counter(expected)),difficulty=difficulty(dict(provenance=data,layout=dict(plate_layout=layout))),
                text_sha256=canonical_hash(expected),geometry_signature=canonical_hash(data.get('image_preparation') or {}))
            entries.append(dict(pid=key,data=data,run_dir=str(meta_path.parent),img_src=str(image),strategy_bucket='other_perfect',
                source_bucket='local_manual' if row['effective_status']=='approved' else 'auto',provenance=prov,record=report))
            if progress and len(records)%300==0:progress(len(records),len(rows))
    # Existing IDs and exact raster copies may not cross roles, even when group names differ.
    owners=defaultdict(set)
    for r in records:
        for token in (r.get('source_sha256'),r.get('object_id'),r.get('group_id'),r.get('image_sha256')):
            if token and r.get('split'):owners[token].add(r['split'])
    seen_objects=set();filtered=[]
    def priority(item):
        value=item['data'];gold=bool((value.get('gold_state') or {}).get('approved'))
        explicit=(value.get('annotation_selection') or {}).get('operator_choice')
        human=(value.get('review_state') or {}).get('human_edited')
        return (-(4 if explicit or gold and human else 3 if gold else 2),item['record']['crop_id'])
    for item in sorted(entries,key=priority):
        r=item['record']
        if any(len(owners[t])>1 for t in (r['source_sha256'],r['object_id'],r['group_id'],r['image_sha256'])):
            r['primary_reason']='cross_split_relation';continue
        if r['object_id'] in seen_objects:r['primary_reason']='duplicate_active_representation';continue
        seen_objects.add(r['object_id']);r['primary_reason']='qualified';filtered.append(item)
    if revision(context)!=source_revision:raise ValueError('Rewizja źródłowa zmieniła się podczas kwalifikacji.')
    selected=[r['record'] for r in filtered];val=[r for r in selected if r['split']=='val']
    binding=sealed(dict(schema=BINDING,project_id=context['project_id'],project_name=context['name'],iteration=context['iteration'],
        source_revision=source_revision,source_ingest_sha256=sha(ingest),source_metadata_sha256=sha(meta_path),
        state='working',operator_approval_required=True,scope='complete_real_train_val_current_az'))
    report=sealed(dict(schema='alpr.mz_project_qualification.v1',context=context,binding=binding,source_count=len(manifest['selected_images']),
        registered_crops=len(rows),az_status=dict(Counter(r['effective_status'] or 'no_az' for r in rows)),
        primary_reasons=dict(Counter(r['primary_reason'] for r in records)),records=records,
        counts={role:sum(r['split']==role for r in selected) for role in ('train','val')},
        character_counts={role:sum(r['characters'] for r in selected if r['split']==role) for role in ('train','val')},
        val_classes=class_summary(val),val_sources=len({r['source_sha256'] for r in val}),val_groups=len({r['group_id'] for r in val}),
        difficulty={k:dict(Counter(r['difficulty'][k] for r in val)) for k in difficulty({})},
        protected_test_files_opened=0,reservations_sha256=canonical_hash({k:sorted(v) for k,v in blocked.items()})))
    return report,filtered


def prepared_scope(report,entries):
    checked(report,'alpr.mz_project_qualification.v1')
    return dict(schema=SCOPE,binding=report['binding'],qualification_sha256=report['sha256'],entries=entries)


def verify_scope(scope,workspace):
    if scope.get('schema')!=SCOPE:raise ValueError('Nieznany zakres roboczego eksportu MZ.')
    context=validate_binding(scope['binding'],workspace)
    for item in scope['entries']:
        proof=checked(item['data']['mz_project_sample'],'alpr.mz_project_sample.v1')
        if proof['project_id']!=context['project_id'] or proof['source_revision']!=scope['binding']['source_revision']:
            raise ValueError('Obca rewizja w zakresie eksportu.')
        if proof['source_split'] not in ('train','val') or sha(item['img_src'])!=proof['image_sha256']:
            raise ValueError('Zmieniony lub niedozwolony obraz roboczego eksportu.')
    return context


@lru_cache(maxsize=32)
def _dataset_header(path,size,mtime):
    value=read(Path(path))
    return dict(binding=value.get('mz_project_binding'),dataset_type=value.get('dataset_type'),
                plates=value.get('plate_count'),characters=value.get('character_count'),manifest_sha256=sha(Path(path)))


def dataset_status(directory,workspace,*,project_id=None):
    """Cheap repeat reads for existing PZ1/PZ2 selectors; identity before date."""
    root=Path(directory);root=root.parent if root.name=='data.yaml' else root
    path=root/'metadata_manifest.json'
    if not path.is_file():return dict(current=False,working=False,message='Brak aktualnego eksportu Z3/PZ3.')
    try:
        stat=path.stat();header=_dataset_header(str(path.resolve()),stat.st_size,stat.st_mtime_ns)
    except (ValueError,OSError,AttributeError):
        return dict(current=False,working=False,message='Nie można odczytać manifestu eksportu Z3/PZ3.')
    binding=header.get('binding')
    if not binding:return dict(current=False,working=False,message='Eksport nie ma powiązania z bieżącą rewizją AZ. Utwórz zbiór w Z3/PZ3.')
    try:context=validate_binding(binding,workspace,project_id=project_id)
    except (ValueError,OSError,KeyError) as error:return dict(current=False,working=False,message=str(error))
    if binding.get('scope')=='complete_real_train_val_current_az' and (root/'images/train').is_dir():
        audit_path=root/'mz_validation_audit.json'
        try:
            audit=checked(read(audit_path),'alpr.mz_series_data_audit.v1')
            if audit.get('manifest_sha256')!=header['manifest_sha256'] or not audit['qualified_val'] or audit['qualified_val']!=audit['roles'].get('val',0):
                raise ValueError('Niepotwierdzona kwalifikacja VAL w roboczym zbiorze.')
        except (ValueError,OSError,KeyError) as error:
            return dict(current=False,working=True,message=str(error))
    working=bool(binding.get('operator_approval_required')) and context.get('operator_stage_status') not in ('approved','completed')
    return dict(current=True,working=working,binding=binding,project_id=context['project_id'],
        message='Zbiór roboczy. Zatwierdzenie etapu Z3 pozostaje do wykonania przez operatora.' if working else '',
        plates=header.get('plates'),characters=header.get('characters'))


def source_notice(workspace,name):
    try:
        context=project(workspace,name=name)
        with connection(workspace) as c:
            count=c.execute("""SELECT count(*) FROM project_crop_az a WHERE project_id=? AND effective_status IN ('approved','accepted_external_reference')
                AND EXISTS (SELECT 1 FROM iteration_crop_members im WHERE im.project_id=a.project_id AND im.crop_id=a.crop_id AND im.iteration_num=?)""",
                (context['project_id'],context['iteration'])).fetchone()[0]
        return f'Brak aktualnego eksportu Z3/PZ3. Gotowe oznaczenia AZ: {count}. Utwórz zbiór w Z3/PZ3.'
    except (ValueError,OSError,sqlite3.Error):return 'Brak aktualnego eksportu Z3/PZ3 dla wybranego projektu.'
