"""Locate and validate saved native evidence. No training, inference or re-audit."""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import csv
import json
import re
import hashlib
import copy
from .run_evidence import file_sha, text
from .model_provenance import _run_like_dict


def saved_snapshot(repo_root):
    """A small sealed index binds an existing graph and its saved native sources."""
    path=latest((Path(repo_root)/'output').glob('*/evidence_snapshot/index.json'))
    if not path:raise ValueError('Brak zapisanego indeksu dowodów. Nie uruchomiono nowego audytu.')
    sealed_file(path);index=read(path)
    if index.get('schema')!='alpr.saved_evidence_snapshot.v1':raise ValueError('SAVED_SNAPSHOT_SCHEMA')
    return index


def bound_json(reference):
    raw=Path(reference['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=reference['sha256']:raise ValueError('SAVED_SNAPSHOT_SHA_CHANGED: '+reference['path'])
    return json.loads(raw)


def load_saved_graph(repo_root):
    index=saved_snapshot(repo_root);graph=bound_json(index['graph'])
    if graph.get('schema')!='alpr.research_graph.v1' or [q['number'] for q in graph.get('questions',[])]!=list(range(1,13)):
        raise ValueError('SAVED_GRAPH_INCOMPLETE')
    for e in graph['relations']:
        if e['source'] not in graph['nodes'] or e['target'] not in graph['nodes'] or e['evidence'] not in graph['evidence']:
            raise ValueError('SAVED_GRAPH_DANGLING_RELATION')
    for ref in graph['evidence'].values():
        if ref['status']=='AVAILABLE':ref.update(status='NOT_RECHECKED',actual_sha256=None)
    for node in graph['nodes'].values():
        node['saved_availability']=node['availability']
        if node['availability']=='AVAILABLE':node['availability']='SAVED_NOT_RECHECKED'
    graph['source_verification']='NOT_RECHECKED'
    return dict(paths=dict(repo_root=str(Path(repo_root).resolve())),_snapshot=index,_saved_view=True,_deferred=True),graph


def hydrate_saved_sources(state):
    if not state.get('_deferred'):return state
    value=bound_json(state['_snapshot']['sources'])
    value.update(_snapshot=state['_snapshot'],_saved_view=True,_deferred=False)
    return value


def load_saved_run_audit(repo_root,runs):
    index=saved_snapshot(repo_root);report=bound_json(index['audit'])
    if report.get('schema')!='alpr.native_training_audit.v1':raise ValueError('SAVED_AUDIT_SCHEMA')
    from .run_evidence import run_identity
    wanted=[run_identity(r) for r in runs]
    by_key={run_identity(r['source_run']):r for r in report['runs']}
    if any(k not in by_key for k in wanted):raise ValueError('Brak zapisanego audytu dla dokładnie tych runów i ścieżek. Pozostawiono dane historii.')
    selected=[by_key[k] for k in wanted];keys={r['dataset_audit_key'] for r in selected};ids={r['run_id'] for r in selected}
    populations={report['datasets'][k].get('dataset_id') or k for k in keys}
    return dict(report,runs=selected,datasets={k:v for k,v in report['datasets'].items() if k in keys},
                populations=[p for p in report['populations'] if p['name'] in populations],
                overlaps=[p for p in report['overlaps'] if p['left'] in populations and p['right'] in populations],
                comparisons=[r for r in report['comparisons'] if r['left_run'] in ids and r['right_run'] in ids])


def verify_records(records,*,progress=None,cancel=None):
    """Verify declared bytes, without recomputing an audit or changing its results."""
    import os
    unique={}
    for record in records:
        path=record.get('source_path');expected=record.get('file_sha256')
        if not path:continue
        key=os.path.normcase(str(Path(path).resolve()))
        if key in unique and unique[key]['file_sha256']!=expected:raise ValueError('CONFLICTING_SOURCE_SHA: '+path)
        unique[key]=record
    for i,record in enumerate(unique.values()):
        if cancel is not None and cancel.is_set():raise InterruptedError('Weryfikacja anulowana')
        if progress and i%500==0:progress(f'Weryfikacja zapisanych źródeł: {i}/{len(unique)}')
        if file_sha(record['source_path'])!=record['file_sha256']:raise ValueError('SOURCE_SHA_CHANGED: '+record['source_path'])
    return len(unique)


def prepare_saved_export(graph,state,*,progress=None,cancel=None):
    state=hydrate_saved_sources(state)
    records=[p for p in state['proof'].values() if p['status']=='AVAILABLE']
    records += [dict(source_path=e['source_path'],file_sha256=e['sha256']) for e in graph['evidence'].values() if e['status'] in {'AVAILABLE','NOT_RECHECKED'}]
    records += saved_case_proofs(state)
    verify_records(records,progress=progress,cancel=cancel)
    verified=copy.deepcopy(graph)
    for ref in verified['evidence'].values():
        if ref['status']=='NOT_RECHECKED':ref.update(status='AVAILABLE',actual_sha256=ref['sha256'])
    for node in verified['nodes'].values():
        if 'saved_availability' in node:node['availability']=node.pop('saved_availability')
    verified['source_verification']='VERIFIED_FOR_EXPORT'
    return verified,state


def saved_case_proofs(state,pair=None):
    """Saved prediction records; photographs/crops also check their bytes on display."""
    from ..ranking.eval396 import contained
    campaign=state.get('campaign') or {};rows=[]
    root=campaign.get('run_dir')
    if root:
        for relative,digest in campaign.get('ledger',{}).get('ledger',{}).get('records',{}).items():
            if pair and '/'+pair+'/' not in '/'+relative:continue
            rows.append(dict(source_path=str(contained(root,relative)),file_sha256=digest))
        rows += [p for p in state.get('proof',{}).values() if Path(p['source_path']).parent==Path(root) and p['status']=='AVAILABLE']
    mz=state.get('verified_mz') or {};mz_root=mz.get('runs_dir');selection=mz.get('selection_dir')
    for path,digest in mz.get('source_files',{}).items():
        p=Path(path)
        if (mz_root and p.is_relative_to(Path(mz_root))) or (selection and p.parent==Path(selection)):
            rows.append(dict(source_path=path,file_sha256=digest))
    return rows


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def latest(paths):
    paths=[Path(p) for p in paths if Path(p).is_file()]
    return str(max(paths,key=lambda p:(p.stat().st_mtime_ns,str(p))).resolve()) if paths else None


def discover(repo_root, runs=()):
    root=Path(repo_root).resolve();output=root/'output';wanted={str(_run_like_dict(r).get('id')) for r in runs}
    candidates=list(output.glob('*/delivery/*/verification/fresh_native_audit.json'))
    candidates+=list(output.glob('*/DELIVERY/native/training_evidence_*/audit.json'))
    eligible=[]
    for path in candidates:
        try:
            doc=read(path)
            if doc.get('schema')=='alpr.native_training_audit.v1' and wanted.issubset({str(r['run_id']) for r in doc['runs']}):eligible.append(path)
        except (OSError,ValueError,KeyError):pass
    return dict(repo_root=str(root),audit=latest(eligible),
        augmentation=latest(output.glob('*/delivery/*/verification/final_augmentation_evidence.json')),
        cohorts=latest(output.glob('*/DELIVERY/native/training_evidence_*/audit.json')),
        case_index=latest(output.glob('*/DELIVERY/native/case_evidence_*/examples.json')),
        case_supplement=latest(output.glob('*/native/case_supplement_*/examples.json')),
        archive_identity=latest(output.glob('*/archive_identity/archive_identity.json')),
        closure=latest(output.glob('*/closure_evidence/closure.json')),
        training_machine=latest(output.glob('*/training_machine_evidence/evidence.json')),
        history_author=latest(output.glob('*/history_inputs/author_statement.json')),
        history_docs=latest(output.glob('*/history_inputs/sorter_docs.json')),
        package=latest(output.glob('*/EVAL396_reference_v2.alprdataset')),
        f6=latest(output.glob('*/delivery/*/verification/original_f6_compatibility.json')),
        distribution=latest(output.glob('*/P1_delivery_receipt.json')),
        distribution_test=latest(output.glob('*/P1_distribution/launcher_receipt.json')))


def sealed_file(path):
    """Check an existing delivery manifest, without treating the manifest as authority over actions."""
    path=Path(path).resolve()
    for parent in path.parents:
        for name in ('MANIFEST_SHA256.csv','DELIVERY_SHA256.csv'):
            manifest=parent/name
            if not manifest.is_file():continue
            rel=path.relative_to(parent).as_posix()
            with manifest.open(encoding='utf-8-sig',newline='') as stream:
                rows=[r for r in csv.DictReader(stream) if (r.get('path') or r.get('file') or '').replace('\\','/')==rel]
            if len(rows)!=1 or file_sha(path)!=rows[0]['sha256']:raise ValueError('SAVED_EXPORT_SHA_CHANGED: '+str(path))
            return {'manifest':str(manifest),'file_sha256':rows[0]['sha256']}
    raise ValueError('SAVED_EXPORT_MANIFEST_MISSING: '+str(path))


def load_sources(paths, *, progress=None):
    state=dict(paths=dict(paths),issues=[],proof={},audit=None,augmentation=None,cohorts=None,campaign=None,
               paired=None,examples=[],package=None,f6=None,distribution=None,verified_mz=None,architectures={})
    memo={}
    def announce(value):
        if progress:progress(value)
    def verify(path,expected=None):
        path=str(Path(path).resolve())
        if path not in memo:memo[path]=file_sha(path)
        actual=memo[path];status='MISSING' if actual is None else 'CHANGED' if expected is not None and actual!=expected else 'AVAILABLE'
        state['proof'][path]=dict(source_path=path,file_sha256=expected if expected is not None else actual,actual_sha256=actual,status=status)
        if status!='AVAILABLE':state['issues'].append(dict(source=path,reason=status))
        return status=='AVAILABLE'
    def native_json(key,seal=True):
        path=paths.get(key)
        if not path:
            state['issues'].append(dict(source=key,reason='NOT_REGISTERED'));return None
        try:
            if seal:sealed_file(path)
            verify(path);return read(path)
        except (OSError,ValueError) as exc:
            state['issues'].append(dict(source=str(path),reason=str(exc)));return None
    announce('Odczyt zapisanych audytów — bez ponawiania analizy treningów.')
    state['audit']=audit=native_json('audit')
    if audit:
        proofs=[]
        for d in audit['datasets'].values():proofs.extend(d['proof'])
        for r in audit['runs']:proofs.extend(r['proof'])
        for index,p in enumerate(proofs):
            if index%1800==0:announce(f'Kontrola SHA zachowanych źródeł: {index}/{len(proofs)}')
            verify(p['source_path'],p['file_sha256'])
        for r in audit['runs']:
            log=(r.get('effective',{}).get('proof') or {}).get('source_path')
            lines=[]
            if log and verify(log,(r.get('effective',{}).get('proof') or {}).get('file_sha256')):
                lines=[s.strip() for s in text(log,errors='replace').splitlines() if re.search(r'YOLO.*summary.*parameters',s,re.I)]
            name=Path(r['input_checkpoint'].get('path') or '').name
            declared=re.search(r'(yolo\d+[nsmlx](?:-pose)?)',name,re.I)
            state['architectures'][r['run_id']]=dict(declared_initial_architecture=declared.group(1) if declared else None,
                summary_line=lines[0] if lines else None,source_log=log,method='DIRECT_LOG_AND_CHECKPOINT_BINDING' if lines else 'DECLARED_CHECKPOINT_NAME' if declared else 'UNKNOWN')
        # Only explicit, hash-consistent parent links can transmit an architecture designation.
        indexed={r['run_id']:r for r in audit['runs']}
        for _ in range(len(indexed)):
            for r in indexed.values():
                parent=indexed.get(r.get('parent_run_id'));a=state['architectures'][r['run_id']]
                if parent and r['input_checkpoint'].get('sha256')==parent['output_checkpoint'].get('sha256') and not a['declared_initial_architecture']:
                    inherited=state['architectures'][parent['run_id']]['declared_initial_architecture']
                    if inherited:a.update(declared_initial_architecture=inherited,method='VERIFIED_PARENT_CHECKPOINT_CHAIN')
    state['cohorts']=native_json('cohorts')
    if state['cohorts']:
        for p in state['cohorts'].get('populations',[]):
            if p.get('proof'):verify(p['proof']['source_path'],p['proof']['file_sha256'])
        if audit:
            old={d['dataset_id']:d['current_fingerprint'].get('split_sha256') for d in state['cohorts']['datasets'].values()}
            if any(old.get(d['dataset_id'])!=d['current_fingerprint'].get('split_sha256') for d in audit['datasets'].values()):
                state['issues'].append(dict(source='cohorts',reason='COHORT_AUDIT_DATASETS_DIFFER'));state['cohorts']=None
    state['augmentation']=aug=native_json('augmentation')
    if aug:
        if audit and {r['run_id'] for d in aug['datasets'] for r in d['runs']} - {r['run_id'] for r in audit['runs']}:
            state['issues'].append(dict(source='augmentation',reason='UNBOUND_RUNS'));state['augmentation']=aug=None
        else:
            for p in aug.get('proof',[]):verify(p['source_path'],p['file_sha256'])
    campaign_path=(aug or {}).get('comparison',{}).get('source_run')
    if campaign_path:
        try:
            from ..ranking.e2e_eval_runner import load_campaign
            from ..ranking.eval396 import load_eval396
            announce('Natywny odczyt EVAL396 i rekordów GT/predykcji; bez inferencji.')
            state['campaign']=load_campaign(campaign_path)
            announce('Natywny odczyt zapisanych wyników na cropach GT.')
            state['verified_mz']=load_eval396(state['campaign']['protocol']['selection_dir'])
            for name in ('protocol.json','scoring.json','scoring_reference.json','completion_manifest.json','approval.json'):
                p=Path(campaign_path)/name
                if p.is_file():verify(p)
            for p,sha in state['verified_mz'].get('source_files',{}).items():verify(p,sha)
        except Exception as exc:
            state['issues'].append(dict(source=str(campaign_path),reason='NATIVE_EVAL_READ_FAILED: '+str(exc)))
    examples=native_json('case_index')
    if examples is not None:
        parent=Path(paths['case_index']).parent
        try:
            for name in ('paired_cases.json','provenance.json'):
                sealed_file(parent/name);verify(parent/name)
            provenance=read(parent/'provenance.json')
            for p,sha in provenance['source_files'].items():
                if not verify(p,sha):raise ValueError('PAIRED_EVIDENCE_SOURCE_CHANGED')
            if state['campaign'] and Path(provenance['source_run']).resolve()!=Path(state['campaign']['run_dir']).resolve():raise ValueError('PAIRED_CAMPAIGN_DIFFERS')
            for item in examples:
                p=parent/item['figure']
                if verify(p,item['figure_sha256']):state['examples'].append(dict(item,path=str(p)))
            state['paired']=read(parent/'paired_cases.json');state['paired_path']=str(parent/'paired_cases.json')
        except Exception as exc:state['issues'].append(dict(source=str(parent),reason=str(exc)))
    if paths.get('package'):
        try:
            from ..ranking.research_dataset import DatasetPackage
            announce('Kontrola pakietu fotografii i GT EVAL396.')
            package=DatasetPackage(paths['package'])
            try:
                state['package']=dict(path=str(package.path),sha256=package.sha256,counts=package.counts,
                    characteristics=package.characteristics(),scenes=[s['sha256'] for s in package.scenes])
                if state['campaign'] and set(state['package']['scenes'])!={s['sha256'] for s in state['campaign']['reference']}:raise ValueError('PACKAGE_COHORT_DIFFERS_FROM_EVAL')
                verify(package.path,package.sha256)
            finally:package.close()
        except Exception as exc:state['package']=None;state['issues'].append(dict(source=paths['package'],reason=str(exc)))
    compat=native_json('f6')
    if compat:
        try:
            if not verify(compat['archive'],compat['archive_sha256']):raise ValueError('F6_ARCHIVE_CHANGED')
            path=compat['legacy_evaluation_path']
            if not verify(path,compat['legacy_evaluation_sha256']):raise ValueError('F6_REPORT_CHANGED')
            report=read(path);state['f6']=dict(compatibility=compat,report=report,path=path,
                first_counts=dict(Counter(r['status'] for r in report['rows'])))
        except Exception as exc:state['issues'].append(dict(source=paths['f6'],reason=str(exc)))
    state['distribution']=native_json('distribution',seal=False)
    state['distribution_test']=native_json('distribution_test',seal=False)
    if state['distribution']:
        p=state['distribution'].get('delivered_archive') or state['distribution'].get('archive')
        if p:state['distribution']['integrity_verified']=verify(p,state['distribution'].get('sha256'))
    attach_acceptance_sources(state)
    enrich_training_ends(state)
    attach_closure_sources(state)
    attach_training_machine_sources(state)
    attach_preparation_history(state)
    announce('Zapisane dowody gotowe. Braki zachowano jawnie.')
    return state


def history_paths(repo_root):
    """Known surviving metadata only. Never enumerate or decode the original photo pool."""
    root=Path(repo_root);base=root/'Workspace/E-MZ-DN-01';sort=base/'eval_sorted'
    frozen=base/'frozen_gt/E-MZ-DN-01_GT_FREEZE_20261009';selection=base/'evaluation_selections/E-MZ-DN-01_EVAL396_20261009'
    paths={
        'session':sort/'sorting_session.json','manifest':sort/'sorting_manifest.json',
        'manifest_csv':sort/'sorting_manifest.csv','draft':sort/'sorting_draft.json',
        'source_freeze':sort/'E-MZ-DN-01_eval_freeze.json','import':base/'eval_import_manifest.csv',
        'gt_freeze':frozen/'freeze_manifest.json','gt_sources':frozen/'source_inventory.json',
        'extract':frozen/'extract_manifest.json','mz_assist':frozen/'last_detection_summary.json',
        'selection':selection/'selection_manifest.json','included':selection/'included_scenes.json','excluded':selection/'excluded_scenes.json',
        'mt_assist':root/'Workspace/9_projects/E-MZ-DN-01_eval_28DB49/2_auto_annotations/run_001_20261006_213206/run_manifest.json',
        'pz3':root/'Workspace/9_projects/MZ_finalny_2026_17596F/3_cropped_characters/run_001_20260923_013511/export_summary.json',
        'pz2_history':root/'docs/DZIENNIK_ARCHITEKTURY_I_ZMIAN_aktualny_2026-10-05.md',
        'mt_preparation':root/'docs/dataset_po_przygotowaniu_2026_09_06.md',
        'migration':root/'docs/podlaczanie_przeniesionych_projektow.md'}
    return {k:str(p.resolve()) for k,p in paths.items()}


def attach_preparation_history(state):
    """Project saved sorting/GT records into a read-only history, without running an audit.

    Hashes identify records, never the platform or author of a photograph. Independent
    sections fail closed; an absent original scan may use an explicitly historical count.
    """
    state.pop('preparation_history',None)
    paths=state['paths'];author_path=paths.get('history_author')
    if not author_path:return state
    h=dict(schema='alpr.preparation_history.v1',sources={},checks={},issues=[],scan=None,selection=None,pz2=None)
    def saved(key,path,*,expected=None,method='DIRECT_RECORD',seal=False):
        p=Path(path).resolve()
        if seal:sealed_file(p)
        before=file_sha(p)
        if not before:raise ValueError('HISTORY_SOURCE_MISSING: '+str(p))
        if expected and before!=expected:raise ValueError('HISTORY_SOURCE_CHANGED: '+str(p))
        raw=p.read_text(encoding='utf-8-sig')
        if file_sha(p)!=before:raise ValueError('HISTORY_SOURCE_CHANGED_DURING_READ: '+str(p))
        old=state['proof'].get(str(p))
        if old and old.get('file_sha256')!=before:raise ValueError('HISTORY_PRIOR_PROOF_CHANGED: '+str(p))
        h['sources'][key]=dict(path=str(p),sha256=before,method=method)
        state['proof'].setdefault(str(p),dict(source_path=str(p),file_sha256=before,actual_sha256=before,status='AVAILABLE'))
        if p.suffix=='.json':return json.loads(raw)
        if p.suffix=='.csv':return list(csv.DictReader(raw.splitlines()))
        return raw
    def issue(section,exc):
        h['issues'].append(dict(section=section,reason=str(exc)));h['checks'][section]=False
    try:
        author=saved('author',author_path,method='AUTHOR_STATEMENT',seal=True)
        if author.get('schema')!='alpr.research_history_author.v1' or author.get('method')!='AUTHOR_STATEMENT':raise ValueError('HISTORY_AUTHOR_SCHEMA')
        saved('handoff',author['source_file'],expected=author['source_sha256'],method='AUTHOR_STATEMENT')
        h['author']=author
    except (OSError,ValueError,KeyError,TypeError) as exc:
        state['issues'].append(dict(source=str(author_path),reason=str(exc)));return state
    inputs=history_paths(paths['repo_root']);docs={}
    for key,path in inputs.items():
        try:docs[key]=saved(key,path,method='HISTORICAL_RECORD' if key in ('pz2_history','mt_preparation','migration') else 'DIRECT_RECORD')
        except (OSError,ValueError,KeyError) as exc:issue(key,exc)
    if paths.get('history_docs'):
        try:h['sorter_documentation']=saved('sorter_docs',paths['history_docs'],method='HISTORICAL_RECORD',seal=True)
        except (OSError,ValueError) as exc:issue('sorter_docs',exc)
    session=docs.get('session');manifest=docs.get('manifest');draft=docs.get('draft')
    try:
        if session:
            counts=Counter(r['decision'] for r in session['records'])
            allowed={'unlabeled','excluded_model_overlap','duplicate_candidate','unreadable'}
            if set(counts)-allowed:raise ValueError('HISTORY_SCAN_UNSUPPORTED_DECISIONS')
            h['scan']=dict(total=len(session['records']),eligible=counts['unlabeled'],
                **{k:counts[k] for k in ('excluded_model_overlap','duplicate_candidate','unreadable')},
                method='DIRECT_RECORD',models=[{k:m.get(k) for k in ('model_id','role','dataset_id','inventory_sha256','source_scene_hash_count')} for p in session['packages'] for m in p['models']],experiment_contract=session.get('experiment_contract'),
                session_id=session['session_id'],individually_reviewed=None)
            h['checks']['scan']=True
        else:
            h['scan']=dict(author.get('historical_prescan_fallback') or {},method='HISTORICAL_RECORD',individually_reviewed=None)
            h['checks']['scan']=False
        if manifest and draft and session:
            if len({x['session_id'] for x in (session,manifest,draft)})!=1:raise ValueError('HISTORY_SESSION_ID_MISMATCH')
            if draft['session_sha256']!=h['sources']['session']['sha256']:raise ValueError('HISTORY_DRAFT_SESSION_SHA')
            selected=[r for r in manifest['records'] if r['decision']=='labeled']
            selected_map=Counter((r['candidate_sha256'],r['bucket_name']) for r in selected)
            draft_map=Counter((r['sha256'],r['bucket']) for r in draft['exports'].values())
            labels=Counter(draft['labels'].values());domains=Counter(r['bucket_name'] for r in selected)
            if selected_map!=draft_map or labels!=domains or any(draft['labels'].get(k)!=v['bucket'] for k,v in draft['exports'].items()):raise ValueError('HISTORY_MANUAL_SELECTION_MISMATCH')
            counts=manifest['counts']
            if counts['labeled']!=len(selected) or counts['buckets']!=dict(domains) or counts['copied']!=sum(r['export_status']=='copied' for r in selected):raise ValueError('HISTORY_MANIFEST_COUNT_MISMATCH')
            frozen=docs['source_freeze'];source_map=Counter((r['sha256'],r['bucket']) for r in frozen['files'])
            import_map=Counter((r['sha256'],r['domain']) for r in docs['import'])
            gt_map=Counter((r['sha256'],r['domain']) for r in docs['gt_sources'])
            if not selected_map==source_map==import_map==gt_map:raise ValueError('HISTORY_FROZEN_SOURCE_MISMATCH')
            if frozen['total']!=len(selected) or frozen['day']!=domains['DAY'] or frozen['night']!=domains['NIGHT']:raise ValueError('HISTORY_SOURCE_FREEZE_COUNTS')
            for key in ('session','manifest','manifest_csv'):
                if frozen['audit_files'][Path(inputs[key]).name]!=h['sources'][key]['sha256']:raise ValueError('HISTORY_FROZEN_SORTER_SHA')
            h['manual']=dict(total=len(selected),domains=dict(domains),copied=counts['copied'],method='DIRECT_RECORD',selection_is_random=False)
            h['checks']['manual_to_frozen']=True
    except (OSError,ValueError,KeyError,TypeError) as exc:issue('manual_to_frozen',exc)
    try:
        selection=docs['selection'];gt=docs['gt_freeze'];included=docs['included'];excluded=docs['excluded'];all_sources=docs['gt_sources']
        for key in ('included','excluded'):
            if selection['files'][Path(inputs[key]).name]!=h['sources'][key]['sha256']:raise ValueError('HISTORY_SELECTION_MEMBER_SHA')
        from ..ranking.eval396 import digest
        # This historical contract stores a canonical JSON digest, not the raw file SHA.
        source_digest=digest(docs['gt_sources'])
        if gt['files']['source_inventory.json']!=source_digest:raise ValueError('HISTORY_GT_SOURCE_SHA')
        refs=selection['references']
        if refs['parent_freeze_fingerprint_sha256']!=gt['freeze_fingerprint_sha256'] or refs['parent_source_inventory_sha256']!=source_digest:raise ValueError('HISTORY_PARENT_FREEZE_MISMATCH')
        def identities(rows):return Counter((r['sha256'],r['domain']) for r in rows)
        inc=identities(included);exc=identities(excluded)
        if inc & exc or inc+exc!=identities(all_sources):raise ValueError('HISTORY_SELECTION_PARTITION')
        domains=Counter(r['domain'] for r in included)
        if selection['counts']['scenes']!=dict(ALL=len(included),**dict(domains)) or selection['excluded_source_count']!=len(excluded):raise ValueError('HISTORY_SELECTION_COUNTS')
        if selection.get('not_a_gt_freeze') is not True or selection['created_at_utc']<gt['created_at_utc']:raise ValueError('HISTORY_GT_CHRONOLOGY')
        campaign=state.get('campaign')
        if campaign and {r['sha256'] for r in included}!={r['sha256'] for r in campaign['reference']}:raise ValueError('HISTORY_EVAL_COHORT_MISMATCH')
        h['selection']=dict(counts=selection['counts'],excluded=excluded,excluded_domains=dict(Counter(r['domain'] for r in excluded)),
            gt_counts=gt['counts'],gt_created=gt['created_at_utc'],created=selection['created_at_utc'],fingerprint=selection['selection_fingerprint_sha256'],method='DIRECT_RECORD')
        h['checks']['selection']=True
    except (OSError,ValueError,KeyError,TypeError) as exc:issue('selection',exc)
    try:
        raw=docs['pz2_history'];marker='Po naprawie i promocji 33 rekordów pakietu końcowy stan PZ2/AZ'
        block=raw[raw.index(marker):].split('az_revisions',1)[0]
        counts={k:int(re.search(r'- '+k+r':\s*`(\d+)`',block).group(1)) for k in ('records','approved','excluded','pending')}
        pz3=docs['pz3']
        if counts['records']!=pz3['total_count'] or counts['approved']!=pz3['exportable_plate_count'] or counts['approved']+counts['excluded']+counts['pending']!=counts['records']:raise ValueError('HISTORY_PZ2_PZ3_COUNTS')
        h['pz2']=dict(counts,characters=pz3['exportable_char_count'],method='HISTORICAL_RECORD',export_method='DIRECT_RECORD')
        h['checks']['pz2']=True
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:issue('pz2',exc)
    for key in ('mt_assist','mz_assist','extract'):
        if key in docs:h[key]=docs[key]
    h['saved_results']=[]
    cache=(state.get('campaign') or {}).get('protocol',{}).get('cache_dir')
    mz=state.get('verified_mz') or {}
    result_paths=([(str(Path(cache)/m['label']/'summary.json'),'MT — '+m['label']) for m in (state.get('campaign') or {}).get('protocol',{}).get('mt_models',[])] if cache else [])
    result_paths += [(p,'MZ GT-crop — zapisane porównanie') for p in mz.get('source_files',{}) if Path(p).name=='comparison.json' and str(mz.get('runs_dir')) in p]
    for i,(path,label) in enumerate(result_paths):
        key='saved_result_'+str(i)
        try:
            saved(key,path,expected=mz.get('source_files',{}).get(path));h['saved_results'].append(dict(key=key,label=label))
        except (OSError,ValueError) as exc:issue(key,exc)
    h['complete_click_journal']=False;h['photo_pool_rescanned']=False
    state['preparation_history']=h
    state['issues'].extend(dict(source='preparation_history:'+i['section'],reason=i['reason']) for i in h['issues'])
    return state


def attach_acceptance_sources(state):
    """Attach a sealed additive catalogue / archive inspection to existing sources."""
    def checked(path,expected=None):
        absolute=str(Path(path).resolve());actual=file_sha(absolute)
        if not actual or expected is not None and actual!=expected:raise ValueError('ACCEPTANCE_SOURCE_CHANGED: '+absolute)
        state['proof'].setdefault(absolute,dict(source_path=absolute,file_sha256=expected or actual,actual_sha256=actual,status='AVAILABLE'))
        return actual
    path=state['paths'].get('case_supplement')
    if path:
        try:
            sealed_file(path);checked(path);parent=Path(path).parent;provenance_path=parent/'provenance.json';sealed_file(provenance_path);checked(provenance_path);provenance=read(provenance_path)
            campaign=state.get('campaign')
            if not campaign or Path(provenance['source_run']).resolve()!=Path(campaign['run_dir']).resolve():raise ValueError('SUPPLEMENT_CAMPAIGN_DIFFERS')
            for source,digest in provenance['source_files'].items():checked(source,digest)
            additions=[];existing={(e['pair'],e['scene_sha256'],e['plate_id']) for e in state.get('examples',[])}
            for entry in read(path):
                key=(entry['pair'],entry['scene_sha256'],entry['plate_id'])
                if key in existing:continue
                figure=(parent/entry['figure']).resolve()
                if not figure.is_relative_to(parent.resolve()):raise ValueError('SUPPLEMENT_FIGURE_ESCAPE')
                sealed_file(figure);checked(figure,entry['figure_sha256']);additions.append(dict(entry,path=str(figure)));existing.add(key)
            state['examples'].extend(additions);state['supplement_provenance']=provenance
        except (OSError,ValueError,KeyError) as exc:state['issues'].append(dict(source=path,reason=str(exc)))
    path=state['paths'].get('archive_identity')
    if path:
        try:
            sealed_file(path);checked(path);report=read(path)
            if report.get('schema')!='alpr.archive.identity.v1':raise ValueError('ARCHIVE_IDENTITY_SCHEMA')
            for source,digest in report['source_files'].items():checked(source,digest)
            state['archive_identity']=report
        except (OSError,ValueError,KeyError) as exc:state['issues'].append(dict(source=path,reason=str(exc)))
    return state


def enrich_training_ends(state):
    """Read actual end-of-training messages; do not infer early stop from epoch counts."""
    for run in (state.get('audit') or {}).get('runs',[]):
        proof=run.get('effective',{}).get('proof') or {};path=proof.get('source_path')
        result=dict(status='UNKNOWN',source_log=path,completion_lines=[],early_stopping_lines=[])
        if path and file_sha(path)==proof.get('file_sha256'):
            lines=text(path,errors='replace').splitlines()
            for i,line in enumerate(lines,1):
                line=re.sub(r'\x1b\[[0-9;]*m','',line).strip()
                match=re.match(r'(\d+) epochs completed',line)
                if match:result['completion_lines'].append(dict(line=i,text=line,epochs=int(match.group(1))))
                if 'EarlyStopping:' in line:result['early_stopping_lines'].append(dict(line=i,text=line))
            if result['early_stopping_lines']:result['status']='DIRECT_EARLY_STOP'
            elif any(r['epochs']==run['epochs_executed']==run['requested'].get('epochs') for r in result['completion_lines']):result['status']='COMPLETED_CONFIGURED_EPOCHS'
        state.setdefault('architectures',{}).setdefault(run['run_id'],{})['termination']=result
    return state


def attach_closure_sources(state):
    """Accept an additive sealed audit only while its original inputs still match."""
    state.pop('closure',None)
    path=state['paths'].get('closure')
    if not path:return state
    try:
        sealed_file(path);doc=read(path)
        if doc.get('schema')!='alpr.research_closure.v1':raise ValueError('CLOSURE_SCHEMA')
        campaign=state.get('campaign')
        if not campaign or Path(doc['source_run']).resolve()!=Path(campaign['run_dir']).resolve():raise ValueError('CLOSURE_CAMPAIGN_DIFFERS')
        parent=Path(path).resolve().parent
        for artifact in doc['artifacts']:
            if not Path(artifact).resolve().is_relative_to(parent):raise ValueError('CLOSURE_ARTIFACT_ESCAPE')
            sealed_file(artifact)
        records=doc['q8']['cases'];scene_ids={r['sha256'] for r in campaign['reference']}
        if not 20<=len(records)<=30 or len({r['scene_sha256'] for r in records})!=len(records):raise ValueError('CLOSURE_REVIEW_DISTINCT_SCENES')
        if any(r['scene_sha256'] not in scene_ids for r in records):raise ValueError('CLOSURE_REVIEW_SOURCE')
        checked={}
        for source,expected in dict(doc['source_files'],**{str(Path(path).resolve()):file_sha(path)}).items():
            actual=file_sha(source)
            if not actual or actual!=expected:raise ValueError('CLOSURE_SOURCE_CHANGED: '+source)
            checked[str(Path(source).resolve())]=dict(source_path=str(Path(source).resolve()),file_sha256=expected,actual_sha256=actual,status='AVAILABLE')
        for source,value in checked.items():state['proof'].setdefault(source,value)
        state['closure']=doc
    except (OSError,ValueError,KeyError,TypeError) as exc:state['issues'].append(dict(source=path,reason=str(exc)))
    return state


def attach_training_machine_sources(state):
    """An additive remote-audit layer; original local datasets and histories remain intact."""
    state.pop('training_machine',None)
    path=state['paths'].get('training_machine')
    if not path:return state
    try:
        sealed_file(path);doc=read(path)
        if doc.get('schema')!='alpr.training_machine_evidence.v1':raise ValueError('TRAINING_MACHINE_SCHEMA')
        audit=state.get('audit') or {};datasets={d['dataset_id']:(k,d) for k,d in audit.get('datasets',{}).items()};runs={r['run_id']:r for r in audit.get('runs',[])}
        for b in doc['dataset_bindings']:
            key,d=datasets[b['dataset_id']]
            if key!=b['dataset_key'] or d['current_fingerprint'].get('split_sha256')!=b['split_sha256']:raise ValueError('TRAINING_MACHINE_DATASET_BINDING')
        for b in doc['run_bindings']:
            r=runs[b['run_id']]
            if r['output_checkpoint'].get('sha256')!=b['checkpoint_sha256'] or r['best']['proof']['results_csv']['file_sha256']!=b['results_sha256'] or r['best'].get('best_epoch')!=b['best_epoch']:raise ValueError('TRAINING_MACHINE_RUN_BINDING')
        checked={}
        source_files=dict(doc['source_files']);source_files.update(doc['archive_members']);source_files[doc['archive']['path']]=doc['archive']['sha256'];source_files[str(Path(path).resolve())]=file_sha(path)
        for source,expected in source_files.items():
            actual=file_sha(source)
            if not actual or actual!=expected:raise ValueError('TRAINING_MACHINE_SOURCE_CHANGED: '+source)
            absolute=str(Path(source).resolve());checked[absolute]=dict(source_path=absolute,file_sha256=expected,actual_sha256=actual,status='AVAILABLE')
        for source,proof in checked.items():state['proof'].setdefault(source,proof)
        state['training_machine']=doc
    except (OSError,ValueError,KeyError,TypeError) as exc:state['issues'].append(dict(source=path,reason=str(exc)))
    return state
