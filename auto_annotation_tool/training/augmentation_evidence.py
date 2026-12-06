"""Read-only augmentation pairs attached to native Z4 training evidence."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from pathlib import Path, PureWindowsPath
from datetime import datetime
import csv
import hashlib
import io
import json
import math
import uuid
from PIL import Image, ImageDraw, ImageFont, ImageOps
from .evidence_audit import json_file, _write_csv
from .run_evidence import file_sha, source

LIMIT = ('DAY/NIGHT opisuje profil syntetyków, nie domenę sceny. Syntetyki nie są niezależnymi scenami. '
         'Wyniki EVAL396 porównują całe konfiguracje; zmieniały się również epoki i parametry fine-tuningu. '
         'Brak kontrolowanej ablacji nie pozwala przypisać różnicy wyłącznie augmentacji.')


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError('Anulowano; wynik nie został opublikowany.')


def relative_path(root, value, declared_root=None):
    """Only an exact manifest path, optionally rebased from its declared old root."""
    if not isinstance(value, str) or not value or '\x00' in value:
        raise ValueError('PATH_NOT_RECORDED')
    candidate = PureWindowsPath(value)
    if '..' in candidate.parts:
        raise ValueError('UNSAFE_PATH')
    if candidate.is_absolute():
        for base in (str(root), declared_root):
            if not base:
                continue
            try:
                candidate = candidate.relative_to(PureWindowsPath(base))
                break
            except ValueError:
                pass
        else:
            raise ValueError('ABSOLUTE_PATH_OUTSIDE_DECLARED_DATASET')
    if candidate.drive or candidate.root or any(':' in p for p in candidate.parts):
        raise ValueError('UNSAFE_PATH')
    path = Path(root).joinpath(*candidate.parts).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('PATH_ESCAPES_DATASET')
    return path


def verify_proof(proof):
    if file_sha(proof['source_path']) != proof['file_sha256']:
        raise ValueError('SOURCE_SHA_CHANGED: ' + proof['source_path'])


def discover_campaigns(audit):
    roots = set()
    for run in audit['runs']:
        for parent in Path(run['source_run'].get('output_dir', '')).resolve().parents:
            if parent.name == 'Workspace':
                roots.add(parent)
                break
    return sorted({str(p.parent) for root in roots
                   for pattern in ('*/evaluation_runs/EVAL396_E2E_run_*/completion_manifest.json',
                                   'evaluation_runs/EVAL396_E2E_run_*/completion_manifest.json')
                   for p in root.glob(pattern)})


def load_comparison(path, audit):
    """The existing native reader verifies protocol, files and scoring against raw."""
    from ..ranking.e2e_eval_runner import load_campaign
    from ..ranking.e2e_eval_report import summary_rows
    report = load_campaign(path)
    protocol = report['protocol']
    if report['status'] != 'COMPLETE' or protocol.get('evidence_kind') != 'EVAL396_MEASUREMENT':
        raise ValueError('COMPLETE_NATIVE_EVAL396_REQUIRED')
    bindings = {}
    for role in ('mt', 'mz'):
        for model in protocol[role + '_models']:
            matches = [r for r in audit['runs'] if r['output_checkpoint'].get('sha256') == model['checkpoint_sha256']]
            if len(matches) == 1:
                r = matches[0]
                bindings[model['label']] = dict(run_id=r['run_id'], dataset_key=r['dataset_audit_key'],
                    checkpoint_sha256=model['checkpoint_sha256'], parent_run_id=r.get('parent_run_id'))
    pairs = {p['id']: p for p in protocol['pairs']}
    rows = []
    for row in summary_rows(report):
        pair = pairs[row['pair']]
        bound = {role: bindings.get(pair[role]) for role in ('mt', 'mz')}
        rows.append(dict(row, mt=pair['mt'], mz=pair['mz'], bindings=bound,
            binding_status='VERIFIED_CHECKPOINT_SHA' if all(bound.values()) else 'UNBOUND_TO_SELECTED_RUNS',
            protocol_sha256=protocol['protocol_sha256'], selection_sha256=protocol['selection_sha256'],
            gt_freeze_sha256=protocol['gt_freeze_sha256'], source_run=str(Path(path).resolve())))
    proofs = [source(Path(path) / n) for n in ('protocol.json', 'scoring.json', 'scoring_reference.json', 'completion_manifest.json')]
    return dict(status='VERIFIED_NATIVE_RESULT', source_run=str(Path(path).resolve()),
                selection_dir=protocol['selection_dir'], rows=rows, bindings=bindings, proof=proofs)


def build_pairs(audit, *, campaign_path=None, cancel=None, progress=None):
    comparison = dict(status='NOT_AVAILABLE', rows=[], bindings={}, proof=[], reason='No native EVAL396 result selected')
    candidates = discover_campaigns(audit)
    chosen = campaign_path or (candidates[0] if len(candidates) == 1 else None)
    if chosen:
        try:
            comparison = load_comparison(chosen, audit)
        except Exception as exc:
            comparison['reason'] = type(exc).__name__ + ': ' + str(exc)
    elif len(candidates) > 1:
        comparison['reason'] = 'AMBIGUOUS_CAMPAIGNS_SELECT_EXPLICITLY'
    datasets, pairs, proofs = [], [], {}
    for key, data in audit['datasets'].items():
        check_cancel(cancel)
        root = Path(data['path']).resolve()
        manifest_file = root / 'augmentation_manifest.json'
        if not manifest_file.is_file():
            continue
        if progress:
            progress('Pary: ' + root.name)
        recorded = {p['source_path']: p for p in data['proof']}
        if str(manifest_file) not in recorded:
            raise ValueError('AUGMENTATION_MANIFEST_NOT_BOUND_TO_AUDIT')
        for proof in recorded.values():
            check_cancel(cancel); verify_proof(proof); proofs[proof['source_path']] = proof
        augment = json_file(manifest_file, {})
        generated = augment.get('generated_files')
        if not isinstance(generated, list):
            raise ValueError('GENERATED_FILES_LIST_REQUIRED')
        metadata = json_file(root / 'metadata_manifest.json', {}) or {}
        by_original = {}
        for item in metadata.get('items', []):
            try:
                identity = str(relative_path(root, item.get('image_path'), augment.get('dataset_dir')))
            except ValueError:
                continue
            by_original.setdefault(identity, []).append(item)
        native_records = {r['image']: r for r in data['records']}
        associated = [r for r in audit['runs'] if r['dataset_audit_key'] == key]
        aliases = sorted(label for label, binding in comparison['bindings'].items() if binding['dataset_key'] == key)
        role = augment.get('task_target')
        label = ' / '.join(aliases) or (('MT' if role == 'plate' else 'MZ' if role == 'char' else str(role)) + ' — profil bez nazwy DAY/NIGHT')
        item = dict(key=key, path=str(root), dataset_id=data['dataset_id'], label=label, label_source='NATIVE_EVAL_CHECKPOINT_BINDING' if aliases else 'UNRESOLVED',
            role=role, summary=deepcopy(data['summary']), snapshot_matches=data['snapshot_matches'], training_snapshot_status=data['status'],
            cross_split=data['cross_split'], annotation_contract=data['annotation_contract'],
            runs=[{k:r.get(k) for k in ('run_id','parent_run_id','name','input_checkpoint','output_checkpoint','epochs_executed')} for r in associated],
            profile={k:v for k,v in augment.items() if k != 'generated_files'},
            scope=json_file(root / 'augmentation_scope.json', {}), manifest_proof=recorded[str(manifest_file)],
            parameter_scope='GLOBAL_PROFILE_PLUS_PER_IMAGE_SEED; applied sampled parameters only if explicitly recorded')
        duplicates = Counter()
        for record in generated:
            try:
                duplicates[str(relative_path(root, record.get('image'), augment.get('dataset_dir')))] += 1
            except ValueError:
                pass
        for number, record in enumerate(generated):
            check_cancel(cancel)
            row = dict(dataset_key=key, dataset_id=data['dataset_id'], variant=label, role=role, record_index=number,
                run_ids=[r['run_id'] for r in associated], record=deepcopy(record), status='VERIFIED_PAIR', reasons=[], files={},
                seed=record.get('augmentation_seed'), source_key=record.get('source_key'),
                per_image_parameters={k:record[k] for k in ('applied_parameters','applied_profile','applied_transforms') if k in record} or None)
            for field in ('image', 'source_image', 'label', 'source_label'):
                try:
                    path = relative_path(root, record.get(field), augment.get('dataset_dir'))
                    sha = file_sha(path)
                    proof = source(path); proofs[str(path)] = proof
                    if sha is None:
                        row['reasons'].append('MISSING_' + field.upper())
                    elif str(path) not in recorded or recorded[str(path)]['file_sha256'] != sha:
                        row['reasons'].append('UNBOUND_OR_CHANGED_' + field.upper())
                    row['files'][field] = dict(path=str(path), relative=path.relative_to(root).as_posix(), sha256=sha,
                                              hash_scope='CURRENT_BYTES_MATCH_NATIVE_AUDIT' if str(path) in recorded else 'CURRENT_BYTES_ONLY')
                except (ValueError, OSError) as exc:
                    row['reasons'].append(field.upper() + ':' + str(exc))
                    row['files'][field] = dict(path=None, relative=None, sha256=None)
            row['annotation_rows'] = native_records.get(row['files']['image']['path'], {}).get('annotation_rows')
            rel = row['files']['image']['relative']
            row['split'] = Path(rel).parts[1] if rel and len(Path(rel).parts) >= 3 and Path(rel).parts[0] == 'images' else 'UNKNOWN'
            if row['split'] != 'train': row['reasons'].append('SYNTHETIC_OUTSIDE_TRAIN')
            if duplicates[row['files']['image']['path']] > 1: row['reasons'].append('DUPLICATE_SYNTHETIC_MAPPING')
            if row['files']['image']['path'] == row['files']['source_image']['path']: row['reasons'].append('SOURCE_IS_SYNTHETIC_FILE')
            meta = by_original.get(row['files']['source_image']['path'], [])
            row['source_metadata'] = deepcopy(meta[0]) if len(meta) == 1 else None
            if len(meta) > 1: row['reasons'].append('AMBIGUOUS_SOURCE_METADATA')
            if row['reasons']: row['status'] = 'UNKNOWN'
            pairs.append(row)
        selected = [r for r in pairs if r['dataset_key'] == key]
        item['pair_status_counts'] = dict(Counter(r['status'] for r in selected))
        item['manifest_synthetic_records'] = len(generated)
        datasets.append(item)
    for proof in comparison['proof']: proofs[proof['source_path']] = proof
    # Bind run/parent checkpoint evidence used for navigation and comparison.
    for run in audit['runs']:
        for proof in run.get('proof', []):
            proofs[proof['source_path']] = proof
    return dict(schema='alpr.augmentation_pair_evidence.v1', datasets=datasets, pairs=pairs, comparison=comparison,
                campaign_candidates=candidates, proof=list(proofs.values()), limitations=LIMIT, inference_performed=False,
                individual_sampled_parameters_invented=False)


def label_shapes(path, digest, contract, size, orientation):
    if not path or not digest: return [], 'UNKNOWN_LABEL_SOURCE'
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest: raise ValueError('LABEL_SHA_CHANGED')
    if orientation not in (None, 1): return [], 'UNKNOWN_EXIF_LABEL_COORDINATES'
    shape = contract.get('kpt_shape'); names = contract.get('names'); nc = contract.get('nc')
    if nc is None: return [], 'UNKNOWN_LABEL_CONTRACT'
    expected = 5 + (int(shape[0])*int(shape[1]) if shape else 0)
    result = []
    for line in raw.decode('utf-8-sig').splitlines():
        if not line.strip(): continue
        try:
            v = [float(x) for x in line.split()]
            if len(v) != expected or not all(math.isfinite(x) for x in v) or int(v[0]) != v[0] or not 0 <= v[0] < int(nc):
                return [], 'UNKNOWN_LABEL_FORMAT'
            if not all(0 <= x <= 1 for x in v[1:5]) or v[3] <= 0 or v[4] <= 0: return [], 'UNKNOWN_LABEL_GEOMETRY'
            w,h = size; cx,cy,bw,bh = v[1:5]
            points=[]
            if shape:
                if int(shape[1]) not in (2,3): return [], 'UNKNOWN_KEYPOINT_CONTRACT'
                for i in range(5,len(v),int(shape[1])):
                    if not all(0 <= x <= 1 for x in v[i:i+2]): return [], 'UNKNOWN_KEYPOINT_GEOMETRY'
                    points.append((v[i]*w,v[i+1]*h))
            name = names[int(v[0])] if isinstance(names,list) else names.get(int(v[0]),names.get(str(int(v[0])),str(int(v[0])))) if isinstance(names,dict) else str(int(v[0]))
            result.append(dict(label=str(name),bbox=((cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h),points=points))
        except (ValueError,TypeError,IndexError): return [], 'UNKNOWN_LABEL_FORMAT'
    return result, 'VERIFIED_NORMALIZED_DATASET_COORDINATES'


def load_pair_images(row, dataset, *, overlays=True):
    """Decode only the selected two files; never regenerate a synthetic image."""
    images, statuses = [], []
    try:
        for image_key,label_key in (('source_image','source_label'),('image','label')):
            f=row['files'][image_key]
            if not f['path'] or not f['sha256']: raise ValueError('MISSING_' + image_key.upper())
            raw=Path(f['path']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=f['sha256']: raise ValueError('IMAGE_SHA_CHANGED: '+f['path'])
            with Image.open(io.BytesIO(raw)) as source_image:
                orientation=source_image.getexif().get(274,1)
                picture=ImageOps.exif_transpose(source_image).convert('RGB')
            label=row['files'][label_key]
            shapes,status=label_shapes(label['path'],label['sha256'],dataset['annotation_contract'],picture.size,orientation)
            statuses.append(status)
            if overlays and status.startswith('VERIFIED'):
                draw=ImageDraw.Draw(picture);width=max(1,round(min(picture.size)/300))
                for shape in shapes:
                    draw.rectangle(shape['bbox'],outline='#29e5b1',width=width)
                    if shape['points']: draw.line(shape['points']+shape['points'][:1],fill='#ffb743',width=width)
                    draw.text(shape['bbox'][:2],shape['label'],fill='#ffffff',stroke_width=1,stroke_fill='#102020')
            images.append(picture)
        return images,statuses
    except Exception:
        for image in images: image.close()
        raise


def summary_rows(evidence):
    return [dict(dataset_id=d['dataset_id'],variant=d['label'],dataset_path=d['path'],run_ids=[r['run_id'] for r in d['runs']],
                 training_snapshot_status=d['training_snapshot_status'],pair_status_counts=d['pair_status_counts'],**r)
            for d in evidence['datasets'] for r in d['summary']]


def export_evidence(evidence, output_root, *, figures_per_dataset=2, cancel=None, progress=None):
    root=Path(output_root).resolve()
    protected=[Path(d['path']).resolve() for d in evidence['datasets']]
    protected += [Path(p['source_path']).parent.resolve() for p in evidence['proof'] if p.get('source_path')]
    if any(root.is_relative_to(p) for p in protected): raise ValueError('EXPORT_INSIDE_SOURCE_FORBIDDEN')
    if not 2 <= figures_per_dataset <= 4: raise ValueError('Two to four figures per dataset required')
    for proof in evidence['proof']:
        check_cancel(cancel);verify_proof(proof)
    name='augmentation_evidence_'+datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex[:8]
    stage=root/(name+'.partial');stage.mkdir(parents=True,exist_ok=False)
    try:
        _write_csv(stage/'summary.csv',summary_rows(evidence))
        (stage/'summary.json').write_text(json.dumps(dict(schema=evidence['schema'],datasets=evidence['datasets'],comparison=evidence['comparison'],limitations=LIMIT,inference_performed=False),ensure_ascii=False,indent=2),encoding='utf-8')
        _write_csv(stage/'pairs.csv',[dict(dataset_id=r['dataset_id'],variant=r['variant'],role=r['role'],split=r['split'],record_index=r['record_index'],run_ids=r['run_ids'],status=r['status'],reasons=r['reasons'],source_key=r['source_key'],augmentation_seed=r['seed'],per_image_parameters=r['per_image_parameters'],
            **{k+'_'+field:v[field] for k,v in r['files'].items() for field in ('path','relative','sha256')}) for r in evidence['pairs']])
        (stage/'profiles.json').write_text(json.dumps([dict(dataset_id=d['dataset_id'],profile=d['profile'],scope=d['scope'],parameter_scope=d['parameter_scope'],proof=d['manifest_proof']) for d in evidence['datasets']],ensure_ascii=False,indent=2),encoding='utf-8')
        _write_csv(stage/'model_comparison.csv',evidence['comparison']['rows'] or [dict(status='NOT_AVAILABLE',reason=evidence['comparison'].get('reason'))])
        folder=stage/'figures';folder.mkdir();figure_rows=[]
        try: font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
        except OSError: font=ImageFont.load_default()
        for d in evidence['datasets']:
            selected=[r for r in evidence['pairs'] if r['dataset_key']==d['key'] and r['status']=='VERIFIED_PAIR']
            # Deterministic, distinct original crop files, never nearest filename or GT result selection.
            seen=set();chosen=[]
            if d['role']=='plate':
                multiple=next((r for r in selected if (r.get('annotation_rows') or 0)>1),None)
                if multiple is not None:selected=[multiple]+selected
            for r in selected:
                key=r['files']['source_image']['relative']
                if key not in seen: chosen.append(r);seen.add(key)
                if len(chosen)>=figures_per_dataset:break
            for r in chosen:
                check_cancel(cancel)
                images,statuses=load_pair_images(r,d,overlays=False)
                board=Image.new('RGB',(1400,760),'#f1f3f1');draw=ImageDraw.Draw(board)
                try:
                    draw.text((20,12),d['label']+' | '+str(d['dataset_id'])+' | '+r['split'],font=font,fill='black')
                    draw.text((20,38),'Run: '+', '.join(r['run_id'] for r in d['runs']),font=font,fill='black')
                    for i,(im,key,title) in enumerate(zip(images,('source_image','image'),('ORYGINAŁ / CROP','ZAPISANY SYNTETYK'))):
                        im.thumbnail((660,500),Image.Resampling.LANCZOS);x=20+i*700
                        board.paste(im,(x+(660-im.width)//2,80+(500-im.height)//2))
                        draw.text((x,585),title,font=font,fill='black')
                        path=r['files'][key]['relative']
                        for j in range(0,len(path),68):draw.text((x,611+(j//68)*21),path[j:j+68],font=font,fill='black')
                        digest=r['files'][key]['sha256'];draw.text((x,687),'SHA256 '+digest[:32],font=font,fill='black');draw.text((x,710),digest[32:],font=font,fill='black')
                    filename=f'{len(figure_rows)+1:02d}_{d["dataset_id"]}_{r["record_index"]}.png';board.save(folder/filename)
                    figure_rows.append(dict(figure='figures/'+filename,dataset_id=d['dataset_id'],record_index=r['record_index'],variant=d['label'],files=r['files'],overlay='OFF_ORIGINAL_PIXELS_RESIZED_ONLY',label_statuses=statuses))
                finally:
                    board.close()
                    for im in images:im.close()
                if progress:progress('Plansza '+str(len(figure_rows)))
        _write_csv(stage/'figure_index.csv',figure_rows)
        (stage/'provenance.json').write_text(json.dumps(dict(schema=evidence['schema'],sources=evidence['proof'],adapter_sha256=file_sha(__file__),generated_synthetic_images=False,inference_performed=False),ensure_ascii=False,indent=2),encoding='utf-8')
        (stage/'README.md').write_text('# Dowody augmentacji z Z4\n\n'+LIMIT+'\n\nLiczebności pochodzą z natywnego evidence_audit. Pary wynikają wyłącznie z generated_files/source_image. SHA potwierdza bajty w chwili audytu; zgodność historycznego treningu jest osobnym snapshot_matches. Brak źródła pozostaje UNKNOWN. Globalny profil i seed nie są zapisem wszystkich wylosowanych parametrów. Plansze zawierają wyłącznie przeskalowane fizyczne pliki; oryginały pozostają bez zmian.\n',encoding='utf-8')
        for proof in evidence['proof']:
            check_cancel(cancel);verify_proof(proof)
        _write_csv(stage/'manifest_sha256.csv',[dict(path=p.relative_to(stage).as_posix(),sha256=file_sha(p),bytes=p.stat().st_size) for p in sorted(stage.rglob('*')) if p.is_file()])
        check_cancel(cancel);destination=root/name;stage.rename(destination);return destination
    except Exception as exc:
        (stage/'INCOMPLETE.json').write_text(json.dumps(dict(status='CANCELLED' if isinstance(exc,InterruptedError) else 'FAILED',reason=str(exc))),encoding='utf-8')
        raise


def verify_export(path):
    root=Path(path).resolve()
    if root.name.endswith('.partial') or (root/'INCOMPLETE.json').exists():
        raise ValueError('INCOMPLETE_EXPORT')
    seen=set()
    with (root/'manifest_sha256.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            target=relative_path(root,row['path'])
            if row['path'] in seen: raise ValueError('DUPLICATE_EXPORT_RECORD')
            seen.add(row['path'])
            if file_sha(target)!=row['sha256']: raise ValueError('EXPORT_SHA_CHANGED: '+row['path'])
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='manifest_sha256.csv'}
    if actual!=seen: raise ValueError('EXPORT_FILE_INVENTORY_CHANGED')
    return json_file(root/'summary.json')
