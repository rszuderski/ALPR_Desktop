"""PZ1 population contracts. Rendering remains in synthetic_plates.batch.

An allocation reserves normalized plate numbers for the entire experiment,
independently of effect seeds, geometry and raster quality. Evaluation jobs are
immutable across TRAIN revisions. No photograph identity is manufactured here.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import uuid

from . import pz1_procedural_plan as p

REAL_MIXED = 'real_mixed'
SYNTHETIC_TRAIN = 'synthetic_train_real_evaluation'
SYNTHETIC = 'synthetic_experiment'
PROTOCOLS = (REAL_MIXED, SYNTHETIC_TRAIN, SYNTHETIC)
LABELS = {REAL_MIXED: 'Rzeczywisty / mieszany', SYNTHETIC_TRAIN: 'Syntetyczny, ocena realna',
          SYNTHETIC: 'Całkowicie syntetyczny'}
ALLOCATION_SCHEMA = 'alpr.pz1_procedural_allocation.v1'
EXPERIMENT_SCHEMA = 'alpr.pz1_experiment.v1'
ALLOCATION_FILE = 'procedural_allocation.json'
EXPERIMENT_FILE = 'pz1_experiment.json'
ROLES = ('train', 'val', 'test')


def sealed(payload):
    payload = p.clone(payload)
    return dict(payload, sha256=p.fingerprint(payload))


def require_seal(value, schema):
    if not isinstance(value, dict) or value.get('schema') != schema:
        raise ValueError('Nieznany kontrakt protokołu PZ1.')
    payload = {k: v for k, v in value.items() if k != 'sha256'}
    if value.get('sha256') != p.fingerprint(payload):
        raise ValueError('Zmieniono podpisany manifest protokołu PZ1.')
    return value


def synthetic_binding(context, experiment_id=None):
    if context.get('project'):
        raise ValueError('Eksperyment syntetyczny jest dostępny wyłącznie w trybie swobodnym.')
    return dict(source=None, context=p.clone(context), ratios=None, protocol=SYNTHETIC,
                experiment_id=experiment_id or uuid.uuid4().hex)


def normalize_evaluation(value, bound):
    value = p.clone(value or {})
    if set(value) - {'val', 'test', 'reuse_from', 'minimum_accepted', 'frozen_sha256','experiment_id'}:
        raise ValueError('Nieznane ustawienie populacji oceny.')
    if value.get('reuse_from'):
        root = Path(value['reuse_from']).resolve()
        if value.get('frozen_sha256'):
            digest=value['frozen_sha256'];experiment_id=value.get('experiment_id')
            import re
            if not re.fullmatch('[0-9a-f]{64}',str(digest)):raise ValueError('Nieprawidłowy podpis zamrożonej oceny.')
        else:
            receipt = read_experiment(root)
            digest=receipt['sha256'];experiment_id=receipt['allocation']['experiment_id']
        if experiment_id != bound['experiment_id']:
            raise ValueError('Ocena pochodzi z innego eksperymentu.')
        return dict(reuse_from=str(root), frozen_sha256=digest,experiment_id=experiment_id)
    result = {}
    minimum = value.get('minimum_accepted', {})
    for role in ('val', 'test'):
        cfg = p.normalize_config(value.get(role, {}), bound)
        if cfg['mode'] != 'random' or cfg['targets']:
            raise ValueError('Ocena wymaga niezależnego doboru losowego bez celów klas TRAIN.')
        result[role] = cfg
        count = p.planned_requests(cfg)
        p._integer(minimum.get(role, count), 'Minimalna zaakceptowana populacja ' + role.upper(), 1, count)
    result['minimum_accepted'] = {role: minimum.get(role, p.planned_requests(result[role])) for role in ('val', 'test')}
    return result


def evaluation_signature(allocation):
    return p.fingerprint([job for job in allocation['jobs'] if job['role'] != 'train'])


def make_allocation(plan, previous=None, *, train_histogram=None):
    """Reserve VAL/TEST first, then select TRAIN from the remaining space."""
    from ..synthetic_plates.grammar import plan_numbers, ALPHABET
    experiment_id = plan['binding']['experiment_id']
    jobs = p.clone(previous['jobs']) if previous else []
    if previous:
        validate_allocation(previous)
        if previous['experiment_id'] != experiment_id:
            raise ValueError('Niezgodna rezerwacja eksperymentu.')
    reserved = {number['text'] for job in jobs for number in job['numbers']}
    roles = ('train',) if previous else ('val', 'test', 'train')
    for role in roles:
        config = p.clone(plan['procedural']['config'] if role == 'train' else plan['evaluation'][role])
        if role == 'train' and plan['goals']:
            config.update(mode='targeted', targets=plan['goals'])
        seed = int(p.fingerprint(dict(experiment_id=experiment_id, role=role, config=config,
                                     revision=len(jobs) if role == 'train' else 0))[:15], 16)
        used_histogram=train_histogram if role=='train' and train_histogram is not None else {c:0 for c in ALPHABET}
        numbers, number_plan = plan_numbers({}, seed, entries=config['entries'], mode=config['mode'],
            targets=config['targets'], train_histogram=used_histogram,
            reserved_texts=reserved, unique_text=True)
        job = dict(role=role, config=config, seed=seed, numbers=[asdict(n) for n in numbers], number_plan=number_plan,
                   train_histogram=used_histogram if role=='train' else None)
        job['job_id'] = p.fingerprint(job)
        jobs.append(job)
        reserved.update(n.text for n in numbers)
    allocation = sealed(dict(schema=ALLOCATION_SCHEMA, protocol=SYNTHETIC, experiment_id=experiment_id,
        number_key='uppercase_ascii_plate_text; unique across all geometries, categories and revisions of this experiment',
        identity_scope='experiment_id + normalized plate text; independent of renderer/effects', jobs=jobs))
    validate_allocation(allocation)
    return allocation


def validate_allocation(allocation):
    from ..synthetic_plates.grammar import validate
    require_seal(allocation, ALLOCATION_SCHEMA)
    if allocation.get('protocol') != SYNTHETIC or not allocation.get('experiment_id'):
        raise ValueError('Brak tożsamości eksperymentu syntetycznego.')
    seen = set(); jobs = set(); roles = []
    for job_index,job in enumerate(allocation.get('jobs', [])):
        if job.get('job_id') != p.fingerprint({k: v for k, v in job.items() if k != 'job_id'}) or job['job_id'] in jobs:
            raise ValueError('Niezgodny podpis zadania populacji.')
        jobs.add(job['job_id']); roles.append(job['role'])
        if job['role'] not in ROLES or not job['numbers']:
            raise ValueError('Nieprawidłowa lub pusta populacja proceduralna.')
        if job['config']['context'].get('project'):
            raise ValueError('Ocena syntetyczna nie należy do protokołu kampanii.')
        if p.normalize_config(job['config'],synthetic_binding(job['config']['context'],allocation['experiment_id']))!=job['config']:
            raise ValueError('Nieprawidłowa receptura populacji.')
        if job['role']!='train' and (job['config']['mode']!='random' or job['config']['targets']):
            raise ValueError('Dobór oceny nie może zależeć od celów TRAIN.')
        seed=int(p.fingerprint(dict(experiment_id=allocation['experiment_id'],role=job['role'],config=job['config'],
            revision=job_index if job['role']=='train' else 0))[:15],16)
        if seed!=job['seed'] or job['number_plan']['seed']!=seed:raise ValueError('Seed roli nie odpowiada zamrożonemu planowi.')
        expected = Counter((r['category'], r['geometry']) for r in job['numbers'])
        if expected != Counter({(r['category'], r['geometry']): r['count'] for r in job['config']['entries']}):
            raise ValueError('Liczba zarezerwowanych baz nie odpowiada recepturze.')
        for number in job['numbers']:
            validate(number['text'], number['category'], geometry=number['geometry'])
            if number['text'] in seen:
                raise ValueError('Wspólny numer bazowy między populacjami lub rewizjami.')
            seen.add(number['text'])
    if roles[:2] != ['val', 'test'] or any(role != 'train' for role in roles[2:]) or len(roles) < 3:
        raise ValueError('Najpierw zarezerwuj niezależne VAL/TEST, następnie TRAIN.')
    return allocation


def assignment(allocation, job, number):
    return dict(experiment_id=allocation['experiment_id'], role=job['role'], job_id=job['job_id'],
        number_key=number['text'], group_id=p.fingerprint([allocation['experiment_id'], number['text']]))


def allocation_index(allocation):
    return {j['job_id']:(j,{n['text']:n for n in j['numbers']}) for j in allocation['jobs']} if allocation else {}


def require_assignment(root, split, allocation, *, index=None):
    """Caller supplies the validated allocation, never a UI permission flag."""
    if not allocation:
        raise ValueError('Brak zamrożonego przydziału populacji proceduralnych.')
    a = root['recipe'].get('population_assignment', {})
    index=allocation_index(allocation) if index is None else index
    job,numbers=index.get(a.get('job_id'),(None,{}));number=numbers.get(a.get('number_key'))
    if (not number or a != assignment(allocation, job, number) or split != a['role']
            or root['recipe']['text'] != number['text'] or root['recipe']['category'] != number['category']
            or root['recipe'].get('geometry_id', 'car_single') != number['geometry']):
        raise ValueError('Korzeń proceduralny nie odpowiada zarezerwowanej grupie i roli.')


def load_allocation(root):
    from ..synthetic_plates.batch import read
    path = Path(root) / ALLOCATION_FILE
    return validate_allocation(read(path)) if path.is_file() else None


def reserve_evaluation(allocation, workspace, *, check_only=False,evaluation_sha256=None,freeze_plan_sha256=None):
    """Sticky synthetic reservation, separate from the photograph registry."""
    from ..synthetic_plates.batch import read, atomic, json_bytes
    from alpr_worker.common import file_lock
    if workspace is None:
        from ..config import CONFIG
        workspace = CONFIG.WORKSPACE_DIR
    directory = Path(workspace) / '_registry' / 'synthetic_experiments'
    path = directory / (p.fingerprint(allocation['experiment_id']) + '.json')
    record = dict(experiment_id=allocation['experiment_id'], evaluation_sha256=evaluation_signature(allocation))
    def checked(stored):
        if any(stored.get(k)!=v for k,v in record.items()):raise ValueError('Zmieniono trwałą rezerwację syntetycznych VAL/TEST.')
        frozen=stored.get('frozen_files_sha256')
        if frozen and evaluation_sha256 and frozen!=evaluation_sha256:
            raise ValueError('Zmieniono zamrożone pliki syntetycznych VAL/TEST.')
        return stored
    if check_only:
        return checked(read(path)) if path.exists() else record
    directory.mkdir(parents=True, exist_ok=True)
    with file_lock(directory / '.reservation.lock'):
        stored=checked(read(path)) if path.exists() else record
        if freeze_plan_sha256 and not stored.get('frozen_files_sha256'):
            if not evaluation_sha256:raise ValueError('Brak podpisu plików zamrażanej oceny.')
            stored=dict(stored,frozen_files_sha256=evaluation_sha256,initial_plan_sha256=freeze_plan_sha256)
        if not path.exists() or freeze_plan_sha256:atomic(path,json_bytes(stored))
        return stored


def evaluation_files(root, items):
    from ..synthetic_plates.batch import sha
    root = Path(root).resolve()
    result = []
    for row in items:
        if row.get('reference_only') or row.get('split') not in ('val', 'test'):
            continue
        record = {key: row[key] for key in ('split', 'image_path', 'label_path', 'image_sha256', 'label_sha256')}
        for key, digest in (('image_path', 'image_sha256'), ('label_path', 'label_sha256')):
            path = (root / row[key]).resolve()
            if not path.is_relative_to(root) or sha(path) != row[digest]:
                raise ValueError('Zmieniono plik zamrożonej oceny.')
        record['group_id'] = row['procedural_root']['recipe']['population_assignment']['group_id']
        result.append(record)
    return sorted(result, key=lambda row: row['image_path'])


def read_experiment(root, *, verify_files=True):
    from ..synthetic_plates.batch import read, sha
    root = Path(root)
    record = require_seal(read(root / EXPERIMENT_FILE), EXPERIMENT_SCHEMA)
    allocation = validate_allocation(record['allocation'])
    index=allocation_index(allocation)
    from .pz1_unified_plan import validate_plan
    plan=validate_plan(record['plan'])
    if plan.get('protocol')!=SYNTHETIC or plan['binding']['experiment_id']!=allocation['experiment_id']:
        raise ValueError('Przydział grup nie odpowiada planowi eksperymentu.')
    if sha(root/ALLOCATION_FILE)!=record.get('allocation_file_sha256') or record.get('protocol') != SYNTHETIC:
        raise ValueError('Niezgodny manifest eksperymentu i przydział populacji.')
    if any(type(record['counts'].get(role)) is not int or record['counts'][role] <= 0 for role in ROLES):
        raise ValueError('Kompletny eksperyment wymaga niepustych TRAIN, VAL i TEST.')
    if record.get('state') != 'complete' or record.get('evaluation_sha256') != p.fingerprint(record['evaluation_files']):
        raise ValueError('Ocena syntetyczna nie została zamrożona.')
    reports={r['job_id']:r for r in record['jobs']}
    if len(reports)!=len(record['jobs']) or set(reports)!=set(index):raise ValueError('Niepełne rozliczenie zadań eksperymentu.')
    accounted=Counter()
    for job_id,(job,_) in index.items():
        report=reports[job_id];account=report['accounting']
        if (report['role']!=job['role'] or account['planned_requests']!=p.planned_requests(job['config'])
                or account['unprocessed_requests'] or account['accepted_outputs']+account['rejected_requests']!=account['planned_requests']):
            raise ValueError('Nieukończona lub niespójna kwalifikacja populacji.')
        accounted[job['role']]+=account['accepted_outputs']
        if verify_files:
            for name,digest in report['evidence'].items():
                path=root/'_pz1_source_reports'/job_id/name
                if Path(name).name!=name or sha(path)!=digest:raise ValueError('Zmieniono dowody kwalifikacji populacji.')
    if dict(accounted)!=record['counts']:raise ValueError('Bilans przyjętych próbek nie odpowiada populacjom.')
    for role in ('val','test'):
        p._integer(record['minimum_accepted'][role],'Zamrożone minimum '+role.upper(),1,record['counts'][role])
    if any(record['counts'][role]<record['minimum_accepted'][role] for role in ('val','test')):
        raise ValueError('Nie osiągnięto zatwierdzonego minimum oceny.')
    if verify_files:
        import yaml
        from ..synthetic_plates.grammar import ALPHABET
        config=yaml.safe_load((root/'data.yaml').read_text('utf-8-sig'))
        if (config.get('names')!=list(ALPHABET) or config.get('nc')!=36 or config.get('path')
                or any(config.get(role)!=f'images/{role}' for role in ROLES)):
            raise ValueError('Eksperyment C wymaga natywnej mapy klas i lokalnych ścieżek ról.')
        metadata = read(root / 'metadata_manifest.json')
        if sha(root / 'metadata_manifest.json') != record['metadata_sha256']:
            raise ValueError('Zmieniono metadane eksperymentu.')
        counts = Counter(); hashes = {}; groups = {}
        declared = set()
        from ..synthetic_plates.provenance import require_train
        for row in metadata['items']:
            require_train(row, row['split'], allocation=allocation,allocation_lookup=index)
            if not row.get('procedural_root'):
                raise ValueError('Eksperyment C zawiera materiał bez korzenia proceduralnego.')
            job=index[row['procedural_root']['recipe']['population_assignment']['job_id']][0]
            if not row.get('reference_only'):
                from ..synthetic_plates.render import qualification_policy_from_record,qualification_policy_sha256
                policy_id=qualification_policy_sha256(qualification_policy_from_record(job['config']['qualification_policy']))
                quality=row.get('synthetic_reference',{}).get('quality',{})
                if quality.get('status')!='qualified' or quality.get('qualification_policy_sha256')!=policy_id:
                    raise ValueError('Próbka nie ma kwalifikacji zgodnej z recepturą swojej populacji.')
            for key, digest in (('image_path', 'image_sha256'), ('label_path', 'label_sha256')):
                path = (root / row[key]).resolve()
                if not path.is_relative_to(root.resolve()) or sha(path) != row[digest]:
                    raise ValueError('Niezgodny artefakt eksperymentu C.')
            role = row['split']; digest = row['image_sha256']
            if hashes.setdefault(digest, role) != role:
                raise ValueError('Identyczny raster między rolami eksperymentu.')
            group = row['procedural_root']['recipe']['population_assignment']['group_id']
            if groups.setdefault(group, role) != role:
                raise ValueError('Wspólny korzeń między rolami eksperymentu.')
            if not row.get('reference_only'):
                counts[role] += 1
                for kind, key in (('images', 'image_path'), ('labels', 'label_path')):
                    if not row[key].startswith(f'{kind}/{role}/'):
                        raise ValueError('Przydział nie odpowiada fizycznemu splitowi.')
                    declared.add(row[key])
        actual = {f.relative_to(root).as_posix() for kind in ('images', 'labels') for role in ROLES
                  for f in (root/kind/role).rglob('*') if f.is_file() and f.suffix != '.cache'}
        if actual != declared or dict(counts) != record['counts']:
            raise ValueError('Niepełny lub zmieniony zbiór plików eksperymentu.')
        if evaluation_files(root, metadata['items']) != record['evaluation_files']:
            raise ValueError('Lista lub SHA plików oceny zmieniły się po zamrożeniu.')
        aug_path=root/'augmentation_manifest.json'
        if aug_path.is_file()!=bool(record.get('augmentation_sha256')):
            raise ValueError('Zmieniono obecność manifestu pochodnych eksperymentu.')
        if aug_path.is_file():
            if sha(aug_path)!=record['augmentation_sha256']:raise ValueError('Zmieniono manifest pochodnych eksperymentu.')
            by_path={(root/r['image_path']).resolve():r for r in metadata['items']}
            derived=set()
            for entry in read(aug_path)['generated_files']:
                child=by_path.get((root/entry['image']).resolve());parent=by_path.get((root/entry['source_image']).resolve())
                if (not child or not parent or child['origin']!='AUG_SYNTH' or not parent.get('reference_only')
                        or child['procedural_root']!=parent['procedural_root'] or child['split']!=parent['split']):
                    raise ValueError('Pochodna nie ma rodzica we własnej grupie i roli.')
                if child['image_path'] in derived:raise ValueError('Powtórzony rodowód pochodnej.')
                derived.add(child['image_path'])
                for field,digest in (('source_image','source_image_sha256'),('source_label','source_label_sha256'),
                                     ('image','output_image_sha256'),('label','output_label_sha256')):
                    path=(root/entry[field]).resolve()
                    if not path.is_relative_to(root.resolve()) or sha(path)!=entry[digest]:raise ValueError('Niezgodny rodzic lub artefakt pochodnej.')
            if derived!={r['image_path'] for r in metadata['items'] if r.get('origin')=='AUG_SYNTH'}:
                raise ValueError('Niepełny rodowód proceduralnych pochodnych.')
    return record


def verify_real_evaluation(root, *, workspace=None, allow_empty_train=False):
    """Admit existing real splits without copying or reshuffling their inputs.

    A known derivative is admitted only in TRAIN and only with an exact parent
    reference. Unknown ancestry is a blocking error, regardless of filename.
    """
    from ..synthetic_plates import batch as b
    from .source_inventory import build_source_inventory
    from ..registry.source_purpose import require_inventory_allowed
    from .train_composition import split_inventory
    root=Path(root).resolve()
    if (root/EXPERIMENT_FILE).exists():raise ValueError('Ten wariant ma ocenę syntetyczną. Wybierz protokół C.')
    counts=b.verify_dataset(root)
    if any(not counts.get(role) for role in (('val','test') if allow_empty_train else ROLES)):
        raise ValueError('Wariant wymaga niepustych populacji oceny i wymaganego TRAIN.')
    rows=split_inventory(root)
    inventory=build_source_inventory(root,role='char')
    require_inventory_allowed(inventory,workspace=workspace)
    if any(len(r['splits'])>1 for r in inventory['source_scene_hashes']):raise ValueError('Ta sama fotografia występuje w różnych rolach.')
    metadata=b.read(root/'metadata_manifest.json')
    aug_path=root/'augmentation_manifest.json'
    augmentation=b.read(aug_path) if aug_path.is_file() else {}
    derived={}
    for row in augmentation.get('generated_files',[]):
        image=(root/row['image']).resolve()
        if not image.is_relative_to(root):raise ValueError('Obraz pochodny wychodzi poza dataset.')
        derived[image]=row
        for key,digest in (('image','output_image_sha256'),('label','output_label_sha256')):
            artifact=(root/str(row.get(key) or '')).resolve()
            if not artifact.is_relative_to(root) or not row.get(digest) or b.sha(artifact)!=row[digest]:
                raise ValueError('Niezgodny SHA pochodnej lub jej etykiety.')
        for key,digest in (('source_image','source_image_sha256'),('source_label','source_label_sha256')):
            parent=(root/str(row.get(key) or '')).resolve()
            if not row.get(digest) or not parent.is_file() or b.sha(parent)!=row[digest]:
                raise ValueError('Niepotwierdzony rodowód pochodnej. Wybierz zweryfikowaną bazę.')
    for row in metadata['items']:
        if row.get('reference_only'):continue
        if row.get('material_origin') in ('unknown','unresolved'):
            raise ValueError('Niepotwierdzone pochodzenie próbki; wybierz zweryfikowaną bazę.')
        image=(root/row['image_path']).resolve()
        for key,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
            if row.get(digest) and b.sha(root/row[key])!=row[digest]:raise ValueError('Zmieniono zadeklarowany SHA obrazu lub etykiety.')
        generated=(image in derived or row.get('procedural_root') or row.get('material_origin')=='synthetic'
                   or str(row.get('origin','')).upper() in ('AUG_REAL','AUG_SYNTH','SYNTH_GENERATED'))
        if generated and row['split']!='train':raise ValueError('VAL/TEST muszą być rzeczywiste i nieaugmentowane.')
        if generated and not row.get('procedural_root') and image not in derived:
            raise ValueError('Nieznany rodowód pochodnej. Wybierz zweryfikowaną bazę.')
    return dict(counts=counts,inventory=inventory,split=rows,evaluation_domain='real',evaluation_origin='original_verified')


def real_train_origins(root):
    """Classify by exact metadata/reference joins, never a filename convention."""
    from ..synthetic_plates import batch as b
    root=Path(root).resolve();metadata=b.read(root/'metadata_manifest.json')
    aug_path=root/'augmentation_manifest.json'
    aug=b.read(aug_path).get('generated_files',[]) if aug_path.is_file() else []
    derived={(root/r['image']).resolve() for r in aug}
    result={}
    for row in metadata['items']:
        if row.get('reference_only') or row.get('split')!='train':continue
        path=(root/row['image_path']).resolve()
        result[path.relative_to(root).as_posix()]=('procedural' if row.get('procedural_root') else
            'real_augmentation' if path in derived else 'original')
    return result


def prepare_real_lineage_for_split(root,manifest):
    """Resolve existing derivatives to an original item before group splitting."""
    from ..synthetic_plates import batch as b
    from .source_inventory import _source_sha
    root=Path(root).resolve();manifest=p.clone(manifest)
    items=manifest['items'];by_path={(root/r['image_path']).resolve():r for r in items}
    if len(by_path)!=len(items):raise ValueError('Powtórzone ścieżki materiału źródłowego.')
    path=root/'augmentation_manifest.json'
    records=b.read(path).get('generated_files',[]) if path.is_file() else []
    by_derived={}
    for r in records:
        image=(root/r['image']).resolve()
        if image in by_derived:raise ValueError('Powtórzony rodowód pochodnej.')
        if image not in by_path:raise ValueError('Pochodna nie występuje w manifeście źródłowym.')
        for field,digest in (('image','output_image_sha256'),('label','output_label_sha256'),
                             ('source_image','source_image_sha256'),('source_label','source_label_sha256')):
            f=(root/str(r.get(field) or '')).resolve()
            if not r.get(digest) or not f.is_file() or b.sha(f)!=r[digest]:
                raise ValueError('Niepotwierdzony rodowód pochodnej przed podziałem.')
        by_derived[image]=r
    def ancestor(path,visited=frozenset()):
        if path in visited or path not in by_path:raise ValueError('Brak zweryfikowanego oryginału pochodnej w wybranej bazie.')
        row=by_path[path]
        if row.get('procedural_root'):raise ValueError('Nowy podział realnej bazy nie obejmuje korzeni proceduralnych.')
        if path in by_derived:
            return ancestor((root/by_derived[path]['source_image']).resolve(),visited|{path})
        if row.get('material_origin')=='synthetic' or row.get('origin') in ('AUG_REAL','AUG_SYNTH','SYNTH_GENERATED'):
            raise ValueError('Nieznany rodowód pochodnej; wybierz zweryfikowaną bazę.')
        if not _source_sha(row):raise ValueError('Brak tożsamości fotografii źródłowej przed podziałem.')
        return row
    parents={}
    for path,row in by_path.items():
        original=ancestor(path)
        for key,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
            actual=b.sha(root/row[key])
            if row.get(digest) and row[digest]!=actual:raise ValueError('SHA materiału źródłowego nie odpowiada manifestowi.')
            row[digest]=actual
        row.setdefault('provenance',{})['source_image_id']='img-sha256-'+_source_sha(original)
        if path in by_derived:
            identity=_source_sha(original)
            if row.get('split') in ROLES and original.get('split') in ROLES and row['split']!=original['split']:
                raise ValueError('Pochodna ma sprzeczny zapisany przydział względem rodzica.')
            if _source_sha(row) and _source_sha(row)!=identity:raise ValueError('Pochodna i rodzic wskazują różne fotografie.')
            row['source_image_id']='img-sha256-'+identity
            row['material_origin']='synthetic';parents[row['pid']]=original['pid']
    return manifest,parents,records
