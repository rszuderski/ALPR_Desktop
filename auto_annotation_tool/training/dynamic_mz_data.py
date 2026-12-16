"""Frozen PZ1 inputs and additive, manifest-backed TRAIN revisions for PZ2."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import shutil

from ..synthetic_plates import batch as native
from ..synthetic_plates.grammar import ALPHABET, canonical_hash
from . import pz1_protocol as pz1
from .dynamic_mz_policy import ConsistencyError,normalize,validate_names

FROZEN_SCHEMA='alpr.dynamic_mz_inputs.v1'
REVISION_SCHEMA='alpr.dynamic_mz_train_revision.v1'


def runtime_fingerprint():
    import importlib.metadata
    import importlib.util
    from alpr_worker.common import runtime_signature
    here=Path(__file__).parent
    modules=('dynamic_mz.py','dynamic_mz_data.py','dynamic_mz_policy.py','dynamic_mz_state.py','dynamic_mz_trainer.py','dynamic_mz_device.py',
             'pz1_effect_sets.py','dynamic_mz_readout.py','dynamic_mz_usage.py',
             'mz_staged_policy.py','mz_series_state.py','mz_series.py','mz_series_trace.py','mz_series_data.py')
    return dict(code={name:native.sha(here/name) for name in modules},
                libraries={name:importlib.metadata.version(name) for name in ('torch','ultralytics','numpy')},
                generator_environment=native.environment(),
                shared_runtime=runtime_signature(),
                installed_code={name:native.sha(importlib.util.find_spec(name).origin) for name in (
                    'ultralytics.engine.trainer','ultralytics.models.yolo.detect.val',
                    'ultralytics.utils.metrics','ultralytics.utils.nms','ultralytics.data.augment')},
                rng_policy='epoch_local_sampler_workers_albumentations; preserved_model_rng; decision_seed_v1')


def sealed(record):
    value=json.loads(json.dumps(record,ensure_ascii=False,allow_nan=False))
    value.pop('sha256',None)
    return dict(value,sha256=canonical_hash(value))


def checked(record,schema):
    if record.get('schema')!=schema or sealed(record)!=record:raise ConsistencyError('Niezgodny podpis danych dynamicznego treningu.')
    return record


def save(path,value):native.atomic(path,native.json_bytes(value))


def read_optional(path):return native.read(path) if Path(path).is_file() else {}


def inside(root,name):
    path=(Path(root)/name).resolve()
    if not path.is_relative_to(Path(root).resolve()):raise ConsistencyError('Ścieżka wychodzi poza dane przebiegu.')
    return path


def label_histogram(path):
    from .pz1_unified_plan import _label_counts
    return _label_counts(Path(path))


def recipe_from_source(source,explicit=None):
    """Use the PZ1 recipe, without a second effects editor or renderer."""
    root=Path(source)
    recipe=explicit
    if recipe is None:
        receipt=read_optional(root/'pz1_train_composition.json')
        recipe=((receipt.get('plan') or {}).get('procedural') or {}).get('config')
    if recipe is None:
        experiment=read_optional(root/pz1.EXPERIMENT_FILE)
        recipe=((experiment.get('plan') or {}).get('procedural') or {}).get('config')
    if recipe is None:
        composition=read_optional(root/'procedural_composition.json')
        recipe=(((composition.get('pz1_execution') or {}).get('plan') or {}).get('procedural') or {}).get('config')
    if not recipe:raise ValueError('Brak zapisanej receptury nowych tablic. Uzupełnij ją w istniejącym konfiguratorze PZ1.')
    from .pz1_procedural_plan import normalize_config
    recipe=normalize_config(recipe,{'context':recipe['context']})
    # Counts and goals are supplied by each decision; the original recipe is
    # retained verbatim in the frozen record for audit and future controls.
    return recipe


def val_coverage(source):
    """Read just VAL annotations for the pre-start UI. This is not qualification."""
    import yaml
    root=Path(source)
    cfg=yaml.safe_load((root/'data.yaml').read_text('utf-8-sig'))
    validate_names(cfg.get('names'))
    if cfg.get('kpt_shape'):raise ValueError('Dynamiczne uzupełnianie dotyczy MZ Detect.')
    folder=root/'labels/val'
    if not folder.is_dir():raise ValueError('Wybierz zapisany wariant PZ1 ze zbiorem VAL.')
    counts=Counter()
    for path in folder.rglob('*.txt'):counts.update(label_histogram(path))
    return {c:counts[c] for c in ALPHABET}


def inspect_source(source,*,workspace=None,recipe=None):
    root=Path(source).resolve()
    from .train_composition import split_inventory
    from ..registry.source_purpose import require_dataset_allowed
    require_dataset_allowed(root,workspace=workspace)
    recipe=recipe_from_source(root,recipe)
    receipt=read_optional(root/'pz1_train_composition.json')
    if (root/pz1.EXPERIMENT_FILE).exists():
        experiment=pz1.read_experiment(root)
        allocation=experiment['allocation']
        pz1.reserve_evaluation(allocation,workspace,check_only=True,evaluation_sha256=experiment['evaluation_sha256'])
        protocol=pz1.SYNTHETIC;domain='synthetic';rows=split_inventory(root)
        protection=dict(mechanism='PZ1 frozen synthetic experiment',evaluation_sha256=experiment['evaluation_sha256'],
                        allocation_sha256=allocation['sha256'])
        reserved={canonical_hash(n['text']) for job in allocation['jobs'] for n in job['numbers']}
    else:
        verified=pz1.verify_real_evaluation(root,workspace=workspace)
        rows=verified['split'];domain='real'
        protocol=receipt.get('protocol',pz1.REAL_MIXED)
        if protocol not in (pz1.REAL_MIXED,pz1.SYNTHETIC_TRAIN):raise ConsistencyError('Protokół PZ1 nie pasuje do rzeczywistej oceny.')
        from alpr_worker.prepare import snapshot_protection
        protection=dict(mechanism='PZ1 verified real evaluation',**snapshot_protection(workspace))
        reserved=set()
    metadata=native.read(root/'metadata_manifest.json')
    by_path={r['image_path']:r for r in metadata['items'] if not r.get('reference_only')}
    if len(by_path)!=len(rows):raise ConsistencyError('Manifest PZ1 nie obejmuje dokładnie aktywnych obrazów.')
    from .pz1_protocol import real_train_origins
    real_origins=real_train_origins(root) if domain=='real' else {}
    prepared=[];composition=Counter();hist=Counter();val=Counter()
    for row in rows:
        meta=by_path.get(row['image'])
        if meta is None:raise ConsistencyError('Brak pochodzenia obrazu '+row['image'])
        if meta.get('text') or meta.get('plate_text'):reserved.add(canonical_hash(meta.get('text') or meta['plate_text']))
        category=('procedural_effects' if str(meta.get('origin','')).upper()=='AUG_SYNTH' or meta.get('variant_index',0) else 'procedural_clean') if meta.get('procedural_root') else (
                  'real_variants' if real_origins.get(row['image'])=='real_augmentation' else 'originals')
        item=dict(split=row['split'],image_path=row['image'],label_path=row['label'],
                  image_sha256=row['image_sha256'],label_sha256=row['label_sha256'],origin=category,
                  source_identity=row.get('source_identity'),procedural_root=meta.get('procedural_root'))
        if row['split']=='train':composition[category]+=1;hist.update(label_histogram(root/row['label']))
        if row['split']=='val':val.update(label_histogram(root/row['label']))
        prepared.append(item)
    manifests={p.name:native.sha(p) for p in root.iterdir() if p.is_file() and p.suffix in ('.json','.yaml','.yml')}
    return dict(source=str(root),source_name=root.name,protocol=protocol,evaluation_domain=domain,
                names=list(ALPHABET),recipe=recipe,rows=prepared,source_manifests=manifests,protection=protection,
                reserved_number_hashes=sorted(reserved),histogram={c:hist[c] for c in ALPHABET},
                val_histogram={c:val[c] for c in ALPHABET},composition={k:composition[k] for k in
                    ('originals','real_variants','procedural_clean','procedural_effects')})


def prepare(source,directory,policy,*,recipe=None,workspace=None,run_id,checkpoint_sha256,execution_device='cpu',source_proof=None,
            effect_set=None,selection=None,readout=None,series=None):
    """Copy TRAIN0 and VAL once. TEST stays outside execution and generator inputs."""
    directory=Path(directory).resolve();policy=normalize(policy)
    existing=directory/'frozen.json'
    if existing.is_file():
        frozen=verify_frozen(directory)
        if frozen['policy']!=policy or frozen['run_id']!=run_id or frozen['initial_checkpoint_sha256']!=checkpoint_sha256:
            raise ConsistencyError('Próba zmiany zamrożonej konfiguracji przebiegu.')
        if effect_set!=frozen.get('effect_set') or selection!=frozen.get('selection'):
            raise ConsistencyError('Zmiana efektów lub harmonogramu wymaga nowego przebiegu.')
        if series!=frozen.get('series'):raise ConsistencyError('Zmieniono serię lub punkt wspólnego zapisu.')
        if readout is not None and readout!=(frozen.get('readout') or {}).get('policy'):
            raise ConsistencyError('Zmieniono politykę odczytu trwającego przebiegu.')
        return frozen
    if source_proof:
        from alpr_worker.dynamic_mz import inspect_transferred_source
        info=inspect_transferred_source(source,source_proof,recipe=recipe)
    else:info=inspect_source(source,workspace=workspace,recipe=recipe)
    if series is not None:info['series']=json.loads(json.dumps(series))
    if effect_set is not None:
        from .pz1_effect_sets import validate
        info.update(effect_set=validate(effect_set,resources=True),selection=selection or {'mode':'targeted'})
    from .dynamic_mz_device import generator_backend
    backend=generator_backend(info['recipe']['backend'],execution_device)
    try:
        info['generator_backend']=dict(backend.description)
        info['generator_backend_reason']=getattr(backend,'reason','')
    finally:backend.close()
    root=Path(info.pop('source'))
    initial=[];protected_hashes=info.pop('test_artifact_sha256',[]);test_count=info.pop('test_image_count',0)
    for item in info.pop('rows'):
        if item['split']=='test':
            test_count+=1;protected_hashes.extend((item['image_sha256'],item['label_sha256']));continue
        record=dict(item)
        for key,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
            src=inside(root,item[key]);rel='initial/'+item[key];dst=inside(directory,rel)
            if native.sha(src)!=item[digest]:raise ConsistencyError('Źródło zmieniło się podczas zamrażania.')
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():shutil.copy2(src,dst)
            if native.sha(dst)!=item[digest]:raise ConsistencyError('Nieprawidłowa kopia TRAIN0 lub VAL.')
            record[key]=rel
        initial.append(record)
    if readout is not None:
        from .dynamic_mz_readout import freeze
        provided=(source_proof or {}).get('readout_items')
        if provided is not None:
            provided=[dict(r,image_path='initial/'+r['image_path'].removeprefix('initial/')) for r in provided]
        info['readout']=freeze(directory,root,initial,readout,provided=provided)
    info.pop('readout_items',None)
    frozen=sealed(dict(schema=FROZEN_SCHEMA,run_id=run_id,policy=policy,initial_checkpoint_sha256=checkpoint_sha256,
        runtime=runtime_fingerprint(),
        source_path=str(root),initial=initial,initial_images=sum(r['split']=='train' for r in initial),
        test_image_count=test_count,test_artifact_sha256=sorted(set(protected_hashes)),**info))
    save(existing,frozen)
    publish_initial(directory,frozen)
    return frozen


def verify_frozen(directory):
    root=Path(directory);frozen=checked(native.read(root/'frozen.json'),FROZEN_SCHEMA)
    if frozen.get('runtime')!=runtime_fingerprint():raise ConsistencyError('Zmienił się kod lub wersje bibliotek dynamicznego treningu. Zachowano poprzednie dane i checkpoint.')
    validate_names(frozen['names'])
    for row in frozen['initial']:
        if row['split'] not in ('train','val'):raise ConsistencyError('TEST nie należy do danych wykonawczych.')
        for key,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
            if native.sha(inside(root,row[key]))!=row[digest]:raise ConsistencyError('Zmieniono zamrożone dane '+row['split'].upper())
    return frozen


def _write_revision(root,record):
    record=sealed(record);destination=root/'revisions'/record['revision_id']
    if destination.exists():
        if native.read(destination/'dynamic_train_manifest.json')!=record:raise ConsistencyError('Kolizja wersji TRAIN.')
        verify_revision(destination);return destination
    pending=destination.with_name('.'+destination.name+'.pending');pending.mkdir(parents=True,exist_ok=True)
    for name,payload in execution_aliases(root,record).items():native.atomic(pending/name,payload)
    save(pending/'dynamic_train_manifest.json',record)
    verify_revision(pending);pending.rename(destination)
    return destination


def execution_aliases(root,record):
    """Derived local views; never accept absolute paths from a remote machine."""
    import yaml
    root=Path(root).resolve();destination=root/'revisions'/record['revision_id']
    result={role+'.txt':('\n'.join(inside(root,r['image_path']).as_posix() for r in record[role])+'\n').encode('utf-8') for role in ('train','val')}
    cfg=dict(names=list(ALPHABET),nc=36,train=str(destination/'train.txt'),val=str(destination/'val.txt'))
    result['data.yaml']=yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False).encode()
    return result


def materialize_views(root):
    root=Path(root).resolve()
    for path in sorted((root/'revisions').glob('r*/dynamic_train_manifest.json')):
        record=checked(native.read(path),REVISION_SCHEMA)
        for name,payload in execution_aliases(root,record).items():
            target=path.parent/name
            if target.exists() and target.read_bytes()!=payload:raise ConsistencyError('Zmieniono lokalne źródło danych treningowych.')
            if not target.exists():native.atomic(target,payload)
        verify_revision(path.parent)


def publish_initial(root,frozen):
    root=Path(root)
    record=dict(schema=REVISION_SCHEMA,revision_id='r000000',revision_index=0,decision_key=None,
                frozen_sha256=frozen['sha256'],previous_sha256=None,added_images=0,
                train=[r for r in frozen['initial'] if r['split']=='train'],val=[r for r in frozen['initial'] if r['split']=='val'],
                histogram=dict(frozen['histogram']),composition=dict(frozen['composition']))
    destination=_write_revision(root,record)
    if not (root/'active.json').exists():activate(root,destination)
    return destination


def activate(root,revision):
    record=verify_revision(revision)
    save(Path(root)/'active.json',dict(revision_id=record['revision_id'],sha256=record['sha256']))


def active_revision(root):
    root=Path(root);pointer=native.read(root/'active.json');path=root/'revisions'/pointer['revision_id']
    record=verify_revision(path)
    if record['sha256']!=pointer['sha256']:raise ConsistencyError('Wskaźnik aktywnego TRAIN ma inny podpis.')
    return path,record


def verify_revision(directory):
    directory=Path(directory).resolve();root=directory.parent.parent
    record=checked(native.read(directory/'dynamic_train_manifest.json'),REVISION_SCHEMA)
    frozen=verify_frozen(root)
    if record['frozen_sha256']!=frozen['sha256']:raise ConsistencyError('Rewizja wskazuje inne dane początkowe.')
    expected_val=[r for r in frozen['initial'] if r['split']=='val']
    if record['val']!=expected_val:raise ConsistencyError('Zmieniono tożsamość stałego VAL.')
    initial={r['image_path']:r for r in frozen['initial'] if r['split']=='train'}
    actual={r['image_path']:r for r in record['train']}
    if len(actual)!=len(record['train']) or any(actual.get(k)!=v for k,v in initial.items()):
        raise ConsistencyError('Usunięto, zmieniono lub powtórzono próbkę TRAIN0.')
    if len(actual)!=frozen['initial_images']+record['added_images']:raise ConsistencyError('Niezgodny bilans rewizji TRAIN.')
    denied=set(frozen['test_artifact_sha256'])|{r['image_sha256'] for r in expected_val}
    histogram=Counter();seen=set();initial_hashes={r['image_sha256'] for r in initial.values()}
    for row in record['train']:
        if row['split']!='train' or row['image_sha256'] in denied:raise ConsistencyError('Materiał oceny znalazł się w TRAIN.')
        if row['image_path'] not in initial and row['image_sha256'] in (seen|initial_hashes):raise ConsistencyError('Powtórzony raster dodatku.')
        seen.add(row['image_sha256'])
        for key,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
            if native.sha(inside(root,row[key]))!=row[digest]:raise ConsistencyError('Zmieniono zapisany obraz lub etykietę TRAIN.')
        histogram.update(label_histogram(inside(root,row['label_path'])))
    if {c:histogram[c] for c in ALPHABET}!=record['histogram']:raise ConsistencyError('Histogram nie odpowiada faktycznym etykietom.')
    for name,payload in execution_aliases(root,record).items():
        if (directory/name).read_bytes()!=payload:raise ConsistencyError('Źródło loadera nie odpowiada zatwierdzonej rewizji TRAIN/VAL.')
    return record


def compose_reference(source,batch,destination,context):
    """Called only through the existing compose_train entrypoint."""
    previous=verify_revision(source);root=Path(source).resolve().parent.parent
    frozen=verify_frozen(root);batch=Path(batch).resolve();native.verify_dataset(batch)
    if not batch.is_relative_to(root):raise ConsistencyError('Partia nie należy do tego przebiegu.')
    addition=[];hist=Counter(previous['histogram']);composition=Counter(previous['composition'])
    for row in native.read(batch/'metadata_manifest.json')['items']:
        if row.get('reference_only'):continue
        if row['split']!='train':raise ConsistencyError('Dodatek może zawierać tylko TRAIN.')
        kind='procedural_effects' if row.get('origin')=='AUG_SYNTH' else 'procedural_clean'
        item=dict(split='train',origin=kind,procedural_root=row['procedural_root'],source_identity=row['procedural_root']['sha256'],
                  decision_key=context['decision_key'],number_sha256=canonical_hash(row['text']))
        for key in ('effect_preset','effect_execution'):
            if key in row:item[key]=row[key]
        for key,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
            item[key]=inside(batch,row[key]).relative_to(root).as_posix();item[digest]=row[digest]
        if item['number_sha256'] in set(context['reserved_before']):raise ConsistencyError('Użyto zarezerwowanego numeru.')
        addition.append(item);hist.update(label_histogram(root/item['label_path']));composition[kind]+=1
    if not addition:raise ConsistencyError('Nie publikuje się pustych rewizji TRAIN.')
    if len(addition)>context['budget_images']:raise ConsistencyError('Dodatek przekracza zamrożony limit decyzji.')
    revision_index=previous['revision_index']+1
    record=dict(schema=REVISION_SCHEMA,revision_id=f'r{revision_index:06d}',revision_index=revision_index,
                decision_key=context['decision_key'],frozen_sha256=frozen['sha256'],previous_sha256=previous['sha256'],
                added_images=previous['added_images']+len(addition),train=previous['train']+addition,val=previous['val'],
                histogram={c:hist[c] for c in ALPHABET},composition=dict(composition),
                addition_count=len(addition),batch_manifest_sha256=native.sha(batch/'procedural_manifest.json'))
    expected=root/'revisions'/record['revision_id']
    if Path(destination).resolve()!=expected:raise ConsistencyError('Nieprawidłowa lokalizacja rewizji.')
    path=_write_revision(root,record)
    return dict(path=str(path),state='complete',counts=dict(train=len(record['train']),val=len(record['val']),test=frozen['test_image_count']),
                added_images=len(addition),manifest_sha256=sealed(record)['sha256'])
