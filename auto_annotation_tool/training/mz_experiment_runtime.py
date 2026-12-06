"""Read-only frozen MZ preflight and requests shared by GUI and CLI."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from ..dataset_split_assignment import canonical_sha256, validate_group_assignment
from .experiment_protocol import validate_requested_protocol
from .model_provenance import build_training_dataset_snapshot, training_dataset_snapshots_match

MZ_VARIANTS = ("MZ-n", "MZ-s")
SYNTHETIC_PAIR_SCHEMA = 'alpr.experiment.mz_synthetic_pair.v1'


def protocol_variants(protocol):
    return ('A','B') if protocol.get('schema')==SYNTHETIC_PAIR_SCHEMA else MZ_VARIANTS


def selected_dataset(protocol, variant):
    return protocol['datasets'][variant] if protocol.get('schema')==SYNTHETIC_PAIR_SCHEMA else protocol['dataset']


def file_sha256(path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_mz_experiment_protocol(path) -> dict:
    protocol = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(protocol, dict):
        raise ValueError("Unsupported experiment protocol")
    return protocol


def _check_environment(protocol: dict) -> None:
    import torch
    import ultralytics
    import albumentations
    expected = protocol["environment"]
    for name, version in (("torch", torch.__version__), ("ultralytics", ultralytics.__version__),
                          ("albumentations", albumentations.__version__)):
        if str(version) != expected[name]:
            raise ValueError("Training library version differs from the common protocol: " + name)
    if "python" in expected:
        import platform
        if platform.python_version() != expected["python"]:
            raise ValueError("Python version differs from the common protocol")
    device = protocol["training"]["device"]
    if device == "cpu":
        return
    if not torch.cuda.is_available():
        raise ValueError("The declared CUDA device is unavailable")
    index = int(str(device).removeprefix("cuda:"))
    if torch.cuda.get_device_name(index) != expected["gpu"]:
        raise ValueError("The declared GPU differs from the common protocol")
    if "cuda_runtime" in expected and torch.version.cuda != expected["cuda_runtime"]:
        raise ValueError("CUDA runtime differs from the common protocol")


def check_mz_experiment_protocol(protocol: dict, *, repo_root=None) -> dict:
    """Validate existing files only; never repair YAML, create runs or load YOLO."""
    repo = Path(repo_root or Path(__file__).absolute().parents[2])
    if protocol.get('schema')==SYNTHETIC_PAIR_SCHEMA:return _check_synthetic_pair(protocol)
    if not isinstance(protocol, dict) or protocol.get("schema") != "alpr.experiment.mz_ns.v1" or protocol.get("experiment_id") != "E-MZ-NS-01":
        raise ValueError("Unsupported experiment protocol")
    if protocol.get("protocol_sha256") != canonical_sha256({k:v for k,v in protocol.items() if k != "protocol_sha256"}):
        raise ValueError("Experiment protocol fingerprint mismatch")
    validate_requested_protocol(protocol["training"])
    dataset = protocol["dataset"]
    root = Path(dataset["path"])
    snapshot = build_training_dataset_snapshot(root, target="char")
    ok, message = training_dataset_snapshots_match(dataset["training_dataset_snapshot"], snapshot)
    if not ok or snapshot["dataset_id"] != dataset["dataset_id"]:
        raise ValueError("Experiment input changed: " + message)
    for name in ("split_sha256", "data_yaml_sha256"):
        if snapshot[name] != dataset[name]:
            raise ValueError("Experiment input fingerprint changed: " + name)
    assignment = read_mz_experiment_protocol(root / "split_assignment_manifest.json")
    manifest = read_mz_experiment_protocol(root / "metadata_manifest.json")
    validated = validate_group_assignment(assignment, source_manifest=manifest)
    if not validated["ok"] or assignment["assignment_sha256"] != dataset["assignment_sha256"]:
        raise ValueError("Assignment changed or source group leakage was found")
    for name in ("train", "val", "test"):
        if dataset[name + "_count"] != validated["counts"][name + "_images"]:
            raise ValueError("Experiment image counts changed: " + name)
    source = Path(dataset.get("source_path") or root.parent / dataset["source_dataset_id"])
    if file_sha256(source / "metadata_manifest.json") != dataset["source_manifest_sha256"]:
        raise ValueError("Source manifest changed after protocol preparation")
    source_manifest = read_mz_experiment_protocol(source / "metadata_manifest.json")
    if str(source_manifest.get("gold_source_contract_sha256") or "") != dataset["source_contract_sha256"]:
        raise ValueError("Source contract changed after protocol preparation")
    if assignment["source_manifest_sha256"] != dataset["source_manifest_sha256"]:
        raise ValueError("Assignment source manifest differs from the protocol")
    code_hashes = protocol["code"]["file_sha256"]
    if not code_hashes or canonical_sha256(code_hashes) != protocol["code"]["working_code_sha256"]:
        raise ValueError("Frozen code fingerprint mismatch")
    for name, expected in code_hashes.items():
        path = repo / name
        if not path.resolve().is_relative_to(repo.resolve()) or file_sha256(path) != expected:
            raise ValueError("Code changed after protocol preparation: " + name)
    for variant in MZ_VARIANTS:
        model = protocol["models"][variant]
        if model["architecture"] != ("yolo26n" if variant == "MZ-n" else "yolo26s"):
            raise ValueError("Unsupported model architecture: " + variant)
        if file_sha256(model["checkpoint"]) != model["checkpoint_sha256"]:
            raise ValueError("Base checkpoint changed: " + variant)
    _check_environment(protocol)
    return {"ok":True, "dataset_id":snapshot["dataset_id"],
        "assignment_sha256":assignment["assignment_sha256"], "split_sha256":snapshot["split_sha256"],
        "counts":validated["counts"], "protocol_sha256":protocol["protocol_sha256"]}


def build_mz_training_request(protocol: dict, variant: str) -> dict:
    """Build only from a verified JSON object, independent of editable GUI fields."""
    if variant not in protocol_variants(protocol):
        raise ValueError("Unknown experiment variant: " + str(variant))
    training = protocol["training"]
    return {"name":protocol["experiment_id"] + "_" + variant,
        "dataset_path":selected_dataset(protocol,variant)["path"],
        "base_model":protocol["models"][variant]["checkpoint"],
        "epochs":training["epochs"], "batch_size":training["batch"], "img_size":training["imgsz"],
        "device":training["device"], "lr0":training["lr0"], "training_target":protocol.get('task_target', 'char'),
        "strict_experiment":True, "experiment_id":protocol["experiment_id"],
        "training_protocol":deepcopy(training),
        **({'lineage_mode':'fine_tune','parent_model_path':protocol['models'][variant]['checkpoint'],
            'training_budget':deepcopy(protocol['budget']),'validate_custom_model':True} if protocol.get('schema')==SYNTHETIC_PAIR_SCHEMA else {})}


@dataclass(frozen=True)
class MZExperimentSelection:
    protocol: dict
    variant: str
    preflight: dict

    @property
    def request(self) -> dict:
        return build_mz_training_request(self.protocol, self.variant)


def prepare_mz_experiment(protocol: dict, variant: str, *, repo_root=None) -> MZExperimentSelection:
    if variant not in protocol_variants(protocol):
        raise ValueError("Unknown experiment variant: " + str(variant))
    frozen = deepcopy(protocol)
    checked = check_mz_experiment_protocol(frozen, repo_root=repo_root)
    return MZExperimentSelection(frozen, variant, checked)


def _pair_material(root):
    from collections import Counter
    from .character_class_distribution import (_sample_origins_and_photographs, _resolve_image_for_label,
        build_character_dataset_file_fingerprint, analyze_character_class_distribution)
    from .scene_split import dataset_scene_hashes, scene_groups
    root=Path(root);analyze_character_class_distribution(root)
    origins,photos=_sample_origins_and_photographs(root)
    metadata=json.loads((root/'metadata_manifest.json').read_text(encoding='utf-8-sig'))
    preparations={str(r.get('label_path','')).replace('\\','/'):(r.get('provenance') or {}).get('image_preparation') or r.get('image_preparation')
        for r in metadata.get('items',[])}
    train=[];synthetic=[];split_sources={};groups=scene_groups(root);seen_groups={}
    for split in ('train','val','test'):
        labels=sorted((root/'labels'/split).glob('*.txt'))
        images=[_resolve_image_for_label(root,p) for p in labels]
        if not labels or any(p is None for p in images):raise ValueError('Porównanie wymaga kompletnego train, val i test.')
        identities=dataset_scene_hashes(root,images,role='character')
        split_sources[split]=set()
        for label,image in zip(labels,images):
            rel=label.relative_to(root).as_posix();origin=origins.get(rel,'unknown')
            sha=identities.get(image.resolve()) or photos.get(rel)
            if not sha or origin=='unknown':raise ValueError('Ustal pochodzenie i SHA źródłowej fotografii każdej próbki przed zamrożeniem porównania.')
            split_sources[split].add(sha)
            artifact_sha=file_sha256(image)
            for key in [sha,'artifact:'+artifact_sha]+[k+':'+v for k,v in groups.get(sha,{}).items()]:
                if key in seen_groups and seen_groups[key]!=split:raise ValueError('Powiązana scena występuje w różnych splitach.')
                seen_groups[key]=split
            if split!='train' and origin!='original':raise ValueError('Syntetyki w porównaniu mogą pochodzić wyłącznie z train.')
            if split=='train':
                if origin=='original':train.append((artifact_sha,file_sha256(label),canonical_sha256(preparations.get(rel) or {})))
                else:synthetic.append(sha)
    return dict(original_train=Counter(train),synthetic_train=synthetic,source_train=split_sources['train'],
        val_test=build_character_dataset_file_fingerprint(root,splits=('val','test')))


def validate_composition_pair(mixed_dataset, synthetic_dataset):
    """Material gate of the existing A/B protocol; it never starts training."""
    from .train_composition import read_json, split_inventory
    roots=[Path(mixed_dataset),Path(synthetic_dataset)]
    configs=[read_json(root/'train_composition.json') for root in roots]
    if [m.get('policy') for m in configs]!=['mixed','synthetic_only']:
        raise ValueError('A musi być mieszany, a B zawierać tylko syntetyki train.')
    if configs[0]['source_split_sha256']!=configs[1]['source_split_sha256']:
        raise ValueError('A i B mają różną pulę lub podział źródeł.')
    if configs[0]['counts']['train']!=configs[1]['counts']['train']:
        raise ValueError('A i B muszą mieć tę samą końcową liczbę obrazów train. Liczby syntetyków ustaw ręcznie.')
    if any(not row['source_identity_known'] for row in configs[0]['source_split']):
        raise ValueError('Przed porównaniem ustal źródłową scenę każdej próbki; SHA samego wycinka nie wystarcza.')
    inventories=[split_inventory(root) for root in roots]
    frozen=[sorted((r['split'],r['image_sha256'],r['label_sha256']) for r in rows if r['split']!='train') for rows in inventories]
    if frozen[0]!=frozen[1]:raise ValueError('Walidacja i test w A i B muszą być identyczne.')
    coverage=[{r['source_identity'] for r in rows if r['split']=='train'} for rows in inventories]
    if coverage[0]!=coverage[1]:raise ValueError('A i B nie obejmują tych samych źródłowych scen train.')
    return dict(ok=True,train_images=configs[0]['counts']['train'],source_scenes=len(coverage[0]),
                source_split_sha256=configs[0]['source_split_sha256'],val_test_unchanged=True)


def _check_synthetic_pair(protocol):
    if protocol.get('protocol_sha256')!=canonical_sha256({k:v for k,v in protocol.items() if k!='protocol_sha256'}):
        raise ValueError('Zmieniono zamrożony protokół porównania.')
    validate_requested_protocol(protocol['training'])
    repo=Path(__file__).resolve().parents[2]
    for relative,expected in protocol['code_sha256'].items():
        source=repo/relative
        if not source.resolve().is_relative_to(repo) or file_sha256(source)!=expected:
            raise ValueError('Kod procedury zmienił się po zamrożeniu protokołu: '+relative)
    budget=protocol['budget']
    if budget.get('mode') not in ('epochs','optimizer_steps') or int(budget.get('limit',0))<=0:
        raise ValueError('Podaj dodatni budżet epok albo kroków optymalizatora.')
    t=protocol['training']
    if budget['mode']=='epochs' and int(t['epochs'])!=int(budget['limit']):raise ValueError('Budżet epok nie odpowiada recepturze.')
    if budget['mode']=='optimizer_steps' and (t.get('warmup_epochs')!=0 or t.get('lrf')!=1 or t.get('nbs')!=t['batch']):
        raise ValueError('Porównanie kroków wymaga stałego LR, warmup_epochs=0 i nbs=batch; harmonogram epok zmieniałby warunki.')
    parent_hashes={m['checkpoint_sha256'] for m in protocol['models'].values()}
    if len(parent_hashes)!=1:raise ValueError('Oba warianty muszą startować z tego samego checkpointu.')
    material={};snapshots={}
    for variant in ('A','B'):
        model=protocol['models'][variant]
        if file_sha256(model['checkpoint'])!=model['checkpoint_sha256']:raise ValueError('Zmieniono checkpoint rodzica.')
        dataset=protocol['datasets'][variant]
        actual=build_training_dataset_snapshot(dataset['path'],target=protocol.get('task_target','char'))
        ok,message=training_dataset_snapshots_match(dataset['training_dataset_snapshot'],actual)
        if not ok:raise ValueError(message)
        snapshots[variant]=actual
        if protocol.get('comparison_kind')!='mixed_vs_synthetic':material[variant]=_pair_material(dataset['path'])
    if protocol.get('comparison_kind')=='mixed_vs_synthetic':
        comparison=validate_composition_pair(protocol['datasets']['A']['path'],protocol['datasets']['B']['path'])
        _check_environment(protocol)
        return dict(ok=True,protocol_sha256=protocol['protocol_sha256'],budget=budget,
                    parent_checkpoint_sha256=next(iter(parent_hashes)),datasets=snapshots,material_comparison=comparison)
    a,b=material['A'],material['B']
    if a['synthetic_train'] or not b['synthetic_train']:raise ValueError('A ma zawierać tylko oryginały, B także syntetyki train.')
    if a['original_train']!=b['original_train']:raise ValueError('Różna populacja oryginalnego train lub różne anotacje.')
    if a['val_test']['sha256']!=b['val_test']['sha256']:raise ValueError('Walidacja i test muszą być identyczne bajtowo w A i B.')
    if set(b['synthetic_train'])-a['source_train']:raise ValueError('Syntetyk nie ma potwierdzonego rodzica w oryginalnym train.')
    _check_environment(protocol)
    return dict(ok=True,protocol_sha256=protocol['protocol_sha256'],budget=budget,
        parent_checkpoint_sha256=next(iter(parent_hashes)),datasets=snapshots,
        original_train_samples=sum(a['original_train'].values()),synthetic_train_samples=len(b['synthetic_train']))


def build_synthetic_pair_protocol(original_dataset, augmented_dataset, parent_checkpoint, training, *, budget, experiment_id,
                                  comparison_kind='original_vs_augmented', task_target='char'):
    """Freeze an existing pair through the native snapshot and strict preflight."""
    import platform, torch, ultralytics, albumentations
    from ..validators import validate_model_file
    from .online_augmentation import validate_recipe
    training=deepcopy(training)
    validate_recipe(training,target=task_target)
    training['online_augmentation']['target']=task_target
    valid,message,model_info=validate_model_file(Path(parent_checkpoint),write_sidecar=False)
    if comparison_kind not in ('original_vs_augmented','mixed_vs_synthetic') or task_target not in ('char','plate'):
        raise ValueError('Nieznany rodzaj kontrolowanego porównania.')
    if comparison_kind=='original_vs_augmented' and task_target!='char':
        raise ValueError('Historyczny protokół oryginały/augmentacja dotyczy MZ.')
    expected_task='pose' if task_target=='plate' else 'detect'
    if not valid or str(model_info.get('task') or model_info.get('type') or '').lower()!=expected_task:
        raise ValueError('Wybierz prawidłowy wspólny checkpoint '+expected_task+': '+message)
    datasets={}
    for variant,path in [('A',original_dataset),('B',augmented_dataset)]:
        snapshot=build_training_dataset_snapshot(path,target=task_target)
        datasets[variant]=dict(path=str(Path(path).resolve()),dataset_id=snapshot['dataset_id'],
            training_dataset_snapshot=snapshot,**{s+'_count':snapshot[s+'_images'] for s in ('train','val','test')})
    parent=dict(checkpoint=str(Path(parent_checkpoint).resolve()),checkpoint_sha256=file_sha256(parent_checkpoint),architecture='Wspólny checkpoint')
    environment=dict(python=platform.python_version(),torch=torch.__version__,ultralytics=ultralytics.__version__,
        albumentations=albumentations.__version__)
    if str(training['device'])!='cpu':environment.update(gpu=torch.cuda.get_device_name(int(str(training['device']).removeprefix('cuda:'))),cuda_runtime=torch.version.cuda)
    protocol=dict(schema=SYNTHETIC_PAIR_SCHEMA,experiment_id=str(experiment_id),training=deepcopy(training),
        budget=deepcopy(budget),datasets=datasets,models={'A':deepcopy(parent),'B':deepcopy(parent)},environment=environment)
    if comparison_kind=='mixed_vs_synthetic':
        protocol.update(comparison_kind=comparison_kind,task_target=task_target)
    repo=Path(__file__).resolve().parents[2]
    protocol['code_sha256']={name:file_sha256(repo/name) for name in (
        'auto_annotation_tool/training/trainer.py','auto_annotation_tool/training/experiment_protocol.py',
        'auto_annotation_tool/training/mz_experiment_runtime.py','auto_annotation_tool/training/model_provenance.py',
        'auto_annotation_tool/training/character_class_distribution.py','auto_annotation_tool/training/scene_split.py',
        'auto_annotation_tool/training/online_augmentation.py')}
    if comparison_kind=='mixed_vs_synthetic':
        name='auto_annotation_tool/training/train_composition.py'
        protocol['code_sha256'][name]=file_sha256(repo/name)
    protocol['protocol_sha256']=canonical_sha256(protocol)
    _check_synthetic_pair(protocol)
    return protocol
