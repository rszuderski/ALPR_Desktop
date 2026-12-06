"""Online augmentation fields of the existing training_protocol contract.

No alternate dataset, trainer, registry or global library patch. Library defaults
are read from the installed package without importing Torch on Tk's UI thread.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import metadata, util
from pathlib import Path
import hashlib
import json
import math
import ast

SCHEMA = 'alpr.online_augmentation.v1'
NEUTRAL = 'Neutralny ALPR'
LIBRARY = 'Domyślne Ultralytics z ochroną ALPR'
CUSTOM = 'Własny'
# Label, lower bound, upper bound, step. Fractions use the installed CFG fraction
# validator's [0,1] range; angle/gain fields have no upper limit in that validator.
FIELDS = {
    'fliplr': ('Odbicie poziome', 0., 1., .05),
    'flipud': ('Odbicie pionowe', 0., 1., .05),
    'degrees': ('Obrót ± [°]', 0., None, 1.),
    'translate': ('Przesunięcie ±', 0., 1., .05),
    'scale': ('Zmiana skali ±', 0., None, .05),
    'shear': ('Pochylenie ± [°]', 0., None, 1.),
    'perspective': ('Perspektywa', 0., None, .0001),
    'hsv_h': ('Barwa', 0., 1., .01),
    'hsv_s': ('Nasycenie', 0., 1., .05),
    'hsv_v': ('Jasność', 0., 1., .05),
    'bgr': ('Zamiana kanałów RGB/BGR', 0., 1., .05),
    'mosaic': ('Mosaic', 0., 1., .05),
    'mixup': ('MixUp', 0., 1., .05),
    'cutmix': ('CutMix', 0., 1., .05),
    'multi_scale': ('Losowy rozmiar wejścia ±', 0., 1., .05),
    'close_mosaic': ('Wyłącz Mosaic: ostatnie epoki', 0, None, 1),
}
ARG_FIELDS = (*FIELDS, 'copy_paste', 'augmentations')


@lru_cache(maxsize=1)
def library_contract():
    import yaml
    spec = util.find_spec('ultralytics')
    if spec is None or not spec.origin:
        raise ValueError('Brak biblioteki Ultralytics; nie można ustalić receptury treningu.')
    root = Path(spec.origin).parent
    defaults = yaml.safe_load((root/'cfg/default.yaml').read_text('utf-8'))
    missing = set(FIELDS)-set(defaults)
    if missing:
        raise ValueError('Ta wersja biblioteki nie udostępnia parametrów: '+', '.join(sorted(missing)))
    paths = ('data/augment.py', 'data/dataset.py', 'models/yolo/detect/train.py', 'cfg/default.yaml')
    hashes = {p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths}
    additional = None
    tree = ast.parse((root/'data/augment.py').read_text('utf-8'))
    for cls in tree.body:
        if isinstance(cls,ast.ClassDef) and cls.name=='Albumentations':
            for node in ast.walk(cls):
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='T' for t in node.targets):
                    sequence=node.value.body if isinstance(node.value,ast.IfExp) else node.value
                    if isinstance(sequence,ast.List):
                        additional=[]
                        for item in sequence.elts:
                            if isinstance(item,ast.Call) and isinstance(item.func,ast.Attribute):
                                try:p=next((ast.literal_eval(k.value) for k in item.keywords if k.arg=='p'),None)
                                except (ValueError,TypeError):p=None
                                additional.append(dict(name=item.func.attr,p=p))
                        if any(item['p'] is None for item in additional):additional=None
    try:
        albu = metadata.version('albumentations')
    except metadata.PackageNotFoundError:
        albu = None
    return dict(ultralytics=metadata.version('ultralytics'), albumentations=albu,
                source_sha256=hashes, defaults=defaults, additional_plan=additional)


def make_recipe(profile=NEUTRAL, *, target='plate', values=None):
    library = library_contract()
    params = {key:(library['defaults'][key] if profile == LIBRARY else 0.) for key in FIELDS}
    params['close_mosaic'] = int(params['close_mosaic'])
    params.update(copy_paste=0., augmentations=None if profile == LIBRARY else [])
    # One flip_idx is used for both axes by the installed Pose pipeline. No new
    # corner-index policy is introduced here. MZ glyph reflections are forbidden.
    params.update(fliplr=0., flipud=0.)
    if values is not None:
        unknown=set(values)-set(ARG_FIELDS)
        if unknown:raise ValueError('Nieobsługiwane parametry augmentacji MT/MZ: '+', '.join(sorted(unknown)))
        params.update({k:v for k,v in values.items() if k in ARG_FIELDS})
    params['online_augmentation'] = dict(schema=SCHEMA, profile=profile, target=target,
        source='installed_defaults_with_ALPR_protection' if profile == LIBRARY else 'explicit_ALPR_recipe',
        ultralytics=library['ultralytics'], albumentations=library['albumentations'],
        source_sha256=dict(library['source_sha256']),
        additional_transforms=library['additional_plan'] if params['augmentations'] is None else [])
    if params['augmentations'] is None and library['additional_plan'] is None:
        raise ValueError('Nie można odczytać dodatkowych transformacji tej biblioteki. Wybierz profil neutralny.')
    validate_recipe(params, target=target)
    return params


def validate_recipe(protocol, *, target='plate', check_version=True):
    recipe = protocol.get('online_augmentation') or {}
    if recipe.get('schema') != SCHEMA:
        raise ValueError('Protokół nie opisuje pełnej augmentacji treningowej. Odczyt zachowano; przed nowym uruchomieniem utwórz nową, jawną wersję protokołu.')
    if set(ARG_FIELDS)-set(protocol):
        raise ValueError('Receptura treningu nie zawiera wszystkich parametrów augmentacji.')
    for key, (label, low, high, _) in FIELDS.items():
        value = protocol[key]
        if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value):
            raise ValueError(f'{label} ({key}): wpisz skończoną liczbę.')
        if value < low or (high is not None and value > high):
            raise ValueError(f'{label} ({key}): dozwolony zakres {low}–{high if high is not None else "bez górnego limitu biblioteki"}.')
    if int(protocol['close_mosaic']) != protocol['close_mosaic']:
        raise ValueError('close_mosaic: liczba epok musi być całkowita.')
    if protocol['fliplr'] or protocol['flipud']:
        reason = 'Odbicia zmieniają znaki bez zmiany ich klas.' if target in ('char','character') else 'Nie zatwierdzono semantyki narożników MT po odbiciu.'
        raise ValueError(reason+' Nowy trening wymaga fliplr=0 i flipud=0.')
    if protocol['copy_paste'] != 0:
        raise ValueError('Copy-Paste wymaga masek segmentacji; MT Pose i MZ Detect ich nie używają.')
    if protocol['augmentations'] not in (None, []):
        raise ValueError('Dodatkowe transformacje: wybierz wyłączone albo domyślne biblioteki.')
    if check_version:
        library = library_contract()
        for key in ('ultralytics','albumentations','source_sha256'):
            if recipe.get(key) != library[key]:
                raise ValueError('Biblioteka augmentacji zmieniła się od zapisu receptury ('+key+'). Utwórz nową wersję protokołu.')
    if recipe.get('profile') == NEUTRAL and (any(protocol[k] != 0 for k in FIELDS) or protocol['augmentations'] != []):
        raise ValueError('Profil neutralny ma aktywne parametry. Wybierz profil własny lub przywróć neutralny.')


def resolve_new_protocol(protocol, *, target, strict=False):
    """Called at the existing start boundary; never called for historical resume."""
    result = dict(protocol or {})
    if strict or result.get('online_augmentation'):
        validate_recipe(result, target=target)
    else:
        explicit = {k:v for k,v in result.items() if k in ARG_FIELDS}
        profile = CUSTOM if any(v not in (0,0.,[],None) for v in explicit.values()) else NEUTRAL
        result.update(make_recipe(profile, target=target, values=explicit))
    return result


def pipeline_snapshot(dataset):
    """Read the constructed transform graph; do not infer execution from presence."""
    nodes = []
    seen = set()
    def visit(node, path):
        if id(node) in seen:
            return
        seen.add(id(node))
        name = type(node).__name__
        attrs = {}
        for key in ('p','degrees','translate','scale','shear','perspective','hgain','sgain','vgain','bgr','direction','flip_idx','mode'):
            v = getattr(node,key,None)
            if isinstance(v,(str,int,float,bool,list,tuple)):
                attrs[key] = v
        children = getattr(node,'transforms',None)
        if name == 'Albumentations':
            transform = getattr(node,'transform',None)
            children = getattr(transform,'transforms',[]) if transform is not None else []
            random_active = any(float(getattr(t,'p',1)) > 0 for t in children)
        elif name == 'RandomPerspective':
            random_active = any(float(attrs.get(k,0)) != 0 for k in ('degrees','translate','scale','shear','perspective'))
        elif name == 'RandomHSV':
            random_active = any(float(attrs.get(k,0)) != 0 for k in ('hgain','sgain','vgain'))
        elif name == 'Format':
            random_active = bool(attrs.get('bgr',0))
        elif name == 'CopyPaste' and not getattr(dataset,'use_segments',False):
            random_active = False
        elif name in ('Compose','LetterBox'):
            random_active = False
        elif 'p' in attrs:
            random_active = float(attrs['p']) > 0
        else:
            random_active = None
        nodes.append(dict(path=path, name=name, parameters=attrs, random_active=random_active))
        if isinstance(children,(list,tuple)):
            for i, child in enumerate(children):visit(child, path+'/'+str(i))
        child = getattr(node,'pre_transform',None)
        if child is not None:visit(child,path+'/pre_transform')
    visit(dataset.transforms,'transforms')
    return dict(augment=bool(dataset.augment), rect=bool(dataset.rect), transforms=nodes)


def capture_runtime(run, runtime, *, stage):
    requested = run.training_protocol_requested or {}
    args = vars(runtime.args)
    scale=float(args.get('multi_scale',0))
    stride=int(getattr(runtime,'stride',32))
    if scale and int(int(args['imgsz'])*(1-scale)) < stride:
        raise ValueError('multi_scale jest zbyt duże: najmniejszy losowy obraz byłby mniejszy niż krok siatki modelu. Zmniejsz multi_scale.')
    data = dict(stage=stage, epoch=int(getattr(runtime,'epoch',-1)),
                arguments={k:args.get(k) for k in ARG_FIELDS}, pipelines={})
    for split, name in (('train','train_loader'),('val','test_loader')):
        loader = getattr(runtime,name,None)
        dataset = getattr(loader,'dataset',None)
        if dataset is not None:data['pipelines'][split] = pipeline_snapshot(dataset)
    optimizer = getattr(runtime,'optimizer',None)
    if optimizer is not None:
        data['optimizer'] = dict(type=type(optimizer).__name__,groups=[
            {k:g[k] for k in ('lr','initial_lr','momentum','betas','weight_decay') if k in g}
            for g in optimizer.param_groups])
    recipe = requested.get('online_augmentation') or {}
    if recipe.get('profile') == NEUTRAL:
        for split, pipeline in data['pipelines'].items():
            bad = [n['name'] for n in pipeline['transforms'] if n['random_active'] is not False]
            if bad or (split=='train' and float(args.get('multi_scale',0)) != 0):
                raise RuntimeError('Profil neutralny: wykryto niepotwierdzone/aktywne losowe transformacje: '+str(bad))
        if 'train' not in data['pipelines']:
            raise RuntimeError('Nie można potwierdzić receptury: brak zbudowanego zbioru train.')
    data['profile'] = recipe.get('profile','Historyczna — brak pełnego zapisu')
    data['versions'] = {k:library_contract()[k] for k in ('ultralytics','albumentations','source_sha256')}
    return data


def inspect_resume_recipe(run, checkpoint):
    """Read-only qualification: never migrate an archived recipe or its hash."""
    if Path(checkpoint).stat().st_size > 1024*1024:
        from .resource_monitor import sample_system_memory
        from .trainer import YOLOPoseTrainer
        if YOLOPoseTrainer._is_ram_pressure_high(sample_system_memory(),{}):
            raise ValueError('Za mało wolnej pamięci do bezpiecznego odczytu checkpointu. Zwolnij RAM i ponów wznowienie; historii nie zmieniono.')
    import torch
    ckpt = torch.load(str(checkpoint),map_location='cpu',weights_only=False)
    args = ckpt.get('train_args') or {}
    version = ckpt.get('version')
    requested = getattr(run,'training_protocol_requested',{}) or {}
    is_mz = str(getattr(run,'training_target','')).lower() in ('char','character')
    warning = 'Historyczny MZ używał odbić; wznowienie nie jest poprawionym treningiem.' if is_mz and (args.get('fliplr',0) or args.get('flipud',0)) else ''
    library = library_contract()
    if version != library['ultralytics'] or set(FIELDS)-set(args):
        raise ValueError(warning+' Nie można bezpiecznie wznowić: brak pełnej receptury checkpointu lub inna wersja Ultralytics. Rozpocznij jawne dotrenowanie.')
    if args.get('augmentations') not in (None,[]):
        raise ValueError('Checkpoint zawiera niemożliwe do automatycznego odtworzenia transformacje. Nie zmieniono receptury.')
    recipe = requested.get('online_augmentation') or {}
    if not recipe or any(recipe.get(k)!=library[k] for k in ('ultralytics','albumentations','source_sha256')):
        raise ValueError(warning+' Brak zgodnego zapisu wersji i transformacji historycznego treningu. Wznowienie zablokowane; można utworzyć nowe dotrenowanie.')
    return dict(source='checkpoint.train_args',version=version,arguments={k:args.get(k) for k in ARG_FIELDS},warning=warning)
