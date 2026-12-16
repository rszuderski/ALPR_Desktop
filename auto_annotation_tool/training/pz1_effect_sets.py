"""Frozen PZ1 profiles and a durable per-image weighted schedule.

No renderer, class signal or number generator lives here. The native PZ1
batch owns rendering and qualification; this module owns only its choices.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, fields
from decimal import Decimal, InvalidOperation
from pathlib import Path
import json
import random
import heapq

from ..synthetic_plates import batch as native
from ..synthetic_plates.grammar import canonical_hash
from alpr_worker.common import atomic_json

SCHEMA='alpr.pz1_effect_set.v1'
PROFILE_SCHEMA='alpr.pz1_effect_snapshot.v1'
SCHEDULE_SCHEMA='alpr.pz1_effect_schedule.v1'
RULE='weighted_balance_per_requested_image_v1'
TOTAL=10000
# Job scope is deliberately not imported from a saved effects file.
JOB_FIELDS={'enabled','extra_count','sample_size','train_composition','mz_presets','mt_presets'}


def seal(value):
    value=json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False));value.pop('sha256',None)
    return dict(value,sha256=canonical_hash(value))


def check(value,schema):
    if not isinstance(value,dict) or value.get('schema')!=schema or seal(value)!=value:
        raise ValueError('Niezgodna wersja lub podpis zestawu efektów.')
    return value


def units(value):
    try:
        number=Decimal(str(value).strip().replace(',','.'))
        if not number.is_finite() or number<=0 or number>100 or number*100!=(number*100).to_integral_value():raise ValueError
    except (InvalidOperation,ValueError):
        raise ValueError('Udział: wpisz liczbę większą od 0 do 100, z najwyżej dwoma miejscami po przecinku.') from None
    return int(number*100)


def equal_weights(count):
    if type(count) is not int or count<1 or count>TOTAL:raise ValueError('Wybierz przynajmniej jeden profil.')
    whole,extra=divmod(TOTAL,count)
    return [whole+int(i<extra) for i in range(count)]


def snapshot(payload,*,name='',origin='',no_effects=False):
    """Use the real PZ1 loader; preserve its original payload and effective settings."""
    from .dataset_augmentation import augmentation_profile_from_mapping,AugmentationProfile
    from .plate_scene_profile import PlateSceneProfile,scene_record
    if not isinstance(payload,dict):raise ValueError('Nieprawidłowy plik profilu PZ1.')
    if 'schema' in payload and payload['schema']!='augmentation_preset_v1':
        raise ValueError('Nieobsługiwana wersja profilu PZ1: '+str(payload['schema']))
    raw=payload.get('profile',payload)
    if not isinstance(raw,dict) or raw.get('task_target')!='char' or 'frame_version' in raw:
        raise ValueError('Wybierz profil efektów MZ.')
    known={f.name for f in fields(PlateSceneProfile if 'scene_version' in raw else AugmentationProfile)}
    unknown=set(raw)-known
    if unknown:raise ValueError('Nieobsługiwane pola profilu: '+', '.join(sorted(unknown)))
    profile=augmentation_profile_from_mapping(payload,target='char')
    effective=scene_record(profile)
    defaults=asdict(type(profile)())
    for key in JOB_FIELDS:
        if key in effective:effective[key]=defaults[key]
    # enabled is the job switch, not a way to silently discard a selected profile.
    effective['enabled']=True
    title=str(name or payload.get('name') or 'Profil MZ').strip()
    if not title or not title.isprintable():raise ValueError('Wpisz nazwę profilu.')
    version=canonical_hash(effective)
    identity=canonical_hash(dict(origin=str(origin),name=title))[:24]
    from alpr_worker.dynamic_mz import asset_files
    resources={p.relative_to(native.ASSETS).as_posix():native.sha(p) for p in asset_files()}
    return seal(dict(schema=PROFILE_SCHEMA,id='FX-'+identity,version=version,name=title,origin=str(origin),
                     payload=deepcopy(payload),effects=effective,no_effects=bool(no_effects),resources=resources))


def load_profile(path):
    from .dataset_augmentation import read_augmentation_preset
    path=Path(path).resolve()
    payload=read_augmentation_preset(path)
    return snapshot(payload,name=payload.get('name') or path.stem,origin=str(path))


def clean_profile():
    from .plate_scene_profile import current_scene,scene_record
    return snapshot(scene_record(current_scene(plate_seal=False)),name='Bez efektów',origin='builtin:clean',no_effects=True)


def make(items,*,name='',seed=42,attempt_limit=4):
    if not isinstance(items,list) or not items:raise ValueError('Wybierz profil lub użyj „Utwórz profil…”.')
    if type(seed) is not int or not 0<=seed<2**63:raise ValueError('Nieprawidłowe ziarno zestawu.')
    if type(attempt_limit) is not int or not 1<=attempt_limit<=64:raise ValueError('Nieprawidłowa liczba prób obrazu.')
    seen=set();rows=[]
    for item in items:
        profile=check(deepcopy(item['profile']),PROFILE_SCHEMA)
        key=(profile['id'],profile['version'])
        if key in seen:raise ValueError('Ten sam profil występuje w zestawie więcej niż raz.')
        seen.add(key)
        weight=item['weight']
        if type(weight) is not int or weight<=0 or weight>TOTAL:raise ValueError('Każdy aktywny profil wymaga dodatniego udziału.')
        rows.append(dict(profile=profile,weight=weight))
    if sum(r['weight'] for r in rows)!=TOTAL:raise ValueError('Udziały profili muszą sumować się do 100%.')
    order=list(range(len(rows)));random.Random(seed).shuffle(order)
    return seal(dict(schema=SCHEMA,name=str(name).strip(),items=rows,seed=seed,rule=RULE,
                     tie_order=order,attempt_limit=attempt_limit))


def validate(value,*,resources=False):
    check(value,SCHEMA)
    rebuilt=make(value['items'],name=value['name'],seed=value['seed'],attempt_limit=value['attempt_limit'])
    if rebuilt!=value:raise ValueError('Niespójna kolejność lub ustawienia zestawu efektów.')
    for item in value['items']:
        p=item['profile']
        restored=snapshot(p['payload'],name=p['name'],origin=p['origin'],no_effects=p['no_effects'])
        # Resource compatibility is a separate explicit preflight, not a
        # reason to replace a frozen profile with today's library file.
        restored['resources']=p['resources'];restored=seal(restored)
        if restored!=p:raise ValueError('Treść profilu nie odpowiada jego zapisanej wersji: '+p['name'])
        if resources:
            from alpr_worker.dynamic_mz import asset_files
            if set(p['resources'])!={f.relative_to(native.ASSETS).as_posix() for f in asset_files()}:
                raise ValueError('Niepełny wykaz zasobów profilu: '+p['name'])
            for name,digest in p['resources'].items():
                path=native.ASSETS/name
                if not path.resolve().is_relative_to(native.ASSETS.resolve()) or not path.is_file() or native.sha(path)!=digest:
                    raise ValueError('Brak zgodnego zasobu profilu '+p['name']+': '+name)
    return deepcopy(value)


def from_recipe(recipe):
    """One-time draft initialization; never borrow the dataset's clean share."""
    if not recipe:return None
    presets=[p for p in recipe.get('effect_presets',[]) if p.get('counts',{}).get('train',0)]
    if presets:
        weights=_count_weights([p['counts']['train'] for p in presets])
        rows=[dict(profile=snapshot(p['effects'],name=p['name'],origin='pz1:TRAIN'),weight=w) for p,w in zip(presets,weights)]
    elif recipe.get('effects'):
        rows=[dict(profile=snapshot(recipe['effects'],name='Profil PZ1',origin='pz1:TRAIN'),weight=TOTAL)]
    else:return None
    return make(rows,seed=recipe.get('seed',42))


def _count_weights(counts):
    """Quantize TRAIN shares without losing rare positive profiles."""
    if not counts or len(counts)>TOTAL or any(type(c) is not int or c<=0 for c in counts):
        raise ValueError('Nieprawidłowe liczebności profili TRAIN.')
    total=sum(counts);weights=[max(1,TOTAL*c//total) for c in counts]
    remaining=TOTAL-sum(weights)
    if remaining>=0:
        order=sorted(range(len(counts)),key=lambda i:(-(TOTAL*counts[i]-weights[i]*total),i))
        for i in order[:remaining]:weights[i]+=1
    else:
        # A minimum of 0.01% for rare profiles can push the sum above 100%.
        # Remove units with the smallest additional proportional error.
        candidates=[(-(weights[i]*total-TOTAL*counts[i]),i) for i in range(len(counts)) if weights[i]>1]
        heapq.heapify(candidates)
        for _ in range(-remaining):
            _,i=heapq.heappop(candidates);weights[i]-=1
            if weights[i]>1:heapq.heappush(candidates,(-(weights[i]*total-TOTAL*counts[i]),i))
    return weights


def next_choice(weights,balances,tie_order):
    due=[b+w for b,w in zip(balances,weights,strict=True)]
    index=max(tie_order,key=due.__getitem__)
    due[index]-=TOTAL
    return index,due


class Draft:
    """Transactional selection; editing weights never changes a library file."""
    def __init__(self,configuration=None):
        cfg=validate(configuration) if configuration else None
        self.name=cfg['name'] if cfg else ''
        self.seed=cfg['seed'] if cfg else 42
        self.attempt_limit=cfg['attempt_limit'] if cfg else 4
        self.rows=[dict(profile=deepcopy(r['profile']),share=f"{r['weight']/100:.2f}") for r in cfg['items']] if cfg else []
        self.manual=bool(cfg)

    def equal(self):
        for row,weight in zip(self.rows,equal_weights(len(self.rows))):row['share']=f'{weight/100:.2f}'
        self.manual=False

    def add(self,profile):
        key=(profile['id'],profile['version'])
        for i,row in enumerate(self.rows):
            if (row['profile']['id'],row['profile']['version'])==key:return i
        try:remaining=max(0,TOTAL-sum(units(row['share']) for row in self.rows))
        except ValueError:remaining=0
        self.rows.append(dict(profile=deepcopy(profile),share=f'{remaining/100:.2f}'))
        if len(self.rows)==1:self.rows[0]['share']='100'
        elif not self.manual:self.equal()
        return len(self.rows)-1

    def remove(self,index):
        self.rows.pop(index)
        if len(self.rows)==1:self.rows[0]['share']='100'
        elif self.rows and not self.manual:self.equal()

    def edit_share(self,index,value):
        self.rows[index]['share']=str(value);self.manual=True

    def replace(self,current,updated):
        """Edit one selected revision; other versions remain separate choices."""
        key=(current['id'],current['version']);new_key=(updated['id'],updated['version'])
        index=next((i for i,r in enumerate(self.rows) if (r['profile']['id'],r['profile']['version'])==key),None)
        if index is None:return self.add(updated)
        if any(i!=index and (r['profile']['id'],r['profile']['version'])==new_key for i,r in enumerate(self.rows)):
            raise ValueError('Ten sam profil występuje w zestawie więcej niż raz.')
        self.rows[index]['profile']=deepcopy(updated)
        return index

    def collect(self):
        return make([dict(profile=r['profile'],weight=units(r['share'])) for r in self.rows],
                    name=self.name,seed=self.seed,attempt_limit=self.attempt_limit)


class Schedule:
    """One outstanding request, resumed from sealed immutable completion records."""
    def __init__(self,root,configuration):
        self.root=Path(root);self.configuration=validate(configuration,resources=True)
        self.root.mkdir(parents=True,exist_ok=True)
        self.weights=[r['weight'] for r in configuration['items']]
        self.state=dict(schema=SCHEDULE_SCHEMA,set_sha256=configuration['sha256'],cursor=0,
                        balances=[0]*len(self.weights),pending=None)
        path=self.root/'state.json'
        if path.exists():self.state=check(native.read(path),SCHEDULE_SCHEMA)
        if self.state['set_sha256']!=configuration['sha256']:raise ValueError('Zmiana efektów wymaga nowego przebiegu.')
        # A committed receipt can precede its state pointer at interruption.
        while (self.root/'completed'/f'{self.state["cursor"]:08d}.json').exists():
            receipt=check(native.read(self.root/'completed'/f'{self.state["cursor"]:08d}.json'),SCHEDULE_SCHEMA)
            if receipt['set_sha256']!=configuration['sha256']:raise ValueError('Obcy przydział efektów.')
            self.state.update(cursor=self.state['cursor']+1,balances=receipt['next_balances'],pending=None)
        self._save()

    def _save(self):
        self.state=seal(self.state);atomic_json(self.root/'state.json',self.state)

    def begin(self,key):
        pending=self.state['pending']
        if pending:
            if pending['request_key']!=key:raise ValueError('Poprzedni przydział efektów oczekuje na ukończenie.')
            return deepcopy(pending)
        index,balances=next_choice(self.weights,self.state['balances'],self.configuration['tie_order'])
        profile=self.configuration['items'][index]['profile']
        pending=dict(request_key=key,index=index,ordinal=self.state['cursor'],profile_id=profile['id'],
                     profile_version=profile['version'],name=profile['name'],next_balances=balances,trials=[])
        self.state['pending']=pending;self._save()
        return deepcopy(pending)

    def effect_seed(self,attempt):
        pending=self.state['pending']
        return int(canonical_hash(dict(seed=self.configuration['seed'],ordinal=pending['ordinal'],
            version=pending['profile_version'],attempt=attempt))[:8],16)&0x7fffffff

    def trial(self,attempt,outcome):
        pending=self.state['pending'];row=dict(attempt=attempt,seed=self.effect_seed(attempt),**deepcopy(outcome))
        previous=next((r for r in pending['trials'] if r['attempt']==attempt),None)
        if previous is not None:
            if previous!=row:raise ValueError('Ta sama próba efektu ma inny wynik.')
        else:
            if attempt!=len(pending['trials']):raise ValueError('Brak ciągłości prób efektu.')
            pending['trials'].append(row);self._save()
        return row

    def commit(self,key,status,*,image_sha256=None):
        pending=self.state['pending']
        if pending is None:
            matches=[r for r in self.records() if r['request_key']==key]
            if len(matches)==1 and matches[0]['status']==status and matches[0].get('image_sha256')==image_sha256:return matches[0]
            raise ValueError('Brak oczekującego przydziału efektów.')
        if pending['request_key']!=key or status not in ('accepted','exhausted'):raise ValueError('Nieprawidłowe zakończenie przydziału.')
        receipt=seal(dict(schema=SCHEDULE_SCHEMA,set_sha256=self.configuration['sha256'],**pending,
                          status=status,image_sha256=image_sha256))
        atomic_json(self.root/'completed'/f'{pending["ordinal"]:08d}.json',receipt)
        self.state.update(cursor=self.state['cursor']+1,balances=pending['next_balances'],pending=None);self._save()
        return receipt

    def records(self):
        return [check(native.read(p),SCHEDULE_SCHEMA) for p in sorted((self.root/'completed').glob('*.json'))]

    def acknowledge(self,entry):
        assignment=entry.get('effect_assignment')
        if not assignment:return
        status='accepted' if entry['status']=='accepted' else 'exhausted'
        image=(entry.get('item') or {}).get('image_sha256')
        if assignment['ordinal']<self.state['cursor']:
            receipt=check(native.read(self.root/'completed'/f'{assignment["ordinal"]:08d}.json'),SCHEDULE_SCHEMA)
            if receipt['request_key']!=assignment['request_key'] or receipt['status']!=status or receipt.get('image_sha256')!=image:
                raise ValueError('Dziennik PZ1 nie odpowiada przydziałowi efektów.')
            return receipt
        return self.commit(assignment['request_key'],status,image_sha256=image)

    def summary(self,used_ids=()):
        return profile_summary(self.configuration,self.records(),used_ids)


def profile_summary(configuration,records,used_ids=()):
    used=set(used_ids);total=sum(r['status']=='accepted' for r in records);rows=[]
    for i,item in enumerate(configuration['items']):
        own=[r for r in records if r['index']==i];accepted=[r for r in own if r['status']=='accepted']
        rows.append(dict(id=item['profile']['id'],version=item['profile']['version'],name=item['profile']['name'],
            planned_units=item['weight'],assignments=len(own),render_attempts=sum(len(r['trials']) for r in own),
            rejected_attempts=sum(t['status']=='rejected' for r in own for t in r['trials']),
            exhausted=sum(r['status']=='exhausted' for r in own),accepted=len(accepted),
            accepted_share=len(accepted)/total if total else None,used_unique_images=len({r['image_sha256'] for r in accepted}&used)))
    return rows
