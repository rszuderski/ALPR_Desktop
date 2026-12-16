"""Named procedural presets. A count is one independent image request."""
import random

ROLES = ("train", "val", "test")


def allocate_free(capacity, manual, count):
    """Divide remaining places across unedited rows. Rotate remainders between splits."""
    if not count:
        return []
    if len(manual)+count>sum(capacity.values()):
        raise ValueError("Każdy preset wymaga co najmniej jednego obrazu.")
    available = {role:max(0,n-sum(row[role] for row in manual)) for role,n in capacity.items()}
    if count > sum(available.values()):
        raise ValueError("Każdy preset wymaga co najmniej jednego obrazu.")
    rows = [{} for _ in range(count)]
    start = 0
    for role,remaining in available.items():
        each,extra = divmod(remaining,count)
        for i,row in enumerate(rows):
            row[role] = each + int((i-start)%count<extra)
        start = (start+extra)%count
    return rows


def normalize(items, *, crops=False, frames=False):
    from .dataset_augmentation import augmentation_profile_from_mapping
    from .plate_scene_profile import scene_record, has_v8_effects

    if not isinstance(items,list) or not items:
        raise ValueError("Zaznacz przynajmniej jeden preset.")
    packed, names = [], set()
    for item in items:
        if not isinstance(item,dict) or set(item) != {"name","counts","effects"}:
            raise ValueError("Niepełne ustawienia presetu.")
        name = item["name"]
        if not isinstance(name,str) or not name.strip() or not name.isprintable():
            raise ValueError("Wpisz nazwę każdego zaznaczonego presetu.")
        name = name.strip()
        if name.casefold() in names:
            raise ValueError("Nadaj zaznaczonym presetom różne nazwy.")
        names.add(name.casefold())
        counts = item["counts"]
        if (not isinstance(counts,dict) or set(counts)-set(ROLES)
                or any(type(n) is not int or n<0 or n>100000 for n in counts.values())
                or not sum(counts.values())):
            raise ValueError(f"{name} — przypisz co najmniej jeden obraz.")
        raw = item["effects"]
        if frames:
            if (not isinstance(raw,dict) or raw.get("task_target")!="plate" or "scene_version" in raw
                    or raw.get('mt_presets') or set(counts)!={'train'}):
                raise ValueError("Wybierz efekty obrazów MT dla TRAIN.")
            profile = augmentation_profile_from_mapping(raw,target="plate")
            packed.append(dict(name=name,counts=dict(counts),effects=scene_record(profile)))
            continue
        if not isinstance(raw,dict) or raw.get("task_target")!="char":
            raise ValueError("Wybierz efekty tablic proceduralnych.")
        profile = augmentation_profile_from_mapping(raw,target="char")
        if crops:
            if set(counts)!={'train'} or hasattr(profile,'scene_version'):
                raise ValueError("Wybierz efekty wycinków TRAIN.")
        elif not has_v8_effects(profile):
            raise ValueError("Sprawdź ustawienia starszego profilu.")
        packed.append(dict(name=name, counts=dict(counts), effects=scene_record(profile)))
    return packed


def assigned(items, role):
    return sum(row["counts"].get(role,0) for row in items)


def crop_schedule(items, base, budget, *, target="char"):
    """Reuse the same quota draw, reserving empty slots for the active crop profile."""
    from .dataset_augmentation import augmentation_profile_from_mapping
    from .pz1_procedural_plan import fingerprint
    from dataclasses import replace
    slots=distribution(dict(effect_presets=items,seed=base.seed,variants=1,clean_percent=0),'train',budget)
    choices=[]
    for i,item in enumerate(items):
        source=augmentation_profile_from_mapping(item['effects'],target=target)
        profile=replace(source,enabled=True,extra_count=base.extra_count,sample_size=base.sample_size,
                        train_composition=base.train_composition).normalized()
        choices.append((profile,dict(index=i,name=item['name'],profile_sha256=fingerprint(item['effects']))))
    return [(base,None) if i is None else choices[i] for i in slots[:base.extra_count]]


def for_role(config, role, requested):
    """Project the shared allocation to one job without borrowing from frozen roles."""
    presets = config.get("effect_presets")
    if not presets:
        return config
    if assigned(presets,role)>requested:
        raise ValueError(f"{role.upper()} — presetom przypisano więcej obrazów niż zaplanowano.")
    result = dict(config)
    selected = [dict(row,counts={role:row['counts'][role]}) for row in presets if row["counts"].get(role)]
    if selected:
        result.update(effects=selected[0]["effects"],effect_presets=selected,clean_percent=0,variants=1)
    else:
        result.pop("effect_presets")
        result.update(clean_percent=100,variants=1)
    return result


def distribution(config, role, total):
    """One shuffled slot per base. A rejection consumes its slot, including on resume."""
    presets = config.get("effect_presets")
    if not presets:
        return None
    if config["variants"]!=1 or config["clean_percent"]!=0:
        raise ValueError("Każdy obraz może otrzymać jeden preset.")
    slots = []
    for index,row in enumerate(presets):
        count = row['counts'].get(role,0)
        if type(count) is not int or count < 1 or len(slots)+count > total:
            raise ValueError(f"{role.upper()} — błędna liczba obrazów dla presetu.")
        slots.extend([index]*count)
    slots.extend([None]*(total-len(slots)))
    random.Random(config['seed']).shuffle(slots)
    return slots
