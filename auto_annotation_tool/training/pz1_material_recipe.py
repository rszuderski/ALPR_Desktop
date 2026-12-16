"""Shared GUI proportions and explicit exceptions, bound to concrete C jobs."""
from .pz1_image_count import fit_image_count
from .pz1_procedural_plan import clone, normalize_config, planned_requests

ROLES = ('train', 'val', 'test')


def recipe_for(recipe, role):
    return recipe['exceptions'].get(role, recipe['shared'])


def effect_counts(cfg):
    """Image counts for a materialized role, before quality checks."""
    if cfg.get('effect_presets'):
        return sum(sum(x['counts'].values()) for x in cfg['effect_presets']), planned_requests(cfg)
    plain = sum(round(row['count'] * cfg['clean_percent'] / 100) for row in cfg['entries'])
    total = planned_requests(cfg)
    return total - plain, total


def saved_effects(record, role='train'):
    """Extract only the relevant effects, never an old experiment identity or split."""
    from . import pz1_protocol as protocol, pz1_unified_plan as unified
    schema = record.get('schema')
    if schema == protocol.EXPERIMENT_SCHEMA:
        protocol.require_seal(record, schema)
        if record.get('state') != 'complete':
            raise ValueError('Niepełny eksperyment.')
        record = record['plan']
    elif schema not in (unified.PROTOCOL_SCHEMA, unified.SCHEMA):
        return None
    plan = unified.validate_plan(record)
    if not plan.get('procedural') or role not in ROLES:
        raise ValueError('Brak konfiguracji nowych tablic.')
    if role != 'train' and (plan.get('evaluation') or {}).get(role):
        return clone(plan['evaluation'][role]['effects'])
    return clone(plan['procedural']['config']['effects'])


def saved_presets(record, role):
    """Return all named rows of a verified input before materialization."""
    plan = record.get('plan',record)
    if 'material_recipe' in plan:
        return recipe_for(plan['material_recipe'], role).get('effect_presets',[])
    return plan['procedural']['config'].get('effect_presets',[])


def materialize(recipe, role, count):
    """Allocation still owns role seeds, reserved numbers and TRAIN goals."""
    from .pz1_effect_presets import for_role
    cfg = fit_image_count(for_role(recipe_for(recipe, role), role, count), count)
    if role != 'train':
        cfg.update(mode='random', targets={})
    return cfg


def checked_recipe(recipe, plan):
    """Retain pre-rounding weights without trusting a second execution plan."""
    roles = ('train',) if plan['evaluation'].get('reuse_from') else ROLES
    if (not isinstance(recipe, dict) or set(recipe) != {'shared','exceptions'}
            or not isinstance(recipe['exceptions'], dict)
            or not set(recipe['exceptions']).issubset(roles)):
        raise ValueError('Nieprawidłowy zakres receptury materiału.')
    bound = plan['binding']
    value = dict(shared=normalize_config(recipe['shared'], bound),
                 exceptions={r:normalize_config(cfg, bound) for r,cfg in recipe['exceptions'].items()})
    for role in roles:
        actual = plan['procedural']['config'] if role == 'train' else plan['evaluation'][role]
        if materialize(value, role, planned_requests(actual)) != actual:
            raise ValueError(f'{role.upper()} — receptura nie odpowiada ustawieniom planu.')
    return value


def from_plan(plan):
    """No mutation of existing plans. Preserve any distinct legacy settings."""
    if 'material_recipe' in plan:
        return clone(plan['material_recipe'])
    train = plan['procedural']['config']
    result = dict(shared=clone(train), exceptions={})
    if not plan['evaluation'].get('reuse_from'):
        for role in ('val', 'test'):
            cfg = plan['evaluation'][role]
            try:
                same = materialize(result, role, planned_requests(cfg)) == cfg
            except ValueError:
                same = False
            if not same:
                result['exceptions'][role] = clone(cfg)
    return result
