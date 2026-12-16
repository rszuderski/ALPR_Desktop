"""Two independent levels of composition. The unit is 0.01 percent."""
from .pz1_image_count import SHARE_TOTAL, _allocate, share_units
from ..synthetic_plates.grammar import CATEGORIES
from ..synthetic_plates.profiles import combinations


def variant_keys(category):
    return tuple(g for g,c in combinations() if c == category)


def from_weights(weights):
    """Project old flat recipes for display only, including disabled categories."""
    grouped = {c:[weights.get((g,c),0) for g in variant_keys(c)] for c in CATEGORIES}
    top = share_units([sum(grouped[c]) for c in CATEGORIES])
    return {c:dict(share=n, variants=dict(zip(variant_keys(c),
            share_units(grouped[c]) if n else [SHARE_TOTAL]+[0]*(len(grouped[c])-1))))
            for c,n in zip(CATEGORIES,top)}


def check(plan, entries):
    def valid(values):
        return all(type(n) is int and n>=0 for n in values) and sum(values)==SHARE_TOTAL
    error = 'Udziały kategorii i wariantów muszą sumować się do 100%.'
    if not isinstance(plan,dict) or set(plan)!=set(CATEGORIES):
        raise ValueError(error)
    for c,group in plan.items():
        if not isinstance(group,dict) or set(group)!={'share','variants'}:
            raise ValueError(error)
        variants=group['variants']
        if (not isinstance(variants,dict) or set(variants)!=set(variant_keys(c))
                or not valid(variants.values())):
            raise ValueError(error)
    if not valid([group['share'] for group in plan.values()]):
        raise ValueError(error)
    expected={(g,c) for g,c in combinations() if plan[c]['share'] and plan[c]['variants'][g]}
    if expected!={(row['geometry'],row['category']) for row in entries if row['count']}:
        raise ValueError(error)


def allocate(plan, keys, total):
    """Round categories before variants. Each enabled pair needs at least one base."""
    groups=[c for c in CATEGORIES if plan[c]['share']]
    active={c:[g for g in variant_keys(c) if plan[c]['variants'][g]] for c in groups}
    shares=[plan[c]['share'] for c in groups]
    minimum=[len(active[c]) for c in groups]
    if total < sum(minimum):
        raise ValueError('Liczba obrazów jest mniejsza niż liczba włączonych wariantów tablic.')
    quotas=_allocate(total,shares,minimum)
    result={}
    for c,n in zip(groups,quotas):
        weights=[plan[c]['variants'][g] for g in active[c]]
        for g,count in zip(active[c],_allocate(n,weights)):
            result[g,c]=count
    return [result.get(key,0) for key in keys]


def weights_for(plan,keys):
    # Keep a nonzero slot even at 0.01% of a category with several variants.
    scale=10 if any(0<g['share']<sum(v>0 for v in g['variants'].values())
                    for g in plan.values()) else 1
    return allocate(plan,keys,scale*SHARE_TOTAL)
