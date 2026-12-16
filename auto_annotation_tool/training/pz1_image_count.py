"""Finite image-count adapter; existing recipe schemas and renderers stay intact.

Positive category counts are proportional weights. Every selected category keeps
at least one base. The accepted-image ceiling equals the existing attempt budget;
there is no retry multiplier and no change to qualification.
"""
from fractions import Fraction
from copy import deepcopy as clone
from .pz1_procedural_plan import planned_requests

MAX_BASES = 100000
MAX_IMAGES = MAX_BASES * 20
SHARE_TOTAL = 10000  # hundredths of one percent


def image_count(value, *, allow_zero=True):
    raw=str(value).strip()
    if not raw.isascii() or not raw.isdecimal():
        raise ValueError('Liczba obrazów musi być nieujemną liczbą całkowitą.')
    number=int(raw)
    if not (0 if allow_zero else 1)<=number<=MAX_IMAGES:
        raise ValueError(f'Liczba obrazów musi mieścić się w zakresie {0 if allow_zero else 1}–{MAX_IMAGES}.')
    return number


def _allocate(total, weights, minimum=None):
    """Hamilton allocation with a one-base floor; stable category-order ties."""
    scale=sum(weights)
    floor=minimum or [1]*len(weights)
    counts=[max(limit,total*w//scale) for w,limit in zip(weights,floor)]
    while sum(counts)<total:
        index=max(range(len(weights)),key=lambda i:(total*weights[i]-counts[i]*scale,-i))
        counts[index]+=1
    while sum(counts)>total:
        index=max((i for i,n in enumerate(counts) if n>floor[i]),key=lambda i:(counts[i]*scale-total*weights[i],-i))
        counts[index]-=1
    return counts


def share_units(weights):
    """Display historical proportions without rewriting their exact integer weights."""
    nonzero=[w for w in weights if w]
    if not nonzero:
        raise ValueError('Włącz przynajmniej jeden rodzaj tablic w konfiguratorze.')
    split=iter(_allocate(SHARE_TOTAL,nonzero))
    return [next(split) if w else 0 for w in weights]


def redistribute(weights,index,value):
    """Keep the edited share exact and the other active groups proportional."""
    if not 0<=value<=SHARE_TOTAL:
        raise ValueError('0–100%')
    others=[w for i,w in enumerate(weights) if i!=index and w]
    remaining=SHARE_TOTAL-value
    if not remaining:
        return [value if i==index else 0 for i in range(len(weights))]
    if len(others)>remaining or not others:
        raise ValueError('0–100%')
    split=iter(_allocate(remaining,others))
    return [value if i==index else next(split) if w else 0 for i,w in enumerate(weights)]


def group_forecast(weights, requested, clean_percent, variants, *, shares=None):
    """Project the same attempt counts as production, including legacy multi-variant recipes."""
    if not image_count(requested):
        return [0]*len(weights)
    model=dict(entries=[dict(count=w) for w in weights],clean_percent=clean_percent,variants=variants)
    if shares:
        from ..synthetic_plates.profiles import combinations
        model['plate_shares']=shares
        for row,(g,c) in zip(model['entries'],combinations()):
            row.update(geometry=g,category=c)
    cfg=fit_image_count(model,requested)
    return [planned_requests(dict(cfg,entries=[row])) for row in cfg['entries']]


def fit_image_count(config, requested):
    """Resolve N exactly under the selected proportional category allocation.

    Only base counts change. The rounding error of each clean share is at most
    1/2; this gives a finite, small interval of possible total base counts. If
    none produces N, reject instead of dropping a category or rounding N.
    """
    requested=image_count(requested,allow_zero=False)
    cfg=clone(config)
    if any(not isinstance(row['count'],int) or isinstance(row['count'],bool) or row['count']<0 for row in cfg['entries']):
        raise ValueError('Udziały rodzajów muszą być nieujemnymi liczbami całkowitymi.')
    active=[i for i,row in enumerate(cfg['entries']) if int(row['count'])>0]
    if not active:raise ValueError('Włącz przynajmniej jeden rodzaj tablic w konfiguratorze.')
    if sum(int(row['count']) for row in cfg['entries'])>MAX_BASES:
        raise ValueError('Ustawienia przekraczają limit 100000 tablic bazowych.')
    variants=int(cfg['variants']);clean=int(cfg['clean_percent'])
    if not 1<=variants<=20 or not 0<=clean<=100:raise ValueError('Nieprawidłowy udział czystych tablic lub liczba wariantów.')
    shares=cfg.get('plate_shares')
    if shares:
        from .pz1_plate_shares import allocate, check
        check(shares,cfg['entries'])
        keys=[(cfg['entries'][i]['geometry'],cfg['entries'][i]['category']) for i in active]
    elif planned_requests(cfg)==requested:return cfg  # Exact legacy round trip.
    k=len(active);weights=[int(cfg['entries'][i]['count']) for i in active]
    rate=Fraction(100*variants-clean*(variants-1),100)
    error=Fraction(k*(variants-1),2)
    # Use exact rational ceil/floor, independent of floating-point boundaries.
    lower=(Fraction(requested)-error)/rate;upper=(Fraction(requested)+error)/rate
    low=max(k,-(-lower.numerator//lower.denominator));high=min(MAX_BASES,upper.numerator//upper.denominator)
    candidates=range(low,high+1)
    seen=[]
    for total in sorted(candidates,key=lambda n:(abs(rate*n-requested),n)):
        allocation=allocate(shares,keys,total) if shares else _allocate(total,weights)
        candidate=clone(cfg)
        for i,n in zip(active,allocation):candidate['entries'][i]['count']=n
        attempts=planned_requests(candidate);seen.append(attempts)
        if attempts==requested:return candidate
    # A few neighbouring, real allocations make the rejection actionable.
    ideal=max(k,min(MAX_BASES,int(Fraction(requested)/rate)))
    for total in range(max(k,ideal-2),min(MAX_BASES,ideal+2)+1):
        candidate=clone(cfg)
        allocation=allocate(shares,keys,total) if shares else _allocate(total,weights)
        for i,n in zip(active,allocation):candidate['entries'][i]['count']=n
        seen.append(planned_requests(candidate))
    nearby=sorted(set(seen),key=lambda n:(abs(n-requested),n))[:2]
    hint=' Dostępne przykłady: '+', '.join(map(str,sorted(nearby)))+'.' if nearby else ''
    raise ValueError(f'Nie można uzgodnić {requested} obrazów przy proporcjonalnym rozdziale {k} rodzajów i tych wariantach.'
                     +hint+' Zmień liczbę obrazów lub proporcje/efekty w „Konfiguruj”.')
