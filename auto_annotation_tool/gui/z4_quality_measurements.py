"""Production measurements, read-only views and an explicitly requested paired trial."""
from collections import Counter
import hashlib
from ..synthetic_plates.render import evaluate_quality
from .z4_pz1_copy import QUALITY_FIELDS, SHARE_ROUNDING

CODES=('BBOX_WIDTH','BBOX_HEIGHT','CORE_PIXELS','RING_PIXELS','MEDIAN_CONTRAST',None,'CONTRAST_FRACTION')
NAMES=('szerokość','wysokość','piksele wnętrza','piksele tła','typowy kontrast','kontrast piksela','udział wyraźnych pikseli')
VALUES=('width','height','ink_pixels','ring_pixels','contrast_median',None,'contrasting_fraction')


def display(v,key):
    if v is None:return '—'
    if key=='min_contrasting_fraction':return f'{100*v:.2f}'.rstrip('0').rstrip('.').replace('.',',')+'%'
    unit=' px' if key in QUALITY_FIELDS[:2] else ''
    return f'{v:g}'.replace('.',',')+unit


def display_pair(actual, minimum, key):
    """Keep the original verdict separate from the precision of its two operands."""
    measured, required = display(actual,key), display(minimum,key)
    if (key == 'min_contrasting_fraction' and actual is not None and minimum is not None
            and actual < minimum and measured == required):
        measured, required = (f'{100*v:.4f}%'.replace('.',',') for v in (actual,minimum))
        if measured == required:
            return measured, required, SHARE_ROUNDING
    return measured, required, ''


def measure(sample,policy):
    pixels={}
    report=evaluate_quality(sample,policy,measurement_sink=pixels.__setitem__)
    return report,pixels


def result(row,policy,data,key):
    # The per-pixel threshold only selects pixels. Both cards report the same
    # fraction criterion and its unrounded production decision.
    if key in ('pixel_contrast','min_contrasting_fraction'):
        key='min_contrasting_fraction'
        if (not data or data.get('clear') is None or not row.get('ink_pixels')
                or data['clear'].size!=row['ink_pixels'] or not row.get('ring_pixels')):
            return None,policy.min_contrasting_fraction,None
    i=QUALITY_FIELDS.index(key)
    limit=getattr(policy,key)
    value=row[VALUES[i]]
    issues=row['failures']+row.get('observations',[])
    passed=None if value is None else not any(f['code']==CODES[i] for f in issues)
    return value,limit,passed


def failure_text(f):
    code=f['code']
    if code == "OCCLUSION_UNVERIFIED":
        return f"{f['message']} Widoczne piksele znaku · {f['actual']} z {f['required']}."
    if code == "REFRACTION_UNVERIFIED":
        return f"{f['message']} Piksele objęte załamaniem · {f['actual']}."
    if code not in CODES or code is None:return f['message']
    i=CODES.index(code);key=QUALITY_FIELDS[i]
    measured, required, note=display_pair(f['actual'], f['required'], key)
    return (f"Znak {f['character']}: {NAMES[i]} {measured}, "
            f"wymagane co najmniej {required}." + (' '+note if note else ''))


def trial(config,profile,backend,saved,edited,cancel):
    """No batch, workspace, journal or production allocation. Keep one base at a time."""
    from ..synthetic_plates.batch import _request_schedule
    from ..synthetic_plates.grammar import plan_numbers
    from ..synthetic_plates.render import render_clean,with_effects
    from ..training.pz1_image_count import fit_image_count
    # Some variant/category combinations cannot produce exactly 20 outputs.
    # Choose the closest feasible smaller size and report the actual denominator.
    presets=config.get('effect_presets',[])
    preview_profiles=[]
    if presets:
        # This is an inspection sample, not the production allocation. Sample
        # across the actual selected profiles, including plans above 20 slots.
        from ..training.dataset_augmentation import augmentation_profile_from_mapping
        from bisect import bisect_right
        from itertools import accumulate
        ends=list(accumulate(sum(item['counts'].values()) for item in presets))
        preview_profiles=[augmentation_profile_from_mapping(presets[bisect_right(ends,(i+.5)*ends[-1]/20)]['effects'],
                          target='char') for i in range(20)]
        config={k:v for k,v in config.items() if k!='effect_presets'}
    for count in range(20,0,-1):
        try:cfg=fit_image_count(config,count);break
        except ValueError:continue
    else:raise ValueError('Nie można przygotować małej próby przy tym podziale wariantów.')
    seed=cfg['seed']
    numbers,plan=plan_numbers({},seed,entries=cfg['entries'],mode='random',targets={},unique_text=True)
    stats=[dict(accepted=0,rejected=0,reasons=Counter()) for _ in range(2)]
    ids=[]
    for i,number,variants in _request_schedule(numbers,plan,cfg):
        if cancel.is_set():return None
        base=render_clean(number.text,number.category,seed=seed+i,geometry=number.geometry,
                          quality=cfg['render_quality'],backend=backend)
        checks=[evaluate_quality(base,p) for p in (saved,edited)]
        for variant in variants:
            if cancel.is_set():return None
            try:
                chosen=preview_profiles[i] if preview_profiles else profile
                sample=with_effects(base,chosen,(seed+i)*21+variant,cancel=cancel,backend=backend) if variant else base
            except ValueError as exc:
                raise ValueError('Próba przerwana podczas przygotowania obrazu. '+str(exc)) from exc
            ids.append(hashlib.sha256(sample.image.tobytes()).hexdigest())
            for policy,base_check,tally in zip((saved,edited),checks,stats):
                report=evaluate_quality(sample,policy) if variant and base_check['status']=='qualified' else base_check
                if report['status']=='integrity_error':raise ValueError(report['reason'])
                if report['status']=='qualified':tally['accepted']+=1
                else:
                    tally['rejected']+=1
                    for code in {f['code'] for f in report['failures']}:
                        label = {"OCCLUSION_UNVERIFIED": "Zasłonięcie znaku",
                                 "REFRACTION_UNVERIFIED": "Załamanie światła na znaku"}.get(code, code)
                        tally['reasons'][NAMES[CODES.index(code)] if code in CODES else label]+=1
    return dict(count=len(ids),image_sha256=ids,saved=stats[0],edited=stats[1])
