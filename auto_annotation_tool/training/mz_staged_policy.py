"""Predeclared MZ comparisons: common-state branches, never median targeting."""
from __future__ import annotations

from copy import deepcopy
import math

from .dynamic_mz_policy import ConsistencyError,normalize as continuous,METRICS,floor_percent
from ..synthetic_plates.grammar import ALPHABET,canonical_hash

SCHEMA='alpr.mz_staged_plan.v1'
DEFAULTS=dict(schema=SCHEMA,first_epoch=10,checkpoint_every=10,comparison_epochs=20,
              stage_count=2,top_classes=3,stage_images=60,metric='ap50')


def normalize(value=None):
    value=dict(value or {})
    if set(value)-set(DEFAULTS):raise ValueError('Nieznane ustawienie porównania dalszej nauki.')
    p={**DEFAULTS,**value}
    if p['schema']!=SCHEMA or p['metric'] not in METRICS:raise ValueError('Nieobsługiwany plan porównania MZ.')
    for key,lo,hi in (('first_epoch',1,100000),('checkpoint_every',1,100000),('comparison_epochs',1,100000),
                      ('stage_count',1,100),('top_classes',1,36),('stage_images',0,100000)):
        if type(p[key]) is not int or not lo<=p[key]<=hi:raise ValueError(f'{key}: wymagana liczba całkowita {lo}–{hi}.')
    if p['checkpoint_every']>p['comparison_epochs']:
        raise ValueError('Kolejny zapis musi mieścić się w długości porównania.')
    return p


def horizon(value):
    p=normalize(value)
    return p['first_epoch']+(p['stage_count']-1)*p['checkpoint_every']+p['comparison_epochs']


def points(value,stage=1):
    p=normalize(value);anchor=p['first_epoch']+(stage-1)*p['checkpoint_every']
    offsets=sorted(set(range(p['checkpoint_every'],p['comparison_epochs']+1,p['checkpoint_every']))|{p['comparison_epochs']})
    return anchor,[anchor+n for n in offsets]


def graph(value,*,replay_control=False):
    """The uninterrupted E0 owns the one common prefix and its immutable C0."""
    p=normalize(value);end=horizon(p)
    nodes=[dict(id='E0',kind='control',stage=0,parent=None,anchor=0,end_epoch=end,scope='whole_strategy')]
    if replay_control:nodes.append(dict(id='E0_replay',kind='control',stage=1,parent='E0',anchor=p['first_epoch'],end_epoch=end,scope='technical_replay'))
    for stage in range(1,p['stage_count']+1):
        anchor,measurements=points(p,stage);parent='E0' if stage==1 else f'E2_stage_{stage-1}'
        # A targeted continuation also supplies the next stage's no-new-batch control.
        target_end=min(end,measurements[-1]+(p['checkpoint_every'] if stage<p['stage_count'] else 0))
        nodes.append(dict(id=f'E2_stage_{stage}',kind='targeted',stage=stage,parent=parent,anchor=anchor,
                          end_epoch=target_end,measurements=measurements,control=parent,scope='batch_effect'))
        nodes.append(dict(id=f'E1_batch_{stage}',kind='random_control',stage=stage,parent=parent,anchor=anchor,
                          end_epoch=measurements[-1],dose_from=f'E2_stage_{stage}',measurements=measurements,control=parent,scope='batch_effect'))
        if stage>1:
            own_parent='E1_batch_1' if stage==2 else f'E1_strategy_{stage-1}'
            nodes.append(dict(id=f'E1_strategy_{stage}',kind='random_control',stage=stage,parent=own_parent,anchor=anchor,
                              end_epoch=measurements[-1],dose_from=f'E2_stage_{stage}',measurements=measurements,control='E0',scope='whole_strategy'))
    return nodes


def select(value,limits,rows,*,initial_images,current_images,added_images,reachable,epoch,total_epochs,stopping=False):
    p=normalize(value);policy=continuous(limits)
    if len(rows)!=36 or {r.get('class_id') for r in rows}!=set(range(36)):
        raise ConsistencyError('Pomiar nie obejmuje 36 klas MZ.')
    if current_images!=initial_images+added_images or min(initial_images,added_images)<0:
        raise ConsistencyError('Niespójna rewizja TRAIN.')
    caps=dict(block_percent=floor_percent(current_images,policy['block_percent']),block_images=policy['block_images'],
              stage_images=p['stage_images'],total_remaining=max(0,floor_percent(initial_images,policy['total_percent'])-added_images))
    budget=max(0,min(caps.values()))
    result=dict(schema='alpr.mz_staged_decision.v1',epoch=epoch,policy=policy,staged=p,policy_sha256=canonical_hash(p),
                initial_images=initial_images,train_before=current_images,added_before=added_images,metric=p['metric'],
                median_ap50=None,median_score=None,selection_cutoff=None,limits=caps,
                limiting_factors=[k for k,v in caps.items() if v==budget],budget_images=budget,
                goals={},primary_requests={},unreachable={},rows=deepcopy(rows),selected_classes=[],reason=None)
    candidates=[]
    for row in result['rows']:
        i=row['class_id'];n=row.get('val_instances');score=row.get(p['metric'])
        if row.get('char')!=ALPHABET[i] or type(n) is not int or n<0:raise ConsistencyError('Niezgodne ID lub liczność klasy.')
        if score is not None and (isinstance(score,bool) or not math.isfinite(score) or not 0<=score<=1):raise ConsistencyError('Nieprawidłowe AP klasy.')
        if not n:reason='no_gt'
        elif score is None:reason='missing_metric'
        elif n<policy['min_val_instances']:reason='insufficient_gt'
        elif row['char'] not in reachable:reason='unreachable'
        elif row.get('measurement') not in ('measured','zero_from_validator_stats'):reason='unreliable_metric'
        else:reason='eligible';candidates.append(row)
        row['eligibility']=reason
        if reason=='unreachable':result['unreachable'][row['char']]=reason
    if not policy['enabled']:result.update(reason='disabled',budget_images=0);return result
    if stopping or epoch>=total_epochs:
        result.update(reason='training_stopped' if stopping else 'final_epoch',budget_images=0);return result
    if not candidates:result.update(reason='no_eligible_classes',budget_images=0);return result
    # Equal measured scores contain no evidence for a weakest-class ranking.
    # Compare exact stored values; an absent metric never enters candidates.
    if len({r[p['metric']] for r in candidates})==1:
        result.update(reason='all_equal_scores',budget_images=0,ranking_tie=True,
                      ranking_tie_classes=sorted(r['class_id'] for r in candidates))
        return result
    if not budget:result['reason']='limit_reached';return result
    ordered=sorted(candidates,key=lambda r:(r[p['metric']],r['class_id']))
    selected=ordered[:p['top_classes']]
    result['selected_classes']=[r['class_id'] for r in selected]
    result['ranking_tie']=len({r[p['metric']] for r in selected})<len(selected)
    edge=selected[-1][p['metric']]
    tied=[r['class_id'] for r in ordered if r[p['metric']]==edge]
    result['selection_boundary_tie']=len(tied)>1 and bool(set(tied)-set(result['selected_classes']))
    result['ranking_tie_classes']=tied if len(tied)>1 else []
    quotient,remainder=divmod(budget,len(selected))
    for i,row in enumerate(selected):
        count=quotient+int(i<remainder);row['primary_image_requests']=count
        if count:result['primary_requests'][row['char']]=count;result['goals'][row['char']]=count
    # PZ1 fulfills occurrence goals with complete plates; one plate may meet several.
    result.update(reason='top_classes_selected',allocation_unit='primary_requested_images; PZ1 goals are minimum character occurrences')
    return result


def count_schedule(epoch,accepted_images):
    """The random generator receives only timing and accepted count."""
    if type(epoch) is not int or epoch<1 or type(accepted_images) is not int or accepted_images<0:raise ValueError('Nieprawidłowa dawka kontroli losowej.')
    return dict(schema='alpr.dynamic_mz_count_schedule.v1',events=[dict(epoch=epoch,accepted_images=accepted_images)] if accepted_images else [])


def plateau(rows,*,metric='map50_95',window=3,tolerance=None,confirmations=1):
    """Raw window differences do not imply a plateau without a frozen rule."""
    if type(window) is not int or window<1 or type(confirmations) is not int or confirmations<1:raise ValueError('Nieprawidłowe okno wypłaszczenia.')
    ordered=sorted(rows,key=lambda r:r['epoch']);pairs=[]
    for i in range(confirmations):
        stop=len(ordered)-i;sample=ordered[max(0,stop-2*window):stop]
        if len(sample)!=2*window or any(r.get(metric) is None for r in sample):continue
        if any(b['epoch']!=a['epoch']+1 for a,b in zip(sample,sample[1:])):continue
        a=sum(r[metric] for r in sample[:window])/window;b=sum(r[metric] for r in sample[window:])/window
        pairs.append(dict(first=[r['epoch'] for r in sample[:window]],second=[r['epoch'] for r in sample[window:]],before=a,after=b,change=b-a))
    return dict(metric=metric,window=window,comparisons=pairs,tolerance=tolerance,
                plateau=None if tolerance is None or len(pairs)<confirmations else all(abs(r['change'])<=tolerance for r in pairs))
