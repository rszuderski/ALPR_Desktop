"""Versioned, opt-in class-metric policy for one native MZ training run."""
from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR
import math
import statistics

from ..synthetic_plates.grammar import ALPHABET, canonical_hash

LEGACY_SCHEMA='alpr.dynamic_mz_policy.v1'
SCHEMA='alpr.dynamic_mz_policy.v2'
LEGACY_DEFAULTS=dict(schema=LEGACY_SCHEMA,enabled=False,interval_epochs=10,min_val_instances=20,
              deficit_pp=10.,block_percent=10.,block_images=500,total_percent=30.)
DEFAULTS={**{k:v for k,v in LEGACY_DEFAULTS.items() if k!='deficit_pp'},'schema':SCHEMA,
          'metric':'ap50','threshold':10.,'threshold_unit':'pp'}
METRICS={'ap50':'AP50','ap50_95':'AP50–95'}
DECISION_INPUT_FIELDS=('schema','key','epoch','policy','policy_sha256','initial_images','train_before','added_before',
    'median_ap50','budget_images','goals','unreachable','rows','reason','limits','limiting_factors',
    'input_revision','input_revision_sha256','measurement','measurement_sha256','weights_sha256','used_ema','ema_updates','controlled_metrics_test')


def decision_sha(record):
    fields=DECISION_INPUT_FIELDS
    if record.get('schema')=='alpr.dynamic_mz_decision.v2':fields+=('metric','median_score','selection_cutoff')
    if record.get('schema')=='alpr.mz_staged_decision.v1':
        fields+=('metric','staged','primary_requests','selected_classes','ranking_tie','allocation_unit','selection_mode')
        fields+=tuple(k for k in ('selection_boundary_tie','ranking_tie_classes') if k in record)
    return canonical_hash({key:record.get(key) for key in fields})


def verify_decision(record):
    if record.get('decision_sha256')!=decision_sha(record):raise ConsistencyError('Zmieniono pomiar lub zamrożone cele decyzji.')
    return record


class ConsistencyError(ValueError):
    """Stop with durable evidence; this is never a quality rejection."""


def normalize(value=None):
    value=dict(value or {})
    schema=value.get('schema',LEGACY_SCHEMA if 'deficit_pp' in value else SCHEMA)
    defaults=LEGACY_DEFAULTS if schema==LEGACY_SCHEMA else DEFAULTS
    if set(value)-set(defaults):raise ValueError('Nieznane ustawienie dynamicznego uzupełniania TRAIN.')
    result={**defaults,**value}
    if schema not in (SCHEMA,LEGACY_SCHEMA) or type(result['enabled']) is not bool:
        raise ValueError('Nieobsługiwana polityka dynamicznego uzupełniania.')
    for key,low,high in (('interval_epochs',1,100000),('min_val_instances',1,1000000),('block_images',0,100000)):
        if type(result[key]) is not int or not low<=result[key]<=high:
            raise ValueError(f'{key}: wymagana liczba całkowita {low}–{high}.')
    for key,high in ((('deficit_pp' if schema==LEGACY_SCHEMA else 'threshold'),100),('block_percent',100),('total_percent',1000)):
        v=result[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=high:
            raise ValueError(f'{key}: wymagana liczba od 0 do {high}.')
        result[key]=float(v)
    if schema==SCHEMA:
        if result['metric'] not in METRICS:raise ValueError('Nieznana metryka wyboru znaków.')
        if result['threshold_unit'] not in ('pp','percent'):raise ValueError('Nieznana jednostka progu.')
        if result['threshold']<=0:raise ValueError('O ile poniżej mediany: wpisz liczbę większą od 0, do 100.')
    return result


def selection(policy):
    """Interpret recognized legacy policies without rewriting their signed data."""
    p=normalize(policy)
    return p.get('metric','ap50'),p.get('threshold',p.get('deficit_pp')),p.get('threshold_unit','pp')


def median_value(decision):return decision.get('median_score',decision.get('median_ap50'))


def cutoff(median,threshold,unit):
    return median-threshold/100 if unit=='pp' else median*(1-threshold/100)


def policy_sha(value):return canonical_hash(normalize(value))


def floor_percent(number,percent):
    return int((Decimal(number)*Decimal(str(percent))/Decimal(100)).to_integral_value(rounding=ROUND_FLOOR))


def boundaries(epochs,policy):
    policy=normalize(policy)
    return list(range(policy['interval_epochs'],int(epochs),policy['interval_epochs'])) if policy['enabled'] else []


def validate_names(names):
    if isinstance(names,dict):
        if {int(k) for k in names}!=set(range(36)):raise ConsistencyError('Niezgodne ID klas MZ.')
        names=[names.get(i,names.get(str(i))) for i in range(36)]
    if list(names or [])!=list(ALPHABET):raise ConsistencyError('Wymagana rzeczywista mapa 36 klas MZ, bez zmiany kolejności.')
    return list(ALPHABET)


def measurements(names,gt_counts,ap_class_index,ap50,*,observed_gt,predictions=None,true_positives=None,ap=None,precision=None,recall=None,ap_matrix=None,f1=None):
    """Map native validator rows by IDs. Missing measurements are never mean-filled."""
    validate_names(names)
    if len(gt_counts)!=36 or len(observed_gt)!=36 or list(map(int,gt_counts))!=list(map(int,observed_gt)):
        raise ConsistencyError('Liczności walidatora nie odpowiadają zamrożonym anotacjom VAL.')
    ids=[int(i) for i in ap_class_index]
    if len(ids)!=len(set(ids)) or any(not 0<=i<36 for i in ids) or len(ids)!=len(ap50):
        raise ConsistencyError('Niekompletne lub powtórzone ID klas w wyniku walidacji.')
    index={c:i for i,c in enumerate(ids)}
    if ap_matrix is not None:
        if len(ap_matrix)!=len(ids) or any(len(row)!=10 for row in ap_matrix):
            raise ConsistencyError('AP50–95 wymaga dziesięciu progów IoU dla każdej klasy.')
        if any(not math.isfinite(float(v)) or not 0<=float(v)<=1 for row in ap_matrix for v in row):
            raise ConsistencyError('Nieprawidłowa macierz AP dla progów IoU.')
        if any(abs(float(row[0])-float(ap50[i]))>1e-10 for i,row in enumerate(ap_matrix)):
            raise ConsistencyError('AP50 różni się od kolumny IoU 0,50.')
        ap=[sum(map(float,row))/10 for row in ap_matrix]
    records=[]
    for c,char in enumerate(ALPHABET):
        row=dict(class_id=c,char=char,val_instances=int(gt_counts[c]),ap50=None,ap50_95=None,precision=None,recall=None,f1=None,
                 measurement='no_gt' if not gt_counts[c] else 'unavailable')
        if c in index:
            i=index[c];value=float(ap50[i])
            if not math.isfinite(value) or not 0<=value<=1:raise ConsistencyError('Nieprawidłowe AP50 klasy '+char)
            if gt_counts[c]:
                row.update(ap50=value,measurement='measured')
                for key,values in (('ap50_95',ap),('precision',precision),('recall',recall),('f1',f1)):
                    if values is not None:
                        if len(values)!=len(ids):raise ConsistencyError('Niezgodna długość diagnostyki klasowej.')
                        row[key]=float(values[i])
                        if not math.isfinite(row[key]) or not 0<=row[key]<=1:raise ConsistencyError('Nieprawidłowy pomiar '+key+' klasy '+char)
                if ap_matrix is not None:row['ap_by_iou']=list(map(float,ap_matrix[i]))
        elif gt_counts[c] and predictions is not None and true_positives is not None:
            # A fully collected validator pass can prove a genuine zero even
            # when its compact AP table has omitted this class.
            if len(predictions)!=36 or len(true_positives)!=36:raise ConsistencyError('Niepełne statystyki predykcji.')
            if int(true_positives[c])==0:
                row.update(ap50=0.,ap50_95=0.,measurement='zero_from_validator_stats',
                           zero_evidence=dict(predictions=int(predictions[c]),true_positives=0))
        records.append(row)
    return records


def decide(policy,rows,*,initial_images,current_images,added_images,reachable,epoch,total_epochs,stopping=False):
    policy=normalize(policy)
    metric,threshold,unit=selection(policy)
    modern=policy['schema']==SCHEMA
    if min(initial_images,current_images,added_images)<0 or current_images!=initial_images+added_images:
        raise ConsistencyError('Niespójny bilans liczby obrazów TRAIN.')
    if len(rows)!=36 or {r['class_id'] for r in rows}!=set(range(36)):
        raise ConsistencyError('Pomiar nie obejmuje wszystkich klas MZ.')
    result=dict(schema='alpr.dynamic_mz_decision.v2' if modern else 'alpr.dynamic_mz_decision.v1',epoch=int(epoch),policy=policy,policy_sha256=policy_sha(policy),
                initial_images=initial_images,train_before=current_images,added_before=added_images,
                median_ap50=None,budget_images=0,goals={},unreachable={},rows=[dict(r) for r in rows],reason=None)
    if modern:result.update(metric=metric,median_score=None,selection_cutoff=None)
    if not policy['enabled']:result['reason']='disabled';return result
    if stopping or epoch>=total_epochs:result['reason']='training_stopped' if stopping else 'final_epoch';return result
    if epoch%policy['interval_epochs']:result['reason']='between_boundaries';return result
    eligible=[]
    for row in result['rows']:
        if row.get('char')!=ALPHABET[row['class_id']] or type(row.get('val_instances')) is not int or row['val_instances']<0:
            raise ConsistencyError('Niezgodny identyfikator lub liczność klasy walidacji.')
        for key in METRICS:
            if row.get(key) is not None and (not math.isfinite(float(row[key])) or not 0<=row[key]<=1):
                raise ConsistencyError('Nieprawidłowy pomiar '+METRICS[key]+' klasy '+row['char'])
        if modern and row['val_instances'] and row.get(metric) is None:
            raise ConsistencyError('Brak wiarygodnego pomiaru '+METRICS[metric]+' dla klasy '+row['char'])
        if row['val_instances']==0:row['eligibility']='no_gt'
        elif row['val_instances']<policy['min_val_instances']:row['eligibility']='insufficient_gt'
        elif row.get(metric) is None:raise ConsistencyError('Brak wiarygodnego pomiaru '+METRICS[metric]+' dla klasy '+row['char'])
        else:row['eligibility']='eligible';eligible.append(row)
    if len(eligible)<2:result['reason']='fewer_than_two_classes';return result
    median=statistics.median(r[metric] for r in eligible)
    boundary=cutoff(median,threshold,unit)
    if metric=='ap50':result['median_ap50']=median
    if modern:result.update(median_score=median,selection_cutoff=boundary)
    weak=[]
    for row in eligible:
        deficit=median-row[metric];row['deficit']=deficit
        row['weak']=(median>0 and row[metric]<median and row[metric]<=boundary+1e-12) if modern else (deficit>1e-12 and deficit+1e-12>=threshold/100)
        row['reachable']=row['char'] in reachable
        if row['weak']:
            if row['reachable']:weak.append(row)
            else:result['unreachable'][row['char']]='Znak nieosiągalny w zapisanej recepturze i gramatyce.'
    if not weak:result['reason']='unreachable_targets' if result['unreachable'] else 'no_weak_classes';return result
    caps=dict(block_percent=floor_percent(current_images,policy['block_percent']),block_images=policy['block_images'],
              total_remaining=max(0,floor_percent(initial_images,policy['total_percent'])-added_images))
    budget=max(0,min(caps.values()));result.update(budget_images=budget,limits=caps)
    result['limiting_factors']=[k for k,v in caps.items() if v==budget]
    if budget==0:result['reason']='limit_reached';return result
    total=sum(r['deficit'] for r in weak)
    allocations=[]
    for row in weak:
        exact=budget*row['deficit']/total;base=math.floor(exact+1e-12)
        allocations.append([row,base,exact-base])
    remaining=budget-sum(a[1] for a in allocations)
    for item in sorted(allocations,key=lambda a:(-round(a[2],12),a[0]['class_id']))[:remaining]:item[1]+=1
    for row,goal,_ in allocations:
        row['goal_added_occurrences']=goal
        if goal:result['goals'][row['char']]=goal
        else:row['allocation_reason']='insufficient_budget_for_class'
    result['reason']='targets_selected'
    return result
