"""Private whole-plate VAL measurements using the existing MZ text evaluator."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import os

from ..registration_text import normalize_registration,NORMALIZATION_POLICY
from ..ranking.mobile_human_review import align_plate_text
from ..ranking.mz_whole_plate_evaluation import read_plate_records,aggregate_plate_metrics,READING_ORDER_POLICY,approved_manifest_text
from ..synthetic_plates.grammar import ALPHABET,canonical_hash
from ..synthetic_plates import batch as native
from .dynamic_mz_data import sealed,checked,save

SCHEMA='alpr.mz_validation_readout.v1'
POPULATION_SCHEMA='alpr.mz_readout_population.v1'
POLICY_SCHEMA='alpr.mz_readout_policy.v1'
ALIGNMENT='unit_edit_cost; maximum_matches; diagonal_deletion_insertion; ambiguous_min_cost_paths_counted'
EMPTY='∅'


def policy(value=None):
    result=dict(schema=POLICY_SCHEMA,confidence=.25,iou=.45,max_det=300,agnostic_nms=False,
                reading_order=READING_ORDER_POLICY,normalization=NORMALIZATION_POLICY,
                decoder='existing_mz_whole_plate_evaluation',alignment=ALIGNMENT)
    if value:
        if set(value)-set(result):raise ValueError('Nieznane ustawienie odczytu MZ.')
        result.update(value)
    for key in ('schema','reading_order','normalization','decoder','alignment'):
        if value and key in value and value[key]!=policy()[key]:raise ValueError('Nieobsługiwana polityka odczytu MZ.')
    if not 0<float(result['confidence'])<1 or not 0<float(result['iou'])<1 or type(result['max_det']) is not int or not 1<=result['max_det']<=1000:
        raise ValueError('Nieprawidłowy punkt pracy odczytu MZ.')
    return result


def ambiguous_alignment(gt,pred):
    """Count minimum unit-cost alignments up to two, including repeated glyphs."""
    last=list(range(len(pred)+1));ways=[1]*(len(pred)+1)
    for i,a in enumerate(gt,1):
        current=[i];counts=[1]
        for j,b in enumerate(pred,1):
            candidates=(last[j-1]+int(a!=b),last[j]+1,current[j-1]+1)
            best=min(candidates);current.append(best)
            counts.append(min(2,sum(n for cost,n in zip(candidates,(ways[j-1],ways[j],counts[j-1])) if cost==best)))
        last,ways=current,counts
    return ways[-1]>1


def summarize(population,predictions,*,weights_sha256,configuration,epoch):
    """Missing records are errors; an explicitly empty result is a failed read."""
    references=population['items'];ids=[r['id'] for r in references]
    if len(set(ids))!=len(ids) or set(ids)!=set(predictions):
        raise ValueError('Niekompletny pomiar odczytu: duplikat ID lub brak rekordu obrazu.')
    rows=[];excluded=Counter();matrix=[[0]*37 for _ in range(37)]
    index={c:i for i,c in enumerate(ALPHABET+EMPTY)};single=Counter();single_insertions=multiple=ambiguity=0
    for reference in references:
        prediction=predictions[reference['id']]
        if prediction.get('status')!='processed':raise ValueError('Błąd techniczny odczytu obrazu: '+reference['id'])
        if reference.get('excluded'):
            excluded[reference['excluded']]+=1;continue
        gt=reference['ground_truth']
        reading=read_plate_records(prediction['predictions'])
        pair=asdict(align_plate_text(gt,reading['prediction']))
        pair.update(reading,id=reference['id'])
        pair['ambiguous_alignment']=ambiguous_alignment(gt,reading['prediction'])
        ambiguity+=pair['ambiguous_alignment'];errors=[]
        for operation in pair['alignment']:
            left=operation['ground_truth'] or EMPTY;right=operation['prediction'] or EMPTY
            if left not in index or right not in index:raise ValueError('Odczyt spoza mapy 36 klas MZ.')
            matrix[index[left]][index[right]]+=1
            if operation['kind']!='correct':errors.append(operation)
        if len(errors)==1:
            if errors[0]['kind']=='extra':single_insertions+=1
            else:single[errors[0]['ground_truth']]+=1
        elif len(errors)>1:multiple+=1
        rows.append(pair)
    summary=aggregate_plate_metrics(rows)
    denominators={c:sum(matrix[index[c]]) for c in ALPHABET}
    confusions=[dict(expected=a,predicted=b,count=matrix[i][j],
                     gt_occurrences=denominators[a] if a!=EMPTY else None,
                     share=matrix[i][j]/denominators[a] if a!=EMPTY and denominators[a] else None)
                for i,a in enumerate(ALPHABET+EMPTY) for j,b in enumerate(ALPHABET+EMPTY)
                if i!=j and matrix[i][j]]
    confusions.sort(key=lambda r:(-r['count'],r['expected'],r['predicted']))
    matrix[-1][-1]=None
    summary.update(schema=SCHEMA,status='complete',epoch=epoch,weights_sha256=weights_sha256,
        population_sha256=population['sha256'],policy=policy(configuration),policy_sha256=canonical_hash(policy(configuration)),
        population_images=len(ids),excluded_images=sum(excluded.values()),excluded_reasons=dict(excluded),
        matrix_classes=list(ALPHABET)+[EMPTY],confusion_matrix=matrix,confusions=confusions,
        single_error_by_gt={c:single[c] for c in ALPHABET},single_insertion_plates=single_insertions,
        multiple_error_plates=multiple,ambiguous_alignments=ambiguity,
        source='same_forward_as_current_epoch_validator; independent_postprocess',
        scope='MZ_crop_readout; not_phone_or_MT_to_MZ')
    return sealed(summary),rows


def reference_items(source,initial):
    """Read only the frozen VAL membership, never borrow TRAIN/TEST text."""
    metadata=native.read(Path(source)/'metadata_manifest.json')
    by_path={r['image_path']:r for r in metadata['items'] if not r.get('reference_only')}
    result=[]
    for item in initial:
        if item['split']!='val':continue
        name=item['image_path'].removeprefix('initial/')
        record=by_path.get(name,{})
        row=dict(id=canonical_hash(dict(path=name,sha256=item['image_sha256'])),image_path=item['image_path'],
                 image_sha256=item['image_sha256'],label_sha256=item['label_sha256'])
        try:
            if record.get('procedural_root'):
                glyphs=record.get('synthetic_reference',{}).get('glyphs',[])
                text=normalize_registration(record.get('plate_text') or record.get('text'))
                observed=''.join(str(g.get('char') or g.get('character') or ALPHABET[int(g['class_id'])]) for g in glyphs)
                if not text or text!=normalize_registration(observed):raise ValueError('missing_complete_synthetic_transcription')
                row.update(ground_truth=text,ground_truth_source='native_PZ1_complete_procedural_text')
            else:
                row.update(ground_truth=approved_manifest_text(record),ground_truth_source='approved_PZ3_manifest')
        except (ValueError,KeyError,IndexError,TypeError):row['excluded']='missing_or_incomplete_ground_truth'
        result.append(row)
    if len({r['id'] for r in result})!=len(result):raise ValueError('Powtórzony identyfikator tablicy w VAL.')
    return result


def freeze(root,source,initial,configuration,*,provided=None):
    items=reference_items(source,initial) if provided is None else provided
    # Worker-provided records must match the exact frozen VAL images.
    expected={r['image_sha256'] for r in initial if r['split']=='val'}
    if {r['image_sha256'] for r in items}!=expected or len(items)!=sum(r['split']=='val' for r in initial):
        raise ValueError('Populacja odczytu nie odpowiada zamrożonemu VAL.')
    result=sealed(dict(schema=POPULATION_SCHEMA,items=items,policy=policy(configuration)))
    save(Path(root)/'private/readout_population.json',result)
    return dict(path='private/readout_population.json',sha256=result['sha256'],images=len(items),
                qualified=sum(not r.get('excluded') for r in items),policy=result['policy'])


def load_population(context):
    ref=context.frozen.get('readout')
    if not ref:return None
    value=checked(native.read(context.root/ref['path']),POPULATION_SCHEMA)
    if value['sha256']!=ref['sha256']:raise ValueError('Zmieniono zamrożoną populację odczytu.')
    return value


def path_index(context,population):
    return {os.path.normcase(str((context.root/r['image_path']).resolve())):r['id'] for r in population['items']}
