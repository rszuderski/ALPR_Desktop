import pytest
from auto_annotation_tool.training import dynamic_mz_readout as readout
from auto_annotation_tool.training.dynamic_mz_data import sealed


def measure(pairs):
    items=[];predictions={}
    for i,(gt,pred) in enumerate(pairs):
        key=str(i);items.append(dict(id=key,ground_truth=gt))
        predictions[key]=dict(status='processed',predictions=[dict(character=c,bbox=[20*j,0,20*j+10,30],confidence=.9) for j,c in enumerate(pred)])
    return readout.summarize(sealed(dict(schema=readout.POPULATION_SCHEMA,items=items)),predictions,
                             weights_sha256='a'*64,configuration=readout.policy(),epoch=1)


def test_operator_six_plate_fixture_and_full_confusion_matrix():
    result,pairs=measure([('AB12','AB12'),('B18','818'),('A08','AO8'),('CE4','C4'),('F5','F55'),('K7','')])
    assert result['exact_matches']==result['no_read']==1 and result['plates']==6
    assert result['ground_truth_characters']==17 and result['correct_characters']==12
    assert (result['incorrect_characters'],result['missing_characters'],result['extra_characters'])==(2,3,1)
    assert result['cer']==pytest.approx(6/17)
    assert sum(result['single_error_by_gt'].values())==3
    assert result['single_insertion_plates']==result['multiple_error_plates']==1
    matrix=result['confusion_matrix'];classes=result['matrix_classes']
    assert matrix[classes.index('B')][classes.index('8')]==1
    assert matrix[classes.index('0')][classes.index('O')]==1
    assert matrix[classes.index('E')][-1]==1 and matrix[-1][classes.index('5')]==1
    assert matrix[-1][-1] is None
    assert sum(sum(row) for row in matrix[:-1])==17
    assert sum(sum(row[:-1]) for row in matrix)==15
    assert result['ambiguous_alignments']>=1


def test_direction_zeros_repeated_glyphs_and_cer_above_one():
    result,pairs=measure([('8','B'),('00A','00A'),('A','AAAAA')])
    assert pairs[1]['prediction']=='00A'
    assert next(r for r in result['confusions'] if r['expected']=='8')['predicted']=='B'
    assert measure([('A','AAAAA')])[0]['cer']==4
    assert readout.ambiguous_alignment('F5','F55')
    assert not readout.ambiguous_alignment('AB','AB')


def test_missing_record_duplicate_id_technical_error_and_missing_gt():
    population=sealed(dict(schema=readout.POPULATION_SCHEMA,items=[dict(id='x',excluded='missing_or_incomplete_ground_truth')]))
    call=lambda records:readout.summarize(population,records,weights_sha256='a'*64,configuration=readout.policy(),epoch=1)
    with pytest.raises(ValueError,match='rekordu'):call({})
    with pytest.raises(ValueError,match='techniczny'):call({'x':dict(status='error')})
    result,_=call({'x':dict(status='processed',predictions=[])})
    assert result['excluded_images']==1 and result['plates']==0 and result['cer'] is None
    population['items']*=2
    with pytest.raises(ValueError,match='duplikat'):call({'x':dict(status='processed',predictions=[])})


def test_two_rows_are_ordered_only_from_prediction_geometry():
    population=sealed(dict(schema=readout.POPULATION_SCHEMA,items=[dict(id='x',ground_truth='AB12')]))
    predictions=[dict(character=c,bbox=b,confidence=.9) for c,b in (
        ('2',[40,50,50,80]),('A',[0,0,10,30]),('1',[0,50,10,80]),('B',[40,0,50,30]))]
    result,pairs=readout.summarize(population,{'x':dict(status='processed',predictions=predictions)},
                                  weights_sha256='a'*64,configuration=readout.policy(),epoch=1)
    assert result['exact_matches']==1 and pairs[0]['prediction']=='AB12'
