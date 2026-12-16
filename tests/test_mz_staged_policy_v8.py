from copy import deepcopy
import pytest
from auto_annotation_tool.training import mz_staged_policy as staged
from auto_annotation_tool.training.dynamic_mz_policy import DEFAULTS,decide
from auto_annotation_tool.synthetic_plates.grammar import ALPHABET


def rows():
    return [dict(class_id=i,char=c,val_instances=40,ap50=.5+i/100,ap50_95=.3+i/100,measurement='measured') for i,c in enumerate(ALPHABET)]


def choose(values=None,table=None,**changes):
    args=dict(initial_images=100,current_images=100,added_images=0,reachable=set(ALPHABET)-{'Q'},epoch=10,total_epochs=40)
    args.update(changes)
    return staged.select(values,dict(DEFAULTS,enabled=True),table or rows(),**args)


def test_stages_form_common_history_and_distinct_strategy_controls():
    plan=staged.graph(staged.DEFAULTS);by={n['id']:n for n in plan}
    assert staged.horizon(None)==40
    assert by['E0']['end_epoch']==40 and by['E2_stage_1']['anchor']==10
    assert by['E2_stage_1']['measurements']==[20,30]
    assert by['E2_stage_2']['parent']=='E2_stage_1' and by['E2_stage_2']['anchor']==20
    assert by['E2_stage_2']['measurements']==[30,40]
    assert by['E1_batch_2']['parent']=='E2_stage_1'
    assert by['E1_strategy_2']['parent']=='E1_batch_1'
    assert by['E2_stage_1']['end_epoch']==40  # existing continuation is stage-2 control
    for node in plan:
        if node['parent']:assert by[node['parent']]['anchor']<=node['anchor']<by[node['parent']]['end_epoch']


def test_non_ten_intervals_and_invalid_window():
    p=dict(staged.DEFAULTS,first_epoch=7,checkpoint_every=4,comparison_epochs=9,stage_count=3)
    assert staged.horizon(p)==24 and staged.points(p,2)==(11,[15,19,20])
    with pytest.raises(ValueError):staged.normalize(dict(p,checkpoint_every=10))


def test_top_n_uses_zero_and_exact_unrounded_order_evenly_allocates_primary_requests():
    table=rows();table[2]['ap50']=0.;table[3]['ap50']=.10000000001;table[4]['ap50']=.1
    decision=choose(dict(staged.DEFAULTS,stage_images=8),table)
    assert decision['selected_classes']==[2,4,3]
    assert decision['primary_requests']=={'2':3,'4':3,'3':2}
    assert decision['goals']==decision['primary_requests']
    later=deepcopy(table);later[2]['ap50']=.9
    assert choose(dict(staged.DEFAULTS,stage_images=8),later)['selected_classes']!=decision['selected_classes']
    assert decision['selected_classes']==[2,4,3]


def test_missing_metric_low_support_unreachable_and_no_padding():
    table=rows()
    for row in table:row['val_instances']=0
    table[0].update(val_instances=40,ap50=None)
    table[1].update(val_instances=19)
    table[2].update(val_instances=40,ap50=0.)
    table[3].update(val_instances=40)
    result=choose(table=table,reachable={'2'})
    assert result['selected_classes']==[] and result['reason']=='all_equal_scores'
    assert result['rows'][0]['eligibility']=='missing_metric'
    assert result['rows'][1]['eligibility']=='insufficient_gt'
    assert result['rows'][3]['eligibility']=='unreachable'
    assert choose(table=table,reachable=set())['reason']=='no_eligible_classes'


def test_mode_parameters_are_independent_and_limits_stop_generation():
    table=rows();base=dict(DEFAULTS,enabled=True)
    args=dict(initial_images=100,current_images=100,added_images=0,reachable=set(ALPHABET),epoch=10,total_epochs=40)
    one=staged.select(None,base,table,**args)
    two=staged.select(None,dict(base,threshold=99,interval_epochs=3),table,**args)
    assert one['selected_classes']==two['selected_classes'] and one['goals']==two['goals']
    assert choose(current_images=130,added_images=30)['reason']=='limit_reached'
    assert choose(stopping=True)['budget_images']==0
    assert choose(epoch=40)['reason']=='final_epoch'
    assert set(staged.count_schedule(10,2))=={'schema','events'}
    assert staged.count_schedule(10,0)['events']==[]


def test_plateau_is_descriptive_without_a_frozen_tolerance():
    sequence=[dict(epoch=i,map50_95=.3+i*.001) for i in range(15,21)]
    assert staged.plateau(sequence)['plateau'] is None
    assert staged.plateau(sequence)['comparisons'][0]['change']==pytest.approx(.003)
    assert not staged.plateau(sequence,tolerance=.001)['plateau']
    assert staged.plateau(sequence,tolerance=.004)['plateau']
