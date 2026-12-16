import pytest
from auto_annotation_tool.training.dynamic_mz_policy import *


def data(values):
    return [dict(class_id=i,char=c,val_instances=20 if c in values else 0,
                 ap50=values.get(c),measurement='measured' if c in values else 'no_gt') for i,c in enumerate(ALPHABET)]


def decision(rows,**kwargs):
    args=dict(initial_images=320,current_images=320,added_images=0,reachable=set(ALPHABET)-{'Q'},epoch=10,total_epochs=25)
    args.update(kwargs)
    return decide(dict(enabled=True),rows,**args)


def test_handoff_example_and_no_random_budget_fill():
    result=decision(data({'0':.96,'1':.92,'2':.90,'B':.78,'Z':.70}))
    assert result['median_ap50']==.90 and result['budget_images']==32
    assert result['goals']=={'B':12,'Z':20}
    assert boundaries(25,dict(enabled=True))==[10,20]


def test_boundary_unweighted_median_and_class_id_tie():
    rows=data({'0':.9,'1':.9,'2':.9,'B':.8,'Z':.8})
    rows[0]['val_instances']=20000
    result=decide(dict(enabled=True,block_images=1),rows,initial_images=320,current_images=320,added_images=0,
                  reachable=set(ALPHABET),epoch=10,total_epochs=20)
    assert result['goals']=={'B':1}
    assert next(r for r in result['rows'] if r['char']=='Z')['goal_added_occurrences']==0


def test_mapping_uses_ids_and_distinguishes_zero_no_gt_and_missing():
    gt=[0]*36;gt[11]=22;gt[35]=10
    rows=measurements(list(ALPHABET),gt,[35,11],[.7,0.],observed_gt=gt)
    assert rows[11]['ap50']==0 and rows[35]['ap50']==.7 and rows[0]['ap50'] is None
    rows=measurements(list(ALPHABET),gt,[],[],observed_gt=gt)
    assert rows[11]['ap50'] is None
    with pytest.raises(ConsistencyError,match='Brak wiarygodnego'):decision(rows)
    zero=measurements(list(ALPHABET),gt,[],[],observed_gt=gt,predictions=[0]*36,true_positives=[0]*36)
    assert zero[11]['ap50']==0. and zero[11]['measurement']=='zero_from_validator_stats'


@pytest.mark.parametrize('bad',[[1]*36,[0]*35])
def test_val_counts_must_match_annotations(bad):
    with pytest.raises(ConsistencyError):measurements(list(ALPHABET),[0]*36,[],[],observed_gt=bad)


def test_unreachable_q_is_measured_but_not_silently_removed_from_median():
    result=decision(data({'0':.95,'1':.95,'Q':.1}))
    assert result['median_ap50']==.95 and result['reason']=='unreachable_targets'
    assert result['unreachable'] and result['goals']=={}


def test_final_epoch_stop_and_integer_limits_never_force_one_image():
    rows=data({'0':.9,'1':.9,'Z':0.})
    assert decision(rows,epoch=25)['reason']=='final_epoch'
    assert decision(rows,stopping=True)['reason']=='training_stopped'
    assert decision(rows,initial_images=5,current_images=5)['budget_images']==0
    assert decision(rows,current_images=416,added_images=96)['reason']=='limit_reached'


def test_improvement_and_low_val_coverage_do_not_create_goals():
    assert decision(data({'0':.9,'1':.88,'Z':.87}))['reason']=='no_weak_classes'
    rows=data({'0':.9,'Z':0.});rows[35]['val_instances']=19
    assert decision(rows)['reason']=='fewer_than_two_classes'
    assert normalize()['enabled'] is False
