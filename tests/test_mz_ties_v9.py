from test_mz_staged_policy_v8 import rows,choose
from auto_annotation_tool.training.mz_staged_policy import count_schedule


def test_all_equal_measured_zero_or_nonzero_does_not_create_target_or_random_dose():
    for score in (0.,.4):
        table=rows()
        for r in table:r['ap50']=score
        result=choose(table=table)
        assert result['reason']=='all_equal_scores' and result['budget_images']==0
        assert result['goals']=={} and result['selected_classes']==[]
        assert count_schedule(10,0)['events']==[]


def test_zero_subset_and_boundary_tie_keep_exact_id_order_without_missing_values():
    table=rows()
    for i in (0,1,2,3):table[i]['ap50']=0.
    table[4]['ap50']=None;table[5]['val_instances']=0
    result=choose(table=table)
    assert result['selected_classes']==[0,1,2]
    assert result['selection_boundary_tie'] and result['ranking_tie_classes']==[0,1,2,3]
    assert result['rows'][4]['eligibility']=='missing_metric' and result['rows'][5]['eligibility']=='no_gt'
    table[3]['ap50']=1e-15
    result=choose(table=table)
    assert result['selected_classes']==[0,1,2] and not result['selection_boundary_tie']
