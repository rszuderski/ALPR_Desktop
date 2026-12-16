import copy
import pytest
from test_pz1_procedural_stage3b2a import config,digests
from auto_annotation_tool.training.pz1_image_count import fit_image_count,image_count
from auto_annotation_tool.training import pz1_procedural_plan as p,pz1_unified_plan as u,pz1_protocol as q
from auto_annotation_tool.training.dataset_augmentation import AugmentationProfile


def test_images_are_not_bases_and_old_recipe_is_unchanged():
    cfg=config();cfg.update(clean_percent=0,variants=2)
    original=copy.deepcopy(cfg)
    assert fit_image_count(cfg,p.planned_requests(cfg))==original
    fitted=fit_image_count(cfg,10)
    assert fitted['entries'][0]['count']==5 and p.planned_requests(fitted)==10
    assert cfg==original
    assert {k:v for k,v in fitted.items() if k!='entries'}=={k:v for k,v in original.items() if k!='entries'}
    with pytest.raises(ValueError,match='proporcjonalnym'):fit_image_count(cfg,11)


def test_preserves_every_selected_category_and_deterministic_proportions():
    from auto_annotation_tool.synthetic_plates.profiles import combinations,DEFAULT_GEOMETRY
    cfg=config();cfg['entries']=[dict(geometry=g,category=c,count=5,prefixes=[]) for g,c in combinations() if g==DEFAULT_GEOMETRY]
    count=len(cfg['entries'])
    with pytest.raises(ValueError,match='rodzajów'):fit_image_count(cfg,count-1)
    fitted=fit_image_count(cfg,1000)
    assert sum(row['count'] for row in fitted['entries'])==1000
    assert len(fitted['entries'])==count and all(row['count']>0 for row in fitted['entries'])
    assert max(row['count'] for row in fitted['entries'])-min(row['count'] for row in fitted['entries'])<=1
    assert fit_image_count(cfg,1000)==fitted


@pytest.mark.parametrize('bad',['-1','1.5','','abc','2000001'])
def test_invalid_image_count_is_not_coerced(bad):
    with pytest.raises(ValueError):image_count(bad)


def test_upper_bound_is_finite():
    cfg=config();cfg.update(clean_percent=0,variants=20)
    fitted=fit_image_count(cfg,2000000)
    assert fitted['entries'][0]['count']==100000
    assert p.planned_requests(fitted)==2000000


def test_real_c_engine_5_2_2_and_revision_preserves_evaluation(tmp_path):
    cfg=config();bound=q.synthetic_binding(cfg['context'])
    train=p.create_plan(fit_image_count(cfg,5),bound)
    evaluation={r:fit_image_count(cfg,2) for r in ('val','test')}
    plan=u.create_plan(train,bound,AugmentationProfile(task_target='char').normalized(),protocol=q.SYNTHETIC,evaluation=evaluation)
    assert plan['evaluation']['minimum_accepted']==dict(val=2,test=2)
    first=tmp_path/'first';out=p.execute_plan(None,plan,tmp_path/'parts',first,workspace=tmp_path/'workspace')
    assert out['counts']==dict(train=5,val=2,test=2,total=9)
    before=digests(first)
    newer=u.create_plan(p.create_plan(fit_image_count(cfg,1),bound),bound,AugmentationProfile(task_target='char').normalized(),
        protocol=q.SYNTHETIC,evaluation={'reuse_from':str(first)})
    second=tmp_path/'second';p.execute_plan(None,newer,tmp_path/'parts',second,workspace=tmp_path/'workspace')
    assert q.read_experiment(second)['counts']==dict(train=6,val=2,test=2)
    assert digests(first)==before
    assert q.read_experiment(first)['evaluation_files']==q.read_experiment(second)['evaluation_files']


def test_requested_evaluation_count_cannot_bypass_real_qc(tmp_path):
    import json
    cfg=config();bound=q.synthetic_binding(cfg['context'])
    evaluation={r:fit_image_count(cfg,2) for r in ('val','test')}
    evaluation['val']['qualification_policy']['thresholds']['min_width']=1000
    plan=u.create_plan(p.create_plan(fit_image_count(cfg,5),bound),bound,AugmentationProfile(task_target='char').normalized(),
        protocol=q.SYNTHETIC,evaluation=evaluation)
    with pytest.raises(ValueError,match='Nie powstała żadna kwalifikowana próbka') as failure:
        p.execute_plan(None,plan,tmp_path/'parts',tmp_path/'out',workspace=tmp_path/'workspace')
    assert 'VAL' in str(failure.value) and '2 z 2 prób, przyjęto 0, odrzucono 2' in str(failure.value)
    assert not (tmp_path/'out').exists()
    statuses=list((tmp_path/'parts').rglob('qualification_summary.json'));assert len(statuses)==1
    status=json.loads(statuses[0].read_text('utf-8'))
    accounting=status['summary']['qualification_accounting']
    assert status['state']=='no_qualified_output'
    assert accounting['planned_requests']==2 and accounting['accepted_outputs']==0
    assert accounting['processed_requests']==2 and accounting['rejected_requests']==2
