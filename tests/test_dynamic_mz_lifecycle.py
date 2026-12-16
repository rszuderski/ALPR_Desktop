from types import SimpleNamespace

from test_pz1_procedural_stage3b2a import real_fixture,config,digests
from test_dynamic_mz_policy import data as metrics
from auto_annotation_tool.training.dynamic_mz import DynamicRun,REQUEST_SCHEMA
from auto_annotation_tool.training.dynamic_mz_policy import decide,decision_sha
from auto_annotation_tool.training import dynamic_mz_data as data
from auto_annotation_tool.training.dynamic_mz_history import rows,class_note
from auto_annotation_tool.synthetic_plates.batch import read


def test_real_qc_rejecting_all_attempts_keeps_train_and_finite_journal(tmp_path,monkeypatch):
    from auto_annotation_tool.config import CONFIG
    monkeypatch.setattr(CONFIG,'WORKSPACE_DIR',tmp_path/'workspace')
    source=real_fixture(tmp_path/'source');before=digests(source);weights=tmp_path/'weights.pt';weights.write_bytes(b'identity only, no training in this test')
    cfg=config();cfg['qualification_policy']['thresholds']['min_width']=1000
    policy=dict(enabled=True,interval_epochs=1,min_val_instances=1,block_images=1,block_percent=100,total_percent=100)
    run=SimpleNamespace(id='all_rejected',output_dir=str(tmp_path/'run'),device='cpu',training_target='char',epochs=3,
                        current_epoch=1,training_protocol_requested={'seed':42},training_protocol_snapshot={})
    owner=SimpleNamespace(current_run=run,history=SimpleNamespace(update_run=lambda *a,**k:None),should_stop=False,should_pause=False,on_progress=None)
    context=DynamicRun(owner,source,weights,dict(schema=REQUEST_SCHEMA,policy=policy,recipe=cfg))
    decision=decide(policy,metrics({'0':.9,'1':.9,'B':.1}),initial_images=1,current_images=1,added_images=0,
                    reachable=context.reachable(),epoch=1,total_epochs=3)
    decision.update(key='qc_rejected',input_revision=context.revision['revision_id'],input_revision_sha256=context.revision['sha256'],
                    state='prepared',added_images=0,actual_added_occurrences={},summary=dict(reason='targets_selected',epoch=1,train_before=1,train_after=1,added_images=0))
    decision['decision_sha256']=decision_sha(decision);data.save(context._decision_path(decision['key']),decision)
    context.complete_decision(decision['key'])
    result=read(context._decision_path(decision['key']))
    assert result['state']=='empty' and result['summary']['reason']=='all_attempts_rejected'
    assert result['unmet_goals']=={'B':1} and sum(result['rejections'].values())==1
    assert context.revision['revision_id']=='r000000' and len(list((context.root/'revisions').iterdir()))==1
    context.complete_decision(decision['key'])
    assert read(context._decision_path(decision['key']))==result and digests(source)==before


def test_history_distinguishes_unmeasured_zero_low_gt_and_unreachable():
    values=metrics({'0':.9,'B':0.,'Q':.1});values[0]['val_instances']=1
    decision=decide(dict(enabled=True),values,initial_images=320,current_images=320,added_images=0,
                    reachable={'B'},epoch=10,total_epochs=20)
    decision.update(state='skipped',after_ap50={},actual_added_occurrences={})
    table={row[0]:row for row in rows(decision)}
    assert table['B'][2]=='0.00%' and table['A'][2]=='Brak pomiaru' and table['B'][-1]=='Brak pomiaru'
    assert 'Za mało' in class_note(decision,'0') and 'Brak oznaczonych' in class_note(decision,'A')
