from copy import deepcopy
from types import SimpleNamespace

from auto_annotation_tool.training import dynamic_mz_usage as usage


def test_v4_accumulation_crosses_epochs_and_measurements_are_frozen(tmp_path):
    revision={'train':[dict(image_sha256='r1',decision_key='epoch1'),dict(image_sha256='r2',decision_key='epoch2')]}
    usage.append(tmp_path,'gradient_usage.jsonl',dict(kind='gradient',epoch=2,batch=33,global_batch=65,new_image_ids=['r1']))
    second=usage.at_measurement(tmp_path,revision,2,32,pending=['r1'])
    r1=second['revisions'][0]
    assert r1['used_unique_images']==0 and r1['pending_images']==1
    assert '0 z 1' in usage.describe(r1) and 'czeka' in usage.describe(r1)
    before=deepcopy(second)
    usage.append(tmp_path,'optimizer_usage.jsonl',dict(epoch=3,batch=1,global_batch=66,optimizer_step=33,new_image_ids=['r1']))
    usage.append(tmp_path,'optimizer_usage.jsonl',dict(epoch=3,batch=13,global_batch=78,optimizer_step=39,new_image_ids=['r1','r2']))
    third=usage.at_measurement(tmp_path,revision,3,49)
    assert [r['used_unique_images'] for r in third['revisions']]==[1,1]
    assert third['revisions'][0]['first_updates']['r1']['optimizer_step']==33
    assert third['revisions'][1]['first_updates']['r2']['optimizer_step']==39
    assert second==before
    assert usage.at_measurement(tmp_path,revision,2,32,pending=['r1'])==second


def test_multiple_images_repeated_uses_and_discarded_amp_gradient(tmp_path):
    revision={'train':[dict(image_sha256=i,decision_key='d') for i in ('a','b','c')]}
    usage.append(tmp_path,'gradient_usage.jsonl',dict(kind='gradient',epoch=1,batch=1,global_batch=1,new_image_ids=['a','b']))
    usage.append(tmp_path,'gradient_usage.jsonl',dict(kind='discarded_amp_step',epoch=1,batch=1,global_batch=1,new_image_ids=['a','b']))
    assert usage.at_measurement(tmp_path,revision,1,0)['revisions'][0]['used_unique_images']==0
    for step in (1,2):usage.append(tmp_path,'optimizer_usage.jsonl',dict(epoch=2,batch=step,global_batch=step+1,optimizer_step=step,new_image_ids=['b']))
    row=usage.at_measurement(tmp_path,revision,2,2,pending=['c'])['revisions'][0]
    assert row['used_unique_images']==1 and row['pending_images']==1 and row['added_images']==3
    assert not usage.complete_provenance(SimpleNamespace(args=SimpleNamespace(mosaic=.3)))


def test_resume_archives_receipts_for_updates_beyond_the_restored_checkpoint(tmp_path):
    for step in (1,2,3):usage.append(tmp_path,'optimizer_usage.jsonl',dict(epoch=step,batch=1,global_batch=step*10,optimizer_step=step,new_image_ids=['a']))
    original=(tmp_path/'optimizer_usage.jsonl').read_bytes()
    usage.recover(tmp_path,dict(epoch=1,batches_seen=20,optimizer_updates=2))
    assert len(usage.read_events(tmp_path/'optimizer_usage.jsonl'))==2
    assert (tmp_path/'usage_recovery/after_epoch_000002/optimizer_usage.jsonl').read_bytes()==original
