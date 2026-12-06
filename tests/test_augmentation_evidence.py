from pathlib import Path
import json,threading
import pytest
from PIL import Image
from auto_annotation_tool.training import augmentation_evidence as ae
from auto_annotation_tool.training.evidence_audit import audit_dataset
from auto_annotation_tool.training.model_provenance import build_dataset_training_provenance


def make_audit(tmp_path, *, outside_train=False):
    root=tmp_path/'dataset';root.mkdir()
    (root/'data.yaml').write_text('train: images/train\nval: images/val\ntest: images/test\nnc: 2\nnames: [A, B]\n',encoding='utf-8')
    for split in ('train','val','test'):
        (root/'images'/split).mkdir(parents=True);(root/'labels'/split).mkdir(parents=True)
    for split,name,color in [('train','crop-a','white'),('train','crop-b','gray'),('train','synth-a','navy'),('val' if outside_train else 'train','synth-b','black'),('val','original-v','green'),('test','original-t','red')]:
        Image.new('RGB',(180,55),color).save(root/'images'/split/(name+'.jpg'))
        (root/'labels'/split/(name+'.txt')).write_text('0 .5 .5 .5 .5\n',encoding='utf-8')
    records=[]
    for name,source,split in [('synth-a','crop-a','train'),('synth-b','crop-b','val' if outside_train else 'train')]:
        records.append(dict(image=f'images\\{split}\\{name}.jpg',label=f'labels/{split}/{name}.txt',source_image=f'images/train/{source}.jpg',source_label=f'labels/train/{source}.txt',source_key=source,augmentation_seed=12,randomness_mode='manual'))
    manifest=dict(schema='augmentation_profile_v1',task_target='char',dataset_dir='C:/old/dataset',generated_files=records,profile=dict(night_strength=.6),profile_jitter=dict(enabled=True),pipeline=dict(components=[dict(id='illumination',active=True)]))
    (root/'augmentation_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    metadata=dict(items=[dict(image_path=f'images/train/{crop}.jpg',crop_identity=crop,provenance=dict(source_image_id='img-sha256-'+'a'*64)) for crop in ('crop-a','crop-b')])
    (root/'metadata_manifest.json').write_text(json.dumps(metadata),encoding='utf-8')
    (root/'augmentation_scope.json').write_text(json.dumps(dict(split_scope='train_only')),encoding='utf-8')
    snapshot=build_dataset_training_provenance(root,target='char')
    data=audit_dataset(root,role='char',snapshot=snapshot)
    return dict(runs=[],datasets={str(root):data}),root


def test_exact_crop_pairing_preserves_two_crops_from_one_scene(tmp_path):
    audit,root=make_audit(tmp_path);v=ae.build_pairs(audit)
    assert len(v['pairs'])==2 and all(r['status']=='VERIFIED_PAIR' for r in v['pairs'])
    assert {r['source_metadata']['crop_identity'] for r in v['pairs']}=={'crop-a','crop-b'}
    assert len({r['files']['source_image']['sha256'] for r in v['pairs']})==2
    assert all(r['seed']==12 and r['per_image_parameters'] is None for r in v['pairs'])
    assert v['datasets'][0]['summary']==audit['datasets'][str(root)]['summary']
    images,status=ae.load_pair_images(v['pairs'][0],v['datasets'][0]);assert len(images)==2 and all(s.startswith('VERIFIED') for s in status)
    for im in images:im.close()


def test_exact_old_root_rebase_and_escape_rejection(tmp_path):
    root=tmp_path/'new';root.mkdir()
    assert ae.relative_path(root,r'C:\old\dataset\images\train\x.jpg',r'C:\old\dataset')==root/'images/train/x.jpg'
    for value in ['../x.jpg','C:/different/x.jpg','C:relative.jpg','/outside.jpg']:
        with pytest.raises(ValueError):ae.relative_path(root,value,'C:/old/dataset')


def test_missing_original_is_unknown_not_a_similar_filename(tmp_path):
    audit,root=make_audit(tmp_path)
    p=root/'images/train/crop-a.jpg';p.rename(root/'images/train/crop-aa.jpg')
    # Fresh current audit records the missing source; no historical source is repaired.
    audit['datasets'][str(root)]=audit_dataset(root,role='char',snapshot={})
    v=ae.build_pairs(audit);r=v['pairs'][0]
    assert r['status']=='UNKNOWN' and 'MISSING_SOURCE_IMAGE' in r['reasons'] and r['files']['source_image']['sha256'] is None


def test_image_recompression_after_audit_and_after_pairing_is_rejected(tmp_path):
    audit,root=make_audit(tmp_path);v=ae.build_pairs(audit);p=root/'images/train/crop-a.jpg'
    with Image.open(p) as image:copy=image.copy()
    copy.save(p,quality=72);copy.close()
    with pytest.raises(ValueError,match='SOURCE_SHA_CHANGED'):ae.build_pairs(audit)
    with pytest.raises(ValueError,match='IMAGE_SHA_CHANGED'):ae.load_pair_images(v['pairs'][0],v['datasets'][0])


def test_synthetic_validation_leak_is_visible(tmp_path):
    audit,root=make_audit(tmp_path,outside_train=True);v=ae.build_pairs(audit)
    r=v['pairs'][1];assert r['split']=='val' and r['status']=='UNKNOWN' and 'SYNTHETIC_OUTSIDE_TRAIN' in r['reasons']
    assert next(r for r in v['datasets'][0]['summary'] if r['split']=='val' and r['kind']=='synthetic')['files']==1


def test_label_coordinate_uncertainty_disables_overlay(tmp_path):
    p=tmp_path/'labels.txt';p.write_text('0 0.5 0.5 0.5 0.5\n')
    shapes,status=ae.label_shapes(str(p),ae.file_sha(p),dict(nc=2,names=['A','B']),[180,55],6)
    assert not shapes and status=='UNKNOWN_EXIF_LABEL_COORDINATES'
    p.write_text('0 2 0.5 0.5 0.5\n')
    assert ae.label_shapes(str(p),ae.file_sha(p),dict(nc=2),[180,55],1)[1]=='UNKNOWN_LABEL_GEOMETRY'


def test_export_real_files_hashes_reopen_and_source_unchanged(tmp_path):
    audit,root=make_audit(tmp_path);v=ae.build_pairs(audit);before={str(p):ae.file_sha(p) for p in root.rglob('*') if p.is_file()}
    result=ae.export_evidence(v,tmp_path/'exports');loaded=ae.verify_export(result)
    assert loaded['datasets'][0]['dataset_id']==v['datasets'][0]['dataset_id']
    assert len(list((result/'figures').glob('*.png')))==2
    assert before=={str(p):ae.file_sha(p) for p in root.rglob('*') if p.is_file()}
    assert 'NOT_AVAILABLE' in (result/'model_comparison.csv').read_text(encoding='utf-8-sig')
    with pytest.raises(ValueError,match='EXPORT_INSIDE_SOURCE'):ae.export_evidence(v,root/'export')
    (result/'summary.csv').write_text('changed')
    with pytest.raises(ValueError,match='EXPORT_SHA_CHANGED'):ae.verify_export(result)


def test_cancelled_export_is_never_published(tmp_path):
    audit,root=make_audit(tmp_path);v=ae.build_pairs(audit);event=threading.Event()
    with pytest.raises(InterruptedError):ae.export_evidence(v,tmp_path/'exports',cancel=event,progress=lambda _:event.set())
    folders=list((tmp_path/'exports').iterdir());assert len(folders)==1 and folders[0].suffix=='.partial'
    assert json.loads((folders[0]/'INCOMPLETE.json').read_text())['status']=='CANCELLED'


def test_cancellation_after_hash_manifest_is_still_incomplete(tmp_path,monkeypatch):
    audit,root=make_audit(tmp_path);v=ae.build_pairs(audit);event=threading.Event();write=ae._write_csv
    def interrupt(path,rows):
        write(path,rows)
        if path.name=='manifest_sha256.csv':event.set()
    monkeypatch.setattr(ae,'_write_csv',interrupt)
    with pytest.raises(InterruptedError):ae.export_evidence(v,tmp_path/'exports',cancel=event)
    partial=next((tmp_path/'exports').iterdir());assert (partial/'manifest_sha256.csv').is_file()
    with pytest.raises(ValueError,match='INCOMPLETE_EXPORT'):ae.verify_export(partial)


def test_added_file_cannot_hide_outside_export_manifest(tmp_path):
    audit,root=make_audit(tmp_path);v=ae.build_pairs(audit);p=ae.export_evidence(v,tmp_path/'exports')
    (p/'unregistered.txt').write_text('not sealed')
    with pytest.raises(ValueError,match='EXPORT_FILE_INVENTORY_CHANGED'):ae.verify_export(p)
