"""Focused transport/queue safety; actual MT/MZ acceptance lives in scripts/."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

from alpr_worker.common import atomic_json, digest, inside, relative_name, sha256
from alpr_worker.storage import Store
from alpr_worker.contract import build, validate, validate_dataset_configuration


def tiny_job(tmp_path):
    raw = b"technical image"
    sha = hashlib.sha256(raw).hexdigest()
    files = [dict(path="images/train/a.png", sha256=sha, size=len(raw)),
             dict(path="data.yaml", sha256="1"*64, size=10)]
    source = dict(path="images/train/a.png", sha256=sha, source_sha256=sha, ancestry=[sha], split="train")
    dataset = dict(files=files, sources=[source], protection=dict(status="checked", unresolved_sources=0, blocked_transfer=[]))
    dataset["sha256"] = digest(dataset)
    run = dict(id="technical_001", name="technical", training_target="plate", epochs=1,batch_size=2,img_size=256,device="cpu",lr0=.001)
    native = {k: run[k] for k in ("epochs","batch_size","img_size","device","lr0")}
    return build(run, native, dataset, dict(sha256="2"*64,size=100,name="trusted.pt"))


def resign(job):
    job["dataset"]["sha256"] = digest({k:v for k,v in job["dataset"].items() if k != "sha256"})
    job["contract_sha256"] = digest({k:v for k,v in job.items() if k != "contract_sha256"})


def test_source_ancestry_cannot_be_removed_or_sent_as_protected(tmp_path):
    job = tiny_job(tmp_path); validate(job)
    job["dataset"]["protection"]["blocked_transfer"] = [job["dataset"]["sources"][0]["source_sha256"]]
    resign(job)
    with pytest.raises(ValueError, match="Chroniony"):
        validate(job)
    job["dataset"]["sources"] = []; resign(job)
    with pytest.raises(ValueError, match="pochodzenia"):
        validate(job)


@pytest.mark.parametrize("name", ["../escape", "C:/outside", "\\\\server\\file", "/absolute", "CON.txt", "foo./x", "x:y"])
def test_managed_paths_only(name):
    with pytest.raises(ValueError):
        relative_name(name)


def test_immutable_contract_rejects_parameter_change(tmp_path):
    job = tiny_job(tmp_path)
    job["parameters"]["epochs"] = 2
    with pytest.raises(ValueError, match="zmieniła"):
        validate(job)


def test_restartable_upload_hash_integrity_and_reuse(tmp_path):
    store = Store(tmp_path)
    data = b"independent bytes" * 100
    h = hashlib.sha256(data).hexdigest()
    store.upload(h, len(data), 0, data[:20])
    store = Store(tmp_path)
    assert store.availability({h:len(data)})[0]["offset"] == 20
    store.upload(h,len(data),20,data[20:])
    assert store.path(h).read_bytes() == data
    assert store.availability({h:len(data)})[0]["present"]
    with pytest.raises(ValueError, match="SHA"):
        store.upload("f"*64,3,0,b"bad")


def test_dataset_snapshot_independent_of_existing_sources(tmp_path):
    original = tmp_path / "existing.png"; original.write_bytes(b"not modified")
    store = Store(tmp_path / "worker")
    row = store.register(original, external=True)
    manifest = dict(sha256="a"*64, files=[dict(row,path="images/train/a.png")])
    snapshot = store.materialize(manifest) / "images/train/a.png"
    assert snapshot.read_bytes() == original.read_bytes()
    assert not snapshot.samefile(original)
    assert snapshot.stat().st_nlink == 1
    original.write_bytes(b"changed original")
    assert store.materialize(manifest) == snapshot.parents[2]
    assert snapshot.read_bytes() == b"not modified"


def test_yaml_cannot_download_or_escape(tmp_path):
    job = tiny_job(tmp_path)
    (tmp_path / "data.yaml").write_text("train: images/train\nval: images/val\nnames: [plate]\nkpt_shape: [4,3]\ndownload: print('bad')\n")
    with pytest.raises(ValueError, match="nieobsługiwane pola"):
        validate_dataset_configuration(tmp_path, job)


def test_idle_import_does_not_load_gui_or_torch():
    import subprocess
    code = "import alpr_worker.service,sys; assert 'torch' not in sys.modules; assert 'tkinter' not in sys.modules"
    subprocess.run([sys.executable,"-c",code],check=True)


def test_queue_idempotency_cancel_and_restart(tmp_path):
    from alpr_worker.service import Worker
    atomic_json(tmp_path / "config.json",dict(name="test",worker_id="test",host="127.0.0.1",port=8765))
    worker = Worker(tmp_path)
    atomic_json(tmp_path/'clients.json',{'token_hash':dict(id='client',name='technical')})
    atomic_json(tmp_path/'sharing.json',dict(enabled=True,devices=['cpu'],kinds=['train_pose','train_detect']))
    worker.capabilities=lambda:dict(gpus=[])
    worker.check = lambda job: dict(missing_bytes=0,resources=[])
    job = tiny_job(tmp_path)
    first = worker.submit(job,"client")
    assert worker.submit(job,"client") == first
    assert len(worker.states()) == 1
    with pytest.raises(ValueError):
        worker.submit(job,"other-client")
    worker.cancel(job["job_id"],"client")
    restored = Worker(tmp_path)
    assert restored.states()[0]["status"] == "cancelled"
    assert restored.states()[0]["received"] is False


def test_untrusted_weights_and_incomplete_source_rejected(tmp_path):
    from alpr_worker.service import Worker
    atomic_json(tmp_path / "config.json",dict(name="test",worker_id="test",host="127.0.0.1",port=8765))
    worker = Worker(tmp_path); job = tiny_job(tmp_path)
    worker.capabilities = lambda: dict(runtime=job["requirements"]["runtime"],versions=job["requirements"]["versions"])
    with pytest.raises(ValueError, match="zaufane"):
        worker.check(job)


def test_lost_process_not_reported_running(tmp_path):
    from alpr_worker.service import Worker
    atomic_json(tmp_path / "config.json",dict(name="test",worker_id="test",host="127.0.0.1",port=8765))
    directory = tmp_path / "jobs/lost"
    atomic_json(directory / "state.json",dict(job_id="lost",run_id="lost",status="running",created=1,started=1,contract_sha256="a"*64,owner="client"))
    atomic_json(directory / "process.json",dict(pid=99999999,created=0))
    worker=Worker(tmp_path); worker.tick()
    state=worker.states()[0]
    assert state["status"] == "interrupted"
    assert "bez potwierdzenia" in state["error"]


def test_native_ancestry_reservation_blocks_crop_and_synthetic(tmp_path):
    from alpr_worker.prepare import prepare_dataset
    from auto_annotation_tool.registry.source_purpose import SourcePurposeStore
    from scripts.accept_compute_worker import make_dataset
    dataset=tmp_path/'dataset';make_dataset(dataset,'char')
    manifest_path=dataset/'metadata_manifest.json'
    metadata=json.loads(manifest_path.read_text('utf-8'))
    ancestor='a'*64
    metadata['items'][0]['source_image_sha256']=ancestor
    manifest_path.write_text(json.dumps(metadata),encoding='utf-8')
    policy=SourcePurposeStore(tmp_path/'Workspace');policy.reserve([ancestor],track='technical_reservation')
    with pytest.raises(ValueError,match='chronion|testow'):
        prepare_dataset(dataset,tmp_path/'prepared',target='char',workspace=tmp_path/'Workspace')
    # The same control follows a synthetic's parent reference through the native resolver.
    metadata['items'][1].pop('source_image_sha256',None)
    metadata['items'][0]['source_image_sha256']=ancestor
    manifest_path.write_text(json.dumps(metadata),encoding='utf-8')
    atomic_json(dataset/'augmentation_manifest.json',dict(generated_files=[dict(image=metadata['items'][1]['image_path'],source_image=metadata['items'][0]['image_path'])]))
    with pytest.raises(ValueError,match='chronion|testow'):
        prepare_dataset(dataset,tmp_path/'prepared',target='char',workspace=tmp_path/'Workspace')


def test_history_receipt_does_not_overwrite_another_runtime(tmp_path):
    from auto_annotation_tool.training.training_history import TrainingHistory
    first=TrainingHistory(tmp_path,reconcile_on_load=False)
    run=first.create_run('local',training_target='plate')
    second=TrainingHistory(tmp_path,reconcile_on_load=False)
    remote=second.create_run('remote',training_target='char',execution=dict(mode='remote',job_id='remote'))
    first.update_run(run.id,current_epoch=2,status='running')
    second.update_run(remote.id,current_epoch=1,status='completed')
    result=TrainingHistory(tmp_path,reconcile_on_load=False)
    assert result.get_run(run.id).current_epoch==2
    assert result.get_run(remote.id).status=='completed'
    assert result.get_run(run.id).status=='running'


def test_remote_shutdown_detaches_without_stop(tmp_path):
    from unittest.mock import Mock
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    from auto_annotation_tool.training.training_history import TrainingHistory
    trainer=YOLOPoseTrainer(TrainingHistory(tmp_path,reconcile_on_load=False))
    remote=Mock();trainer._remote_execution=remote;trainer.is_training=True
    trainer.shutdown()
    remote.detach.assert_called_once();remote.control.assert_not_called()


def test_native_local_data_without_transport_provenance_remains_supported(tmp_path):
    from alpr_worker.prepare import prepare_dataset
    from scripts.accept_compute_worker import make_dataset
    dataset=tmp_path/'dataset';make_dataset(dataset,'char')
    (dataset/'metadata_manifest.json').unlink()
    manifest,_=prepare_dataset(dataset,tmp_path/'local_receipt',target='char',workspace=tmp_path/'Workspace',transfer=False)
    assert manifest['protection']['status']=='native_local_validation'
    with pytest.raises(ValueError,match='pochodzenia'):
        prepare_dataset(dataset,tmp_path/'remote_receipt',target='char',workspace=tmp_path/'Workspace')


def test_native_model_publication_uses_frozen_destination_and_class_catalog(tmp_path):
    from auto_annotation_tool.training.training_history import TrainingHistory
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    history=TrainingHistory(tmp_path/'history',reconcile_on_load=False)
    run=history.create_run('publication_fixture',training_target='char',base_model='yolo26n.pt')
    weight=Path(run.output_dir)/'best.pt';weight.write_bytes(b'unit fixture, not a trained model')
    history.update_run(run.id,status='completed',best_weights=str(weight),best_map50=.5)
    trainer=YOLOPoseTrainer(history)
    first=trainer.register_completed_model(run,models_dir=tmp_path/'frozen_models',dataset_config={'names':['A','B'],'nc':2})
    second=trainer.register_completed_model(run,models_dir=tmp_path/'frozen_models',dataset_config={'names':['A','B'],'nc':2})
    assert first==second and sha256(first)==sha256(weight)
    assert len(list((tmp_path/'frozen_models').rglob('*.pt')))==1
    assert len(history.get_all_runs())==1


def test_remote_history_is_not_declared_orphaned(tmp_path):
    from auto_annotation_tool.training.training_history import TrainingHistory
    history=TrainingHistory(tmp_path,reconcile_on_load=False)
    run=history.create_run('remote_running',execution={'mode':'remote','job_id':'job'})
    history.update_run(run.id,status='running',created_at='2020-01-01T00:00:00')
    restored=TrainingHistory(tmp_path)
    assert restored.get_run(run.id).status=='running'


def test_native_val_reservation_is_not_a_blanket_transfer_ban(tmp_path):
    from alpr_worker.prepare import prepare_dataset
    from auto_annotation_tool.registry.source_purpose import SourcePurposeStore
    from scripts.accept_compute_worker import make_dataset
    dataset=tmp_path/'dataset';make_dataset(dataset,'plate')
    metadata=json.loads((dataset/'metadata_manifest.json').read_text('utf-8'))
    val=next(r for r in metadata['items'] if r['split']=='val')
    policy=SourcePurposeStore(tmp_path/'Workspace')
    policy.reserve([val['source_image_sha256']],track='PROJECT_SPLIT_TEST_val',exclude_val=False)
    manifest,_=prepare_dataset(dataset,tmp_path/'prepared',target='plate',workspace=tmp_path/'Workspace')
    assert val['source_image_sha256'] in manifest['protection']['blocked_train']
    assert val['source_image_sha256'] not in manifest['protection']['blocked_transfer']
    policy.reserve([val['source_image_sha256']],track='FINAL500',exclude_val=False)
    with pytest.raises(ValueError,match='chronion|zarezerwow'):
        prepare_dataset(dataset,tmp_path/'prepared',target='plate',workspace=tmp_path/'Workspace')


def test_augmentation_dependency_mismatch_is_rejected_before_launch(tmp_path):
    from alpr_worker.contract import compatibility
    job=tiny_job(tmp_path)
    actual=copy.deepcopy(job['requirements'])
    actual['versions']['albumentations']='missing'
    actual['versions']['albucore']='missing'
    differences=compatibility(job['requirements'],actual)
    assert any('albumentations' in x for x in differences)
    assert any('albucore' in x for x in differences)


def test_child_creates_private_library_directories_before_loading_runtime(tmp_path):
    import subprocess
    directory=tmp_path/'job';directory.mkdir()
    atomic_json(directory/'contract.json',{})
    completed=subprocess.run([sys.executable,'-m','alpr_worker.runner',str(directory)],capture_output=True,timeout=20)
    assert completed.returncode==1
    for relative in ('settings/ultralytics/Ultralytics','settings/matplotlib','settings/torch','workspace','tmp'):
        assert (directory/relative).is_dir()
    assert (directory/'exit.json').is_file()


def test_retry_replaces_current_run_pointer_but_late_old_result_does_not(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import auto_annotation_tool.campaign_manager as campaign
    from auto_annotation_tool.registry.az_registry import project_id_from_folder_name
    from alpr_worker.integration import register_project
    root=tmp_path/'PROJECT_TEST';root.mkdir()
    stored={}
    def merge(**kwargs):
        for key,value in kwargs['updates'].items():
            if key=='compute_training_runs':stored.setdefault(key,{}).update(value)
            else:stored[key]=value
    manager=SimpleNamespace(get_project_root_dir=lambda _:root,
        get_iteration_state=lambda **_:stored,upsert_iteration_state=merge,
        upsert_iteration_artifact_bundle=lambda **_:None)
    monkeypatch.setattr(campaign,'CAMPAIGN',manager)
    context=dict(project_name='project',project_root=str(root.resolve()),project_id=project_id_from_folder_name(root.name),iteration=1)
    base=dict(training_target='plate',status='pending',dataset_path=str(tmp_path/'data'),
        output_dir=str(root/'5_training_runs/x'),epochs=1,execution=dict(mode='remote',context=context))
    old=dict(base,id='old',created_at='2026-12-09T12:00:00')
    new=dict(base,id='new',created_at='2026-12-09T12:01:00')
    register_project(old);register_project(new)
    assert stored['step4_training']['run_id']=='new'
    register_project(dict(old,status='failed'))
    assert stored['step4_training']['run_id']=='new'
    assert stored['compute_training_runs']['old']['status']=='failed'


@pytest.mark.parametrize('target', ['plate', 'char'])
@pytest.mark.parametrize('mode', ['local', 'remote', 'worker'])
def test_model_publication_preserves_local_activation_and_remote_ownership(tmp_path, monkeypatch, target, mode):
    from types import SimpleNamespace
    import auto_annotation_tool.campaign_manager as campaign
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    source = tmp_path / 'best.pt'
    source.write_bytes(b'isolated publication fixture; no model inference')
    original_sha = sha256(source)
    activated = []
    model_root = tmp_path / 'models'
    manager = SimpleNamespace(
        get_dir=lambda key: model_root,
        get_active_project_name=lambda: 'original_project',
        set_global_model=lambda role, path: activated.append((role, path)),
        get_current_step=lambda: 4,
    )
    monkeypatch.setattr(campaign, 'CAMPAIGN', manager)
    run = SimpleNamespace(id='publication_check', status='completed', best_weights=str(source),
        training_target=target, best_map50=.5, dataset_path=str(tmp_path), name='technical',
        base_model='yolo26n-pose.pt' if target == 'plate' else 'yolo26n.pt', execution={'mode': mode})
    trainer = object.__new__(YOLOPoseTrainer)
    trainer.history = SimpleNamespace(get_run=lambda _: run)
    trainer.model = None
    published = trainer.register_completed_model(run,
        models_dir=model_root if mode == 'remote' else None,
        dataset_config={'names': ['plate'] if target == 'plate' else ['A', 'B']},
        activate=mode != 'remote')
    assert sha256(source) == original_sha
    if mode == 'worker':
        assert published is None and not model_root.exists() and not activated
    else:
        assert sha256(published) == original_sha
        assert published.with_name(published.name + '.metadata.json').is_file()
        assert activated == ([(target, str(published))] if mode == 'local' else [])
