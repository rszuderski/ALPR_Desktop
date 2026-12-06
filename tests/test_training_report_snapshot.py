import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from auto_annotation_tool.training.training_report import TrainingReportGenerator as Reports
from auto_annotation_tool.training.training_history import TrainingHistory


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_run(tmp_path):
    history = TrainingHistory(tmp_path / 'history', reconcile_on_load=False)
    run = history.create_run('TEST FIXTURE <script>bad</script>', epochs=1, training_target='char')
    directory = Path(run.output_dir)
    (directory / 'train').mkdir(parents=True, exist_ok=True)
    (directory / 'train/args.yaml').write_text('optimizer: SGD\nlr0: 0.001\naugmentations: []\nfliplr: 0\ncustom_saved_field: yes\n', 'utf-8')
    history.update_run(run.id, status='completed', finished_at='2026-12-04T20:00:00',
        training_protocol_requested={'lr0': .001, 'fliplr': 0, 'online_augmentation': {'profile': 'Neutralny ALPR'}},
        training_protocol_snapshot={'resolved_arguments_full': {'save_period': 10, 'fliplr': 0},
            'trainer_arguments_full': {'optimizer': 'SGD', 'custom_saved_field': True},
            'augmentation_runtime': {'optimizer': {'type': 'SGD', 'groups': [{'lr': .001}]},
                'pipelines': {'train': {'transforms': [{'name': 'RandomFlip', 'p': 0, 'random_active': False}]}}}},
        training_budget_snapshot={'optimizer_steps': 1, 'batches': 4, 'finalized': True})
    return history, history.get_run(run.id)


def test_full_report_is_portable_and_preserves_every_saved_field(tmp_path):
    history, run = sample_run(tmp_path)
    report = Reports.openable_report(run.to_dict(), tmp_path/'exports')
    html = report.read_text('utf-8')
    embedded = json.loads(re.search(r'<script id="alpr-training-report-data" type="application/json">(.*?)</script>', html, re.S).group(1))
    assert embedded['run']['training_protocol_snapshot'] == run.training_protocol_snapshot
    assert embedded['sources']['args_yaml']['data']['custom_saved_field'] is True
    assert embedded['sources']['args_yaml']['sha256'] == sha(Path(run.output_dir)/'train/args.yaml')
    assert 'Wyłączona / deterministyczna' in html and 'optimizer_steps' in html
    assert '<script>bad</script>' not in html and '&lt;script&gt;bad&lt;/script&gt;' in html
    copy = Reports.save_copy(report, tmp_path/'portable/report.html')
    assert sha(copy) == sha(report)


def test_restart_and_current_form_cannot_change_report(tmp_path):
    history, run = sample_run(tmp_path)
    original = Reports.openable_report(run.to_dict(), tmp_path/'exports')
    original_sha = sha(original)
    loaded = TrainingHistory(history.history_dir, reconcile_on_load=False).get_run(run.id)
    # Current form intentionally disagrees with all historical parameters.
    from auto_annotation_tool.gui import z4_training_runtime as runtime
    host = SimpleNamespace(_run_details_current_run=loaded,
        epochs_var=1000, lr0_var=9, ft_mosaic_var=1, _open_path=Mock())
    from unittest.mock import patch
    with patch.object(runtime.CONFIG, 'WORKSPACE_DIR', tmp_path):
        path = runtime._training_details_report(host)
    assert sha(path) == original_sha
    regenerated = Reports.generate_html(loaded.to_dict(), tmp_path/'new_process.html', Path(run.output_dir)/'train')
    assert sha(regenerated) == original_sha
    assert sha(original) == original_sha


def test_legacy_report_and_history_remain_unchanged(tmp_path):
    history, run = sample_run(tmp_path)
    old = Path(run.output_dir)/'training_report.html'
    old.write_text('<html>Raport historyczny</html>', 'utf-8')
    history.update_run(run.id, report_html=str(old), training_protocol_snapshot={}, training_protocol_requested={}, training_budget_snapshot={})
    run = history.get_run(run.id)
    before = {p:sha(p) for p in (old, history.history_dir/'training_history.json')}
    report = Reports.openable_report(run.to_dict(), tmp_path/'exports')
    assert report != old
    assert 'N/D — nie zapisano rzeczywiście zbudowanych transformacji' in report.read_text('utf-8')
    assert {p:sha(p) for p in before} == before
    assert 'optimizer_steps' not in report.read_text('utf-8')


def test_saved_full_report_is_opened_and_copied_without_regeneration(tmp_path):
    history, run = sample_run(tmp_path)
    report = Reports.generate_html(run.to_dict(), Path(run.output_dir)/'training_report.html', Path(run.output_dir)/'train')
    history.update_run(run.id, report_html=str(report))
    before = sha(report)
    # Later loss of a source file does not silently rewrite an existing report.
    (Path(run.output_dir)/'train/args.yaml').unlink()
    loaded = TrainingHistory(history.history_dir, reconcile_on_load=False).get_run(run.id)
    assert Reports.openable_report(loaded.to_dict(), tmp_path/'exports') == report
    assert sha(report) == before


def test_full_arguments_survive_runtime_capture_and_history_reload(tmp_path):
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    history, run = sample_run(tmp_path)
    trainer = YOLOPoseTrainer(history)
    trainer._capture_training_protocol(run, {'save_period': 10, 'lr0': .001, 'extra_resolved': [1,2]}, source='model_train_arguments')
    trainer._capture_training_protocol(run, {'optimizer': 'SGD', 'extra_runtime': {'k': 3}}, source='ultralytics_pretrain_runtime')
    actual = TrainingHistory(history.history_dir, reconcile_on_load=False).get_run(run.id).training_protocol_snapshot
    assert actual['resolved_arguments_full']['extra_resolved'] == [1,2]
    assert actual['trainer_arguments_full']['extra_runtime'] == {'k': 3}
    trainer.shutdown()


def test_empty_output_path_does_not_read_current_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path/'train').mkdir()
    (tmp_path/'train/args.yaml').write_text('wrong_run: true', 'utf-8')
    payload = Reports.report_payload({'id':'empty','output_dir':''})
    assert not payload['sources']['args_yaml']['available']


def test_comparison_retains_zero_false_unknown_and_recorded_null(tmp_path):
    _, run = sample_run(tmp_path)
    run.training_protocol_requested.update(batch=10, amp=False, augmentations=[])
    run.training_protocol_snapshot['resolved_arguments_full'].update(batch=2, amp=False)
    run.training_protocol_snapshot['trainer_arguments_full'].update(batch=2, amp=False, freeze=None)
    run.training_protocol_snapshot.update(differences={'batch':{'requested':10,'actual':2}}, deviation_reason='RAM-safe')
    rows = {r['parameter']:r for r in Reports.parameter_rows(Reports.report_payload(run.to_dict()))}
    assert [rows['batch'][k] for k in ('requested','resolved','actual')] == [10,2,2]
    assert rows['batch']['notes'] == ['RAM-safe']
    assert rows['amp']['actual'] is False and rows['fliplr']['requested'] == 0
    assert rows['freeze']['actual'] is None and rows['freeze']['available']['actual']
    assert not rows['hsv_h']['available']['actual']


@pytest.mark.parametrize('status', ['blocked','failed','cancelled','completed'])
def test_status_scope_and_missing_metrics_are_not_promoted(tmp_path, status):
    data = dict(id='FIXTURE_'+status, name='Fixture', status=status, training_target='plate',
        training_protocol_snapshot={'evidence_scope':'TECHNICAL_FIXTURE_NO_TRAINING'},
        training_protocol_requested={'batch':1, 'amp':False})
    report = Reports.generate_html(data, tmp_path/'report.html', tmp_path/'missing')
    text = report.read_text('utf-8')
    assert 'FIKSTURA TECHNICZNA RAPORTOWANIA' in text
    assert status in text and 'N/D — brak zapisu' in text
    assert 'optimizer_steps' not in text and 'best_weights' not in text
    if status == 'blocked':assert 'ZABLOKOWANE PRZED STARTEM' in text


@pytest.mark.parametrize('experiment', ['TECHNICAL_AB_FIXTURE','TECHNICAL_NS_FIXTURE'])
def test_resume_protocol_environment_and_changes_are_not_lost(tmp_path, experiment):
    _, run = sample_run(tmp_path)
    run.strict_experiment=True; run.experiment_id=experiment
    run.training_protocol_snapshot.update(resume_recipe={'warning':'Historyczne odbicia MZ'},
        augmentation_events=[{'epoch':4, 'stage':'first_batch', 'reason':'close_mosaic', 'mosaic':0}],
        execution_environment={'python':'fixture', 'device':'cpu'}, comparable=False,
        failure_reason='Parametry niezgodne z protokołem')
    run.training_protocol_requested['optimizer']='auto'
    run.training_budget_snapshot['previous_segments']=[{'optimizer_steps':3}]
    html=Reports.generate_html(run.to_dict(),tmp_path/'report.html',tmp_path/'missing').read_text('utf-8')
    for value in ['Historyczne odbicia MZ','first_batch','close_mosaic',experiment,'previous_segments',
                  'Parametry niezgodne z protokołem','Wybór automatyczny biblioteki']:
        assert value in html


@pytest.mark.parametrize('exception,status', [(InterruptedError('technical STOP fixture'),'cancelled'),(RuntimeError('technical error fixture'),'failed')])
def test_native_error_and_stop_finalize_the_report(tmp_path, monkeypatch, exception, status):
    from auto_annotation_tool.training import trainer as mod
    history, run=sample_run(tmp_path)
    trainer=mod.YOLOPoseTrainer(history);trainer.current_run=run
    monkeypatch.setattr(trainer,'_reset_runtime_state',lambda:None)
    monkeypatch.setattr(mod,'YOLO_AVAILABLE',True)
    monkeypatch.setattr(mod,'get_yolo_class',Mock(side_effect=exception))
    trainer._training_loop('fixture.pt','fixture_data',1,1,320,'cpu',.001,None)
    saved=TrainingHistory(history.history_dir,reconcile_on_load=False).get_run(run.id)
    assert saved.status==status
    assert Path(saved.report_html).is_file() and status in Path(saved.report_html).read_text('utf-8')
    trainer.shutdown()


def test_report_finalization_keeps_previous_report_revision(tmp_path):
    from auto_annotation_tool.training.trainer import YOLOPoseTrainer
    history,run=sample_run(tmp_path);trainer=YOLOPoseTrainer(history)
    trainer._export_training_report_artifacts(run)
    original=Path(run.output_dir)/'training_report.html';before=original.read_bytes()
    history.update_run(run.id,status='cancelled')
    trainer._export_training_report_artifacts(history.get_run(run.id))
    assert any(p.read_bytes()==before for p in Path(run.output_dir).glob('training_report_*.html'))
    assert original.read_bytes()!=before
    trainer.shutdown()


def test_worker_generates_report_after_final_resource_record(tmp_path, monkeypatch):
    from auto_annotation_tool.training import training_worker as worker
    history,run=sample_run(tmp_path)
    class Monitor:
        def __init__(self,run_dir,**kwargs):
            self.report_path=Path(run_dir)/'resource_report.json';self.samples_path=Path(run_dir)/'resource_samples.jsonl'
        def start(self):pass
        def stop(self):self.report_path.write_text('{"finalized_probe":true}', 'utf-8')
    def stop_fixture(self,*args):
        self.history.update_run(self.current_run.id,status='cancelled')
        self.is_training=False
    monkeypatch.setattr(worker,'TrainingResourceMonitor',Monitor)
    monkeypatch.setattr(worker.YOLOPoseTrainer,'_training_loop',stop_fixture)
    job=tmp_path/'job.json';job.write_text(json.dumps(dict(history_dir=str(history.history_dir),run_id=run.id,
        event_file=str(tmp_path/'events.jsonl'),control_file=str(tmp_path/'control.json'))),'utf-8')
    assert worker.run_job(job)==0
    loaded=TrainingHistory(history.history_dir,reconcile_on_load=False).get_run(run.id)
    html=Path(loaded.report_html).read_text('utf-8')
    payload=json.loads(re.search(r'<script id="alpr-training-report-data" type="application/json">(.*?)</script>',html,re.S).group(1))
    assert payload['sources']['resource_report']['data']['finalized_probe'] is True


def test_offline_composition_is_frozen_without_scanning_and_not_reread(tmp_path):
    source=tmp_path/'dataset';source.mkdir()
    manifest=source/'train_composition.json'
    manifest.write_text(json.dumps({'schema':'alpr.train_composition.v1','policy':'mixed',
        'counts':{'originals_in_train':4,'synthetics_in_train':2,'train':6,'val':2,'test':2}}),'utf-8')
    frozen=Reports.capture_dataset_report_metadata(source)
    assert frozen['train_composition.json']['sha256']==sha(manifest)
    manifest.write_text('{"policy":"synthetic_only"}','utf-8')
    data=dict(id='fixture',name='Fixture',dataset_path=str(source),training_dataset_snapshot={'report_metadata':frozen})
    report=Reports.generate_html(data,tmp_path/'report.html',tmp_path/'none').read_text('utf-8')
    assert 'originals_in_train' in report and 'mixed' in report
    assert 'synthetic_only' not in report
