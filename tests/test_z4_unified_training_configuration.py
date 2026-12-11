"""Shared PZ2 controls reach the native training boundary, without optimizing a model."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from auto_annotation_tool.gui import z4_fine_tune_protocol as advanced
from auto_annotation_tool.gui import z4_training_runtime as runtime
from auto_annotation_tool.gui import z4_mz_experiment as experiment, z4_training_metrics as metrics
from auto_annotation_tool.training.mz_experiment_runtime import SYNTHETIC_PAIR_SCHEMA
from auto_annotation_tool.training.training_history import TrainingHistory
from auto_annotation_tool.training.trainer import YOLOPoseTrainer
from test_z4_mz_experiment_gui import host, pump, activate
from test_mz_shared_preflight import frozen
from test_z4_async_training_preflight import _Var


def set_advanced(value, *, adaptive=False):
    settings = dict(advanced.DEFAULTS, memory_policy=advanced.POLICY_ADAPTIVE if adaptive else advanced.POLICY_FIXED,
                    amp=False, mosaic=.25, cache=True, workers=2, seed=17, optimizer='SGD', plots=False)
    for key, setting in settings.items():
        setattr(value, f'ft_{key}_var', _Var(setting))


def test_ordinary_start_forwards_explicit_advanced_controls(host):
    value, _, _ = host
    set_advanced(value)
    runtime._start_training(value)
    pump(value)
    request = value.trainer.requests[0]
    assert not request.get('strict_experiment')
    assert not request.get('lineage_mode')
    assert not request.get('resume')
    requested = request['training_protocol']
    assert requested['batch'] == request['batch_size'] == 12
    assert requested['epochs'] == request['epochs'] == 17
    assert requested['optimizer'] == 'SGD' and requested['seed'] == 17
    assert requested['workers'] == 2 and requested['cache'] is True
    assert requested['amp'] is False and requested['plots'] is False
    assert requested['mosaic'] == .25 and requested['ram_safe_enabled'] is False


def test_enabled_experiment_without_protocol_never_starts_ordinary_training(host, monkeypatch):
    value, _, _ = host
    info = Mock()
    monkeypatch.setattr(runtime.messagebox, 'showinfo', info)
    value.mz_mode_var.set(True)
    runtime._start_training(value)
    assert value.trainer.calls == 0
    assert info.called


def test_mt_pair_routes_pose_and_restores_advanced_and_parent_context(host):
    """UI routing only; actual pair integrity is exercised by native preflight tests."""
    from copy import deepcopy
    from pathlib import Path
    value, original, repo = host
    set_advanced(value)
    value._step4_fine_tune_parent_run_id = 'normal_parent'
    value._step4_fine_tune_parent_model_path = 'normal_weights.pt'
    value._step4_fine_tune_parent_history_dir = 'normal_history'
    before = experiment._capture_state(value)
    protocol = deepcopy(original)
    protocol.update(schema=SYNTHETIC_PAIR_SCHEMA, task_target='plate', budget={'mode':'epochs','limit':100},
                    datasets={'A':deepcopy(protocol['dataset']), 'B':deepcopy(protocol['dataset'])},
                    models={'A':deepcopy(protocol['models']['MZ-n']), 'B':deepcopy(protocol['models']['MZ-n'])})
    yaml = Path(protocol['datasets']['A']['path'])/'data.yaml'
    yaml.write_text(yaml.read_text('utf-8')+'\nkpt_shape: [4, 3]\n', 'utf-8')
    value._infer_dataset_target = lambda path: 'plate'
    import json
    path=repo/'pair.json';path.write_text(json.dumps(protocol), 'utf-8')
    value.mz_variant_var.set('A');experiment.load_protocol(value,path);pump(value)
    assert experiment.is_active(value), value.errors.call_args_list
    assert value._get_selected_training_target() == 'plate'
    assert value.ft_workers_var.get() == protocol['training']['workers']
    runtime._start_training(value)
    pump(value)
    request = value.trainer.requests[0]
    assert request['training_target'] == 'plate'
    assert request['strict_experiment'] and request['training_protocol'] == protocol['training']
    experiment.disable_mode(value)
    assert not value.mz_mode_var.get()
    assert experiment._capture_state(value)['variables'] == before['variables']
    assert value._step4_fine_tune_parent_run_id == 'normal_parent'
    assert value._step4_fine_tune_parent_model_path == 'normal_weights.pt'


def test_protocol_field_updates_do_not_discard_normal_finetune_parent():
    value = SimpleNamespace(_mz_applying_protocol=True, _step4_fine_tune_parent_run_id='normal_parent')
    with patch.object(metrics, '_resolve_step4_fine_tune_parent_run') as resolve:
        metrics._sync_step4_fine_tune_parent_selection(value)
    resolve.assert_not_called()
    assert value._step4_fine_tune_parent_run_id == 'normal_parent'


@pytest.mark.parametrize('target', ['plate', 'char'])
@pytest.mark.parametrize('lineage', ['', 'fine_tune'])
def test_native_loop_honors_shared_fixed_controls(tmp_path, target, lineage):
    value = SimpleNamespace()
    set_advanced(value)
    requested = advanced.request_protocol(value, fine_tune=bool(lineage))
    history = TrainingHistory(tmp_path)
    trial = history.create_run('scope_test', training_target=target, lineage_mode=lineage,
                               training_protocol_requested=requested)
    trainer = YOLOPoseTrainer(history)
    trainer.current_run = trial
    trainer._get_dataset_runtime_profile = Mock(return_value={'is_pose': target == 'plate', 'train_images': 10})
    trainer._apply_ultralytics_runtime_safety_overrides = Mock()
    trainer._reset_runtime_state = Mock()
    model = Mock()
    model.return_value.train.side_effect = RuntimeError('Acceptance boundary: optimization not started')
    with patch('auto_annotation_tool.training.trainer.get_yolo_class', return_value=model), \
         patch('auto_annotation_tool.training.trainer._patch_ultralytics_save_model_closed_file_bug'), \
         patch('auto_annotation_tool.training.trainer.sample_system_memory', return_value={'ram_percent': 40, 'ram_available_mib': 6000}):
        trainer._training_loop('local_model.pt', 'dataset', 19, 3, 512, 'cpu', .004, None)
    model.return_value.train.assert_called_once()
    args = model.return_value.train.call_args.kwargs
    expected = dict(epochs=19, batch=3, imgsz=512, lr0=.004, device='cpu',
                    optimizer='SGD', seed=17, amp=False, mosaic=.25, cache=True, workers=2, plots=False)
    assert {key: args[key] for key in expected} == expected
    actual = history.get_run(trial.id).training_protocol_snapshot['actual']
    assert {key: actual[key] for key in expected} == expected
    assert actual['memory_policy'] == 'fixed' and not actual['ram_safe_applied']
    if target == 'char':
        assert args['fliplr'] == args['flipud'] == 0


def test_adaptive_actual_values_are_recorded_and_presented(tmp_path):
    value = SimpleNamespace()
    set_advanced(value, adaptive=True)
    history = TrainingHistory(tmp_path)
    trial = history.create_run('ram_scope', training_target='char',
                               training_protocol_requested=advanced.request_protocol(value))
    trainer = YOLOPoseTrainer(history)
    trainer.current_run = trial
    trainer._get_dataset_runtime_profile = Mock(return_value={'is_pose': False, 'train_images': 10})
    trainer._apply_ultralytics_runtime_safety_overrides = Mock()
    trainer._reset_runtime_state = Mock()
    model = Mock()
    model.return_value.train.side_effect = RuntimeError('Acceptance boundary: optimization not started')
    with patch('auto_annotation_tool.training.trainer.get_yolo_class', return_value=model), \
         patch('auto_annotation_tool.training.trainer._patch_ultralytics_save_model_closed_file_bug'), \
         patch('auto_annotation_tool.training.trainer.sample_system_memory', return_value={'ram_percent': 99, 'ram_available_mib': 200}):
        trainer._training_loop('local_model.pt', 'dataset', 19, 10, 640, 'cpu', .004, None)
    actual = history.get_run(trial.id).training_protocol_snapshot['actual']
    assert actual['batch'] == 2 and actual['imgsz'] == 512
    assert actual['lr0'] == .004 and actual['ram_safe_applied']
    assert actual['workers'] == 0 and not actual['cache']
    fold = Mock()
    label = Mock()
    host = SimpleNamespace(trainer=trainer, training_monitor=fold, training_effective_label=label)
    advanced.refresh_monitor(host)
    shown = label.configure.call_args.kwargs['text']
    assert 'batch=2' in shown and 'imgsz=512' in shown and 'lr0=0.004' in shown
