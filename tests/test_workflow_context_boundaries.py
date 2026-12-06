from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from auto_annotation_tool.campaign_manager import CAMPAIGN
from auto_annotation_tool.workflow_context import resolve_work_context, require_same_context
from auto_annotation_tool.gui import z3_paths, z3_extraction_tab_ui as extraction, z3_shared_ui
from auto_annotation_tool.gui import z2_session_runtime, z2_run_io_runtime, z4_campaign_state
from auto_annotation_tool.gui.app import AutoAnnotationApp


def make_owner(tmp_path):
    value=lambda v:SimpleNamespace(get=lambda:v)
    return SimpleNamespace(app=SimpleNamespace(campaign_free_mode=True),_step3_linear_mode=True,
        _campaign_context_project_name='project-A',_campaign_chars_dir=tmp_path/'A/chars',
        _campaign_datasets_dir=tmp_path/'A/datasets',_get_extract_entry_mode=lambda:'manual',
        _get_extract_workflow_step=lambda:'source',annotation_run_dir_var=value(''),
        xml_path_var=value('free.xml'),images_dir_var=value('free-images'),
        _sync_campaign_step3_artifact_registry=Mock())


def test_stale_active_project_cannot_override_free_mode_or_write(monkeypatch,tmp_path):
    owner=make_owner(tmp_path)
    monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:'project-A')
    monkeypatch.setattr(CAMPAIGN,'get_current_iteration_num',lambda:2)
    writes=Mock();monkeypatch.setattr(CAMPAIGN,'set_step3_extract_state',writes)
    plate_write=Mock();monkeypatch.setattr(CAMPAIGN,'set_last_plate_training_source',plate_write)
    assert AutoAnnotationApp._is_free_mode_session_context(owner.app)
    assert z2_session_runtime._is_free_mode_session_context(owner)
    assert not z3_shared_ui.is_step3_campaign_runtime(owner)
    assert not z3_paths._in_campaign_step3_context(owner)
    assert z3_paths.get_step3_chars_root_dir(owner)!=owner._campaign_chars_dir
    assert z3_paths.get_step3_datasets_root_dir(owner)!=owner._campaign_datasets_dir
    extraction.persist_step3_extract_state(owner)
    extraction.sync_campaign_step3_preview_artifact_registry(owner,tmp_path/'free-result')
    z4_campaign_state._remember_campaign_plate_training_source(owner,tmp_path/'free-dataset')
    assert not z4_campaign_state.get_campaign_step4_finish_state(owner)['ready']
    assert not z2_run_io_runtime._get_campaign_step2_approval_context(owner)['project_active']
    writes.assert_not_called();plate_write.assert_not_called()
    owner._sync_campaign_step3_artifact_registry.assert_not_called()
    assert owner.app.campaign_free_mode is True


def test_open_exit_free_and_resume_use_the_same_boundary(monkeypatch,tmp_path):
    owner=make_owner(tmp_path);state={'project':''}
    monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:state['project'])
    monkeypatch.setattr(CAMPAIGN,'get_current_iteration_num',lambda:2)
    writes=Mock();monkeypatch.setattr(CAMPAIGN,'set_step3_extract_state',writes)
    assert not resolve_work_context(owner).campaign
    state['project']='project-A';owner.app.campaign_free_mode=False
    project=resolve_work_context(owner)
    assert project.campaign and project.project=='project-A' and project.iteration==2
    extraction.persist_step3_extract_state(owner);writes.assert_called_once()
    assert z3_paths.get_step3_chars_root_dir(owner)==owner._campaign_chars_dir
    owner.app.campaign_free_mode=True
    assert not resolve_work_context(owner).campaign
    with pytest.raises(ValueError,match='projekt lub tryb'):
        require_same_context(owner,project)
    extraction.persist_step3_extract_state(owner);assert writes.call_count==1
    state['project']=''
    assert AutoAnnotationApp._is_free_mode_session_context(owner.app)
    state['project']='project-A';owner.app.campaign_free_mode=False
    assert resolve_work_context(owner)==project
    extraction.persist_step3_extract_state(owner);assert writes.call_count==2
    state['project']='project-B'
    with pytest.raises(ValueError):require_same_context(owner,project)


def test_free_z2_source_does_not_fall_back_to_retained_campaign(monkeypatch,tmp_path):
    owner=make_owner(tmp_path);owner.app.tabs={}
    owner._get_annotation_tab=lambda:None
    owner._get_registry_preferred_step3_source_candidate=Mock(side_effect=AssertionError('campaign read'))
    source=Mock(side_effect=AssertionError('campaign read'))
    monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:'project-A')
    monkeypatch.setattr(CAMPAIGN,'get_last_plate_manual_source',source)
    assert extraction.get_preferred_z2_source_candidate(owner) is None
    source.assert_not_called()


def test_free_selection_survives_project_writes_and_session_reopen(monkeypatch,tmp_path):
    from auto_annotation_tool.gui import z3_session_state as session
    owner=make_owner(tmp_path);owner.session_file=tmp_path/'session.json';owner.local_session={}
    monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:'project-A')
    monkeypatch.setattr(CAMPAIGN,'get_current_iteration_num',lambda:1)
    session.save_local_setting(owner,'char_xml_path','free.xml')
    session.save_local_setting(owner,'char_preview_dir','free-plates')
    before=owner.session_file.read_bytes()
    owner.app.campaign_free_mode=False
    session.save_local_setting(owner,'char_xml_path','project-A.xml')
    session.save_local_setting(owner,'char_preview_dir','project-A-plates')
    assert owner.session_file.read_bytes()==before
    owner.app.campaign_free_mode=True
    session.clear_project_bound_session_values(owner)
    assert session.load_local_session(owner)['char_xml_path']=='free.xml'
    assert session.load_local_session(owner)['char_preview_dir']=='free-plates'


def test_gt_pack_mounts_never_write_to_retained_project_in_free_mode(monkeypatch,tmp_path):
    from auto_annotation_tool.gui import z2_gt_pack_runtime as packs, z2_gt_pack_dialog as dialog
    owner=make_owner(tmp_path); project=tmp_path/'project'
    monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:'project-A')
    monkeypatch.setattr(CAMPAIGN,'get_current_iteration_num',lambda:1)
    monkeypatch.setattr(CAMPAIGN,'get_active_project_root_dir',lambda:project)
    session=SimpleNamespace(get=lambda *args:args[-1],set=Mock(),save_session=Mock())
    monkeypatch.setattr(packs,'SESSION',session)
    packs.set_gt_pack_mounts(owner,source_paths=[tmp_path/'source.alprgt'],
        working_path=tmp_path/'free.alprgt',persist=True)
    assert packs._mount_context_key(owner)=='free'
    assert dialog._project_default_working_path(owner) is None
    assert not project.exists()
    session.save_session.assert_called_once()
    owner.app.campaign_free_mode=False
    assert packs._mount_context_key(owner).startswith('project:')
    assert dialog._project_default_working_path(owner)==project/'_campaign_state/ground_truth/current_work.alprgt'


@pytest.mark.parametrize('module_name,function_name',[
    ('z2_annotation_process','_resolve_t06_project_name_from_run_dir'),
    ('z2_preview_workflow','_resolve_t06_project_name_from_run_dir'),
    ('z2_campaign_runtime','_resolve_campaign_project_name_from_run_dir'),
    ('z2_manifest_runtime','_resolve_campaign_project_name_from_run_dir'),
])
def test_historical_owner_is_resolved_from_path_not_current_selection(monkeypatch,tmp_path,module_name,function_name):
    import importlib
    module=importlib.import_module('auto_annotation_tool.gui.'+module_name)
    monkeypatch.setattr(CAMPAIGN,'get_active_project_name',lambda:'project-A')
    monkeypatch.setattr(CAMPAIGN,'state',{'projects':{'project-B':{'folder_name':'B'}}})
    monkeypatch.setattr(module.CONFIG,'DIR_9_PROJECTS',tmp_path/'projects')
    resolve=getattr(module,function_name)
    assert resolve(tmp_path/'free'/'run')==''
    assert resolve(tmp_path/'projects'/'B'/'run')=='project-B'
