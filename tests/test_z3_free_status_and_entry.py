"""Free Z3 must describe selected material and expose its existing entry actions."""
import json
import time
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock,patch,call
from pathlib import Path
import tkinter as tk

import pytest
from auto_annotation_tool.gui import z3_campaign_flow as flow,z3_export_summary as summaries,z3_paths as paths
from auto_annotation_tool.gui import z3_extraction_tab_ui as extraction,z3_cvat_tab_ui as cvat

class Value:
    def __init__(self,value=''):self.value=value
    def get(self):return self.value
    def set(self,value):self.value=value

def make_run(root,name):
    p=root/name;(p/'images').mkdir(parents=True)
    (p/'metadata.json').write_text('{}','utf-8');return p

def owner(preview=None,ready=False):
    host=SimpleNamespace(app=SimpleNamespace(campaign_free_mode=True),_step3_linear_mode=True,
        preview_dir_var=Value(str(preview) if preview else ''),
        _get_active_preview_context=lambda:dict(ready=bool(preview),preview_dir=preview),
        _get_campaign_step3_annotation_readiness=lambda:{'ok':ready},
        _get_step3_summary_dir=Mock(side_effect=AssertionError('Do not search global or campaign summaries in free mode')),
        _get_inline_status_widget_snapshot=lambda w,**k:(k['fallback_text'],k['fallback_tone']))
    host._read_step3_export_summary=lambda:summaries.read_step3_export_summary(host)
    return host

def texts(vm):
    return '\n'.join(getattr(vm,key).text for key in ('run_row','dataset_row','export_row','readiness_row','import_row'))

@pytest.mark.parametrize('active',['','retained-project'])
def test_empty_free_status_ignores_saved_campaign_and_global_exports(monkeypatch,tmp_path,active):
    host=owner();host._campaign_chars_dir=tmp_path/'old'
    host._read_step3_export_summary=Mock(side_effect=AssertionError('No material selected'))
    monkeypatch.setattr(paths.CAMPAIGN,'get_active_project_name',lambda:active)
    iteration=Mock(side_effect=AssertionError('No iteration in free mode'))
    monkeypatch.setattr(flow.CAMPAIGN,'get_iteration_state',iteration)
    vm=flow.build_step3_pz3_status_panel_view_model(host)
    assert 'Brak wyodrębnionych tablic' in vm.run_row.text
    assert not any(token in texts(vm) for token in ('IT1','T05','Bramka','retained-project'))
    assert not vm.finish_action.visible
    assert not flow.build_step3_finish_action_view_model(host).visible
    assert not flow.build_step3_campaign_navigation_view_model(host).in_campaign
    host._read_step3_export_summary.assert_not_called();iteration.assert_not_called()
    assert flow._build_step3_pz3_dataset_iteration_context(host,{'gold_dataset_created':True})['current_iteration'] is None

def test_free_summary_is_bound_to_explicit_run_and_old_export_not_current_readiness(tmp_path):
    current=make_run(tmp_path,'selected');other=make_run(tmp_path,'other');dataset=tmp_path/'old_dataset';dataset.mkdir()
    summary=dict(gold_dataset_created=True,gold_dataset_valid=True,gold_dataset_path=str(dataset),project='old-campaign',source_iteration=12)
    (other/'export_summary.json').write_text(json.dumps(summary),'utf-8')
    host=owner(current)
    assert summaries.read_step3_export_summary(host)=={}
    (current/'export_summary.json').write_text(json.dumps({**summary,'source_preview_dir':str(other)}),'utf-8')
    assert summaries.read_step3_export_summary(host)=={}
    (current/'export_summary.json').write_text(json.dumps({**summary,'source_preview_dir':str(current)}),'utf-8')
    vm=flow.build_step3_pz3_status_panel_view_model(host)
    assert 'Zapisany wcześniej' in vm.dataset_row.text and vm.dataset_row.tone=='muted'
    assert vm.readiness_row.tone=='warning' and 'Bieżący materiał' in vm.readiness_row.text
    assert not any(token in texts(vm) for token in ('T05','IT12','Bramka'))

def test_new_free_summary_has_no_fabricated_iteration(monkeypatch,tmp_path):
    host=owner(make_run(tmp_path,'selected'),True)
    host._count_preview_statuses=lambda:dict(perfect=1,needs_fix=0,unknown=0,total=1,strategy_char_counts={'manual':6})
    host.preview_metadata={};host._count_exportable_perfect_plates_in_metadata=lambda _:1
    host._empty_perfect_strategy_counts=lambda:{};host._get_selected_gold_export_strategy_buckets=lambda:{'manual'}
    monkeypatch.setattr(summaries.CAMPAIGN,'get_current_iteration_num',Mock(side_effect=AssertionError('No free-mode iteration')))
    result=summaries.build_step3_export_summary(host)
    assert result['mode']=='free' and not result['project']
    assert result['iteration']==result['source_iteration']==result['created_iteration']==0
    assert result['source_preview_dir']==host.preview_dir_var.get()

def test_campaign_status_keeps_real_iteration_contract(monkeypatch,tmp_path):
    dataset=tmp_path/'dataset';dataset.mkdir()
    host=owner();host.app.campaign_free_mode=False;host._step3_linear_mode=True
    monkeypatch.setattr(flow.CAMPAIGN,'get_active_project_name',lambda:'project')
    monkeypatch.setattr(flow.CAMPAIGN,'get_current_iteration_num',lambda:2)
    monkeypatch.setattr(flow.CAMPAIGN,'get_iteration_state',lambda:{'t06_contracts':{'pz3_char_dataset':{
        'fulfilled':True,'dataset_path':str(dataset),'source_iteration':2}}})
    context=flow._build_step3_pz3_dataset_iteration_context(host,{})
    assert context['has_dataset'] and context['is_current_iteration'] and context['current_iteration']==2
    text,tone=flow._describe_step3_readiness_flow_for_status(readiness={},export_summary_tone='success',dataset_context=context)
    assert 'T05' in text and 'IT2' in text and tone=='success'

def test_free_status_keeps_current_export_error(tmp_path):
    host=owner(make_run(tmp_path,'selected'),True);host.export_console=object();host.import_console=object()
    host._get_inline_status_widget_snapshot=lambda widget,**kw:('Błąd zapisu zbioru — brak miejsca.','error') if widget is host.export_console else (kw['fallback_text'],kw['fallback_tone'])
    vm=flow.build_step3_pz3_status_panel_view_model(host)
    assert vm.export_row.tone=='error' and 'brak miejsca' in vm.export_row.text

# Native navigation coverage moved to test_z3_simple_views.py with the unified source view.
