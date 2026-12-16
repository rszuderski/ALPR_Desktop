from copy import deepcopy
import tkinter as tk
from tkinter import ttk

from test_pz1_protocol_ui import make_native_host,pump
from test_pz1_semantic_ui import close
from test_pz1_procedural_stage3b2a import config
from test_pz1_effect_sets_v6 import mixture
from auto_annotation_tool.gui import z4_dynamic_mz as ui,z4_dynamic_mz_copy as words


def test_staged_modes_preserve_values_horizon_and_optional_static_path(tmp_path,monkeypatch):
    from auto_annotation_tool.config import SESSION
    monkeypatch.setattr(SESSION,'data',SESSION._get_default_session())
    root=tk.Tk();root.geometry('1366x768');errors=[]
    root.report_callback_exception=lambda t,e,b:errors.append(str(e))
    try:
        host=make_native_host(root,tmp_path/'workspace',monkeypatch);host._ensure_step4_train_tab_built()
        host.main_nb.select(host.tab_train);pump(root,.2);panel=host._dynamic_mz_panel
        panel.override=config();panel.effect_set=mixture((10000,));panel._effects_initialized=True
        panel.info=dict(recipe=config(),coverage={'A':25,'B':21},train_images=80,evaluation_domain='synthetic')
        host.epochs_var.set(60);panel.enabled.set(True);panel.refresh()
        panel.vars['threshold'].set('12');panel.vars['interval_epochs'].set('7')
        panel.mode_var.set(words.MODES['staged']);panel._mode_changed()
        panel.stage_vars['first_epoch'].set('3');panel.stage_vars['comparison_epochs'].set('6');panel.stage_vars['checkpoint_every'].set('3')
        panel.stage_vars['stage_count'].set('2');panel.vars['block_images'].set('9');panel.refresh();pump(root,.1)
        assert host.epochs_var.get()==12
        result=ui.collect(host)
        assert result['schema']=='alpr.dynamic_mz_request.v3' and result['experiment']['purpose']=='technical'
        assert result['experiment']['plan']['first_epoch']==3
        for w in panel.continuous_widgets:assert not w.winfo_manager()
        panel.mode_var.set(words.MODES['continuous']);panel._mode_changed()
        assert panel.vars['threshold'].get()=='12' and panel.vars['interval_epochs'].get()=='7' and host.epochs_var.get()==60
        panel.mode_var.set(words.MODES['staged']);panel._mode_changed()
        assert panel.stage_vars['first_epoch'].get()=='3' and panel.vars['block_images'].get()=='9'
        panel.enabled.set(False);panel._toggled()
        assert host.epochs_var.get()==60 and ui.collect(host) is None
        assert not errors,errors
    finally:close(root)
