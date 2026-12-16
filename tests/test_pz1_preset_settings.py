"""The preset chooser is a single screen. Exploring a source never edits the plan."""
from concurrent.futures import Future
from copy import deepcopy
from unittest.mock import Mock

from auto_annotation_tool.gui import z4_effect_picker as picker
from auto_annotation_tool.gui.z4_pz1_copy import EFFECTS
from auto_annotation_tool.synthetic_plates import render
from auto_annotation_tool.training.plate_scene_profile import current_scene, scene_record
from auto_annotation_tool.training.procedural_preview_snapshot import editor_input
from test_pz1_effect_delivery import editor, pump


def open_direct(dialog, draft):
    draft['open_picker'] = True
    dialog._choose_created_effects()
    table = dialog._effect_picker
    dialog.window.update()
    pump(table)
    return table


def test_dice_direct_toggle_does_not_assign_or_change_others(editor, monkeypatch):
    dialog, draft = editor
    table = open_direct(dialog, draft)
    first, second = table.rows.values()
    strip = table.deviation
    assert table.direct and strip.winfo_ismapped() and strip.row is first
    assert table.comparison.entry is first and table.comparison.effect is first.preview
    assert not table.checked() and not table.valid
    assert first.tool.kind == 'dice-perspective' and first.tool.instate(['selected'])
    assert second.muted and second.check.instate(['disabled'])
    assert second.fields['train'].instate(['disabled']) and second.tool.instate(['!disabled'])
    second.check.invoke()
    second.picture.event_generate('<Button-1>')
    assert not table.checked()
    review = Mock(return_value=False)
    monkeypatch.setattr(picker.scene,'confirm_migration',review)
    second.review = [('old','new','test')]
    second.tool.invoke()
    review.assert_not_called()
    assert strip.row is second and first.muted and not second.muted
    assert not first.tool.instate(['selected']) and second.tool.instate(['selected'])
    second.check.invoke()
    review.assert_called_once()
    assert not table.checked() and second.review
    second.tool.invoke()
    assert strip.current is None and not any(w.muted for w in table.rows.values())
    assert table.check_all.instate(['!disabled'])
    first.tool.invoke()
    assert dialog._on_escape_key() == 'break' and strip.current is None
    assert dialog._on_escape_key() == 'break' and not dialog.window.winfo_exists()
    assert not draft.get('effect_presets') and table.comparison.job is None


def test_direct_settings_prefer_assigned_even_after_an_unassigned_row(editor):
    dialog, draft = editor
    draft['effect_presets'] = [
        dict(name=name, effects=scene_record(current_scene(air_rain=amount)), counts=dict(train=count))
        for name, amount, count in [('A',10,0),('B',20,3)]]
    original = deepcopy(draft['effect_presets'])
    table = open_direct(dialog, draft)
    assert table.deviation.current=='saved-1'
    assert table.checked()==[table.rows['saved-1']]
    assert table.comparison.title.cget('text')=='B'
    table.deviation.row.caption.set('Deszcz')
    assert table.comparison.title.cget('text')=='Deszcz'
    assert draft['effect_presets']==original


def test_scrolling_and_search_preserve_hidden_ranges_and_active_preset(editor):
    dialog,draft=editor
    table=open_direct(dialog,draft)
    panel=table.deviation
    panel.tabs['probability'].invoke()
    dialog.window.after(360,dialog.window.quit)
    dialog.window.mainloop()
    first,second=table.rows.values()
    assert 1<len(panel.visible)<len(panel.specs) and len(panel.pool)<len(panel.specs)
    assert not any(w.winfo_class()=='TCombobox' for w in panel.header.winfo_children())
    before=[r.profile for r in (first,second)]
    top=table.canvas.canvasy(0)
    panel.visible[1].name.event_generate('<MouseWheel>',delta=-120)
    dialog.window.update()
    assert panel.viewport.canvasy(0)>0 and table.canvas.canvasy(0)==top
    panel.query.set('snieg')
    assert panel.visible and all('śnieg' in x.name.cget('text').lower() for x in panel.visible)
    panel.query.set('nieistniejący parametr')
    assert not panel.visible and panel.active is None
    assert [r.profile for r in (first,second)]==before
    panel.query.set('flara')
    panel.select_parameter('lens_flare')
    panel.nudge(30)
    assert panel.active.delta==30
    panel.query.set('')
    for pos in (.75,1,0,.4):
        panel.viewport.yview_moveto(pos)
        dialog.window.update()
        assert all(line.spec.key==key for key,line in panel.lines.items())
        assert len(panel.pool)<len(panel.specs)
    panel.query.set('snieg')
    panel.query.set('flara')
    assert panel.lines['lens_flare'].delta==30
    assert first.profile.manual_randomness['overrides']['lens_flare']['probability']==30
    assert second.profile==before[1] and not table.checked()
    assert panel.winfo_rooty()==first.row.winfo_rooty()+first.row.winfo_height()


def test_reroll_waits_for_inflight_rechecks_and_releases_snapshot(editor,monkeypatch):
    dialog, draft = editor
    original = render.render_clean('CNA39','historic',seed=55)
    other = render.render_clean('CNA42','historic',seed=56)
    renderer = dialog._preview_renderer
    task = Future()
    renderer.draw_plate = Mock(return_value=task)
    renderer.plate_policy = render.GEOMETRY_POLICY
    renderer.plate_text = 'CNA39'
    renderer.validate_series = Mock()
    with editor_input(original,renderer.plate_policy) as (path,_):
        dialog._current_sample = path
        table = open_direct(dialog, draft)
        first, second = table.rows.values()
        first.check.invoke()
        before = table._values(first)
        assert table.valid
        old_image = table.comparison.source.tobytes()
        queue = []
        monkeypatch.setattr(picker,'submit_preview',lambda editor,job,name: queue.append(job))
        key = table.deviation.current
        table.pending.append(key)
        table._pump()
        assert table.busy==key
        table.comparison.shuffle.invoke()
        table.comparison.shuffle.invoke()
        assert not table.valid and table.comparison.shuffle.instate(['disabled'])
        renderer.draw_plate.assert_called_once_with('CNA39')
        task.set_result(other)
        pump(table)
        assert table.sample == path
        queue.pop()()
        pump(table)
        assert table.sample!=path and dialog._current_sample==path
        assert table.plate_text=='CNA42' and table.comparison.source.tobytes()!=old_image
        assert first.preview is second.preview is None and not table.valid
        assert table.busy==key and not table.comparison.effect
        while queue:
            queue.pop(0)()
            pump(table)
        assert table.valid and table.comparison.effect is first.preview
        assert second.preview and second.muted and table._values(first)==before
        assert draft.get('effect_presets') is None
        alt = table.sample
        old_label = alt.parent.parent.parent/'labels/train/preview.txt'
        label = old_label.read_bytes()
        old_label.write_bytes(b'changed')
        error = Mock()
        monkeypatch.setattr(picker.messagebox,'showerror',error)
        table.apply()
        error.assert_called_once()
        assert not draft.get('effect_presets')
        old_label.write_bytes(label)
        table.apply()
        assert not alt.exists() and path.exists()
        renderer.validate_series.assert_called_with(path)
        assert draft['effect_presets'][0]['counts']==before


def test_failed_draw_preserves_previous_comparison_and_cancel_stops_next(editor):
    dialog, draft = editor
    task, next_task = Future(), Future()
    dialog._preview_renderer.draw_plate=Mock(side_effect=[task,next_task])
    table=open_direct(dialog,draft)
    table.deviation.row.check.invoke()
    previous=table.comparison.effect
    table.comparison.shuffle.invoke()
    task.set_exception(ValueError('test failed draw'))
    pump(table)
    assert table.valid and table.comparison.effect is previous
    assert 'test failed draw' in table.info.cget('text')
    table.comparison.shuffle.invoke()
    dialog._cancel()
    assert next_task.cancelled() and not draft.get('effect_presets')


def test_creator_saves_named_profile_without_changes_to_dataset(editor, tmp_path, monkeypatch):
    dialog, draft = editor
    renderer = dialog._preview_renderer
    renderer.effect_files = set()
    original = deepcopy(draft)
    creator = type(dialog)(dialog.master,target='char',profile=current_scene(randomness_mode='fixed'),
                           procedural_settings={'create_preset':True},preview_renderer=renderer)
    assert not hasattr(creator,'effect_scope_control') and creator._effect_picker is None
    assert creator.apply_button.cget('text')==EFFECTS['save_preset']
    path = tmp_path/'Noc z deszczem.json'
    monkeypatch.setattr('tkinter.filedialog.asksaveasfilename',Mock(side_effect=['',str(path)]))
    creator.brightness_var.set(.12)
    creator.apply_button.invoke()
    assert creator.window.winfo_exists() and not path.exists()
    creator.apply_button.invoke()
    assert not creator.window.winfo_exists() and creator.result is None
    assert draft == original and renderer.effect_files=={path.resolve()}
    item,=picker.read_entries(path,'train')
    assert item.name==path.stem and item.profile.brightness_limit==.12
