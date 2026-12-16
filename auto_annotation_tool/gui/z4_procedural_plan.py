"""Small PZ1 adapter: no worker, no rendering, no alternate dataset creation."""
from pathlib import Path
from dataclasses import asdict
import tkinter as tk
from tkinter import messagebox,ttk
from ..workflow_context import resolve_work_context,require_same_context,WorkContext
from ..training.pz1_procedural_plan import binding,create_plan,validate_plan,clone,execute_plan,planned_requests
from ..training import pz1_unified_plan as unified
from ..training import pz1_protocol as protocols

from . import z4_pz1_copy as copy

DATASET_LABELS = {p:copy.LABELS[p] for p in protocols.PROTOCOLS}
TRAIN_SELECTIONS = ('Losowy', 'Równoważenie klas')


def configuration_summary(config):
    """The renderer bounds attempts; qualification can reduce accepted images."""
    from ..training.pz1_procedural_plan import planned_requests
    if not config:return 'Nie skonfigurowano'
    bases=sum(row['count'] for row in config['entries'])
    return f"{bases} tablic bazowych · do {config['variants']} wariantów · maks. {planned_requests(config)} prób"


def missing_configuration(host):
    state=host._pz1_protocol_state
    missing=[]
    if not getattr(host,'_pz1_procedural_plan',None):missing.append('TRAIN')
    if not state['evaluation'].get('reuse_from'):
        missing.extend(role.upper() for role in ('val','test') if not state['evaluation'].get(role))
    return missing


def operator_message(message):
    """Presentation only. Keep the original error/progress in details and logs."""
    text=str(message or '')
    replacements=(('niezależną populację','zbiór'),('Operacja populacji','Generowanie zbioru'),
        ('Plan rozliczono; mniejsza ocena nie została zatwierdzona.','Generowanie zakończono, ale zbiór ma za mało poprawnych obrazów.'),
        ('zamrożony wariant oceny','zapisane VAL/TEST'),('plan podczas','konfigurację podczas'),
        ('wariantu','datasetu'),('Wariant','Dataset'),('wariant','dataset'))
    for before,after in copy.DIAGNOSTICS+replacements:text=text.replace(before,after)
    return text.split('Szczegóły:')[0].strip()


def record_failure(host,message):
    state=host._pz1_protocol_state
    state['operation_error']=str(message)
    state['result']=None
    host.split_status.configure(text='Nie utworzono datasetu. '+operator_message(message))


def show_details(host):
    state=host._pz1_protocol_state;result=ready_result(host)
    info=host._resolve_dataset_split_inputs()
    lines=[DATASET_LABELS[state['protocol']]]
    if info.get('src'):lines.append('Źródło — '+str(info['src']))
    if state['protocol']!=protocols.SYNTHETIC:
        lines.append('Wycinki do augmentacji — '+str(info.get('real_parent_count','—')))
        if info.get('parent_reason'):lines.append(info['parent_reason'])
    lines.append('    /    '.join(copy.COLUMNS))
    for role in (*protocols.ROLES,'total'):
        lines.append('    /    '.join(host._pz1_composition.table.item(role,'values')))
    from .z4_image_counts import model
    from .z4_pz1_recipe_view import base_breakdown
    roles=protocols.ROLES if state['protocol']==protocols.SYNTHETIC else ('train',)
    if result:
        if state['protocol']==protocols.SYNTHETIC:
            configs=state.get('saved_roles',{})
        else:
            from ..training.train_composition import read_json
            execution=read_json(Path(result['path'])/'pz1_train_composition.json')
            configs={'train':(execution.get('plan',{}).get('procedural') or {}).get('config')}
    else:
        configs={role:model(host,role) for role in roles if role not in host._pz1_count_errors
                 and (role=='train' or not state['evaluation'].get('reuse_from'))}
    if state['protocol']!=protocols.SYNTHETIC:
        named=(execution.get('plan',{}).get('crop_presets',[]) if result else state.get('crop_presets',[]))
        for item in named:
            lines.append(f"{copy.EFFECTS['crop_pool']} · {item['name']} · TRAIN {item['counts']['train']}")
    if any(configs.values()):
        lines.append('Tablice proceduralne przed kontrolą jakości · według receptury')
        lines.extend(base_breakdown(role,configs[role]) for role in roles if configs.get(role))
    if result:
        from ..training.pz1_composition import read_composition
        summary=read_composition(result['path'])
        material=summary['origins']
        lines.append(f"Oryginały {material['real']} · augmentacje wycinków {material['augmentation']} · tablice proceduralne {material['procedural']} · nieustalone {material['unknown']}")
        if material['procedural']:
            lines.append(f"Tablice bez efektów {summary['plain']} · z efektami {summary['effects']}")
    if state['protocol']==protocols.SYNTHETIC and state['evaluation'].get('reuse_from'):
        lines.append('Zapisany dataset: '+state['evaluation']['reuse_from'])
        lines.append('Identyfikator: '+str(state['evaluation'].get('experiment_id','—')))
    if state.get('resume_path'):lines.append('Wczytany plan — '+state['resume_path'])
    if state['protocol']==protocols.SYNTHETIC:
        if state['evaluation'].get('reuse_from') and state.get('saved_exceptions'):
            lines.append('Osobne receptury zapisanej oceny — '+', '.join(r.upper() for r in state['saved_exceptions']))
        if result and state.get('operation_counts'):
            lines.append('Ostatnia operacja · żądano / wykonano / przyjęto / odrzucono'+
                ''.join(f"\n{role.upper()}    "+' / '.join(str(row[k]) for k in
                ('planned_requests','processed_requests','accepted_outputs','rejected_requests'))
                for role,row in state['operation_counts'].items()))
        elif state.get('material_recipe',{}).get('exceptions'):
            lines.append('Osobne receptury oceny — '+', '.join(r.upper() for r in state['material_recipe']['exceptions']))
    if result:lines.append('Gotowy dataset: '+result['path']+'\nRaporty prób i odrzuceń: _pz1_source_reports w tym katalogu.')
    if state.get('operation_error'):lines.append('Ostatni błąd\n'+operator_message(state['operation_error']))
    messagebox.showinfo('Szczegóły datasetu', '\n'.join(lines), parent=host.frame)


def current_binding(host,info):
    state=getattr(host,'_pz1_protocol_state',None)
    if state and state['protocol']==protocols.SYNTHETIC:
        context=asdict(resolve_work_context(host))
        if context.get('project'):raise ValueError('Całkowicie proceduralny dataset jest dostępny tylko w trybie swobodnym.')
        bound=state.get('synthetic_binding')
        if bound is None or bound['context']!=context:
            bound=protocols.synthetic_binding(context);state['synthetic_binding']=bound
        return clone(bound)
    if not info.get('ok'):raise ValueError(info.get('message') or 'Wybierz dataset znaków.')
    ratios=None
    if not info.get('prepared_split'):
        train=float(host.train_pct.get())/100;val=float(host.val_pct.get())/100
        ratios=dict(train=train,val=val,test=1-train-val)
    result=binding(info['src'],asdict(resolve_work_context(host)),ratios)
    if state:result['protocol']=state['protocol']
    if state and info.get('source_revision'):result['source_revision']=clone(info['source_revision'])
    return result


def update_summary(host,info=None,error=None):
    if getattr(host,'_pz1_compact_ui',False):
        refresh_compact(host,info,error);return
    var=getattr(host,'split_procedural_summary_var',None)
    plan=getattr(host,'_pz1_procedural_plan',None)
    goals=getattr(host,'_pz1_class_goals',None)
    text='Wyłączone (0 nowych tablic).'
    if plan:
        count=plan['planned_requests'];bases=sum(r['count'] for r in plan['config']['entries'])
        text=f'{bases} baz · maks. {count} prób proceduralnych TRAIN.'
    if error:text+=' '+str(error)
    if var is not None:var.set(text)
    status=getattr(host,'split_mz_representation_status_var',None)
    if status is not None:
        status.set('Wspólne cele klas: '+(', '.join(f'{c}+{n}' for c,n in goals['increments'].items()) if goals else 'brak (ręczne liczby obrazów).'))
    if plan or goals:
        profile=host._get_step4_augmentation_profile('char')
        budget=int(profile.extra_count);proc_budget=plan['planned_requests'] if plan else 0
        extra=getattr(host,'split_aug_balance_extra_var',None)
        total=getattr(host,'split_aug_balance_total_var',None)
        summary=getattr(host,'split_aug_summary_var',None)
        if extra is not None:extra.set(f'Wycinki: do {budget}\nNowe: do {proc_budget} prób')
        if total is not None:total.set('Po kwalifikacji')
        if summary is not None:summary.set(('Oryginały w TRAIN + ' if profile.train_composition=='mixed' else 'TRAIN tylko syntetyczny: ')
            +f'wycinki do {budget}, nowe tablice do {proc_budget} prób. '+('Cele klas są wspólne. ' if goals else '')
            +'VAL i TEST pozostają bez zmian. Rzeczywiste liczby po wykonaniu planu.')


def save_class_goals(host,source_binding,increments):
    if host._step4_has_active_operation():raise ValueError('Trwa tworzenie datasetu.')
    if current_binding(host,host._resolve_dataset_split_inputs())!=source_binding:
        raise ValueError('Zmieniono źródło, podział albo projekt. Otwórz histogram ponownie.')
    goals=unified.normalize_goals(increments)
    old=getattr(host,'_pz1_procedural_plan',None)
    if old and old['binding']==source_binding and old['config'].get('targets'):
        cfg=clone(old['config']);cfg.update(mode='balanced',targets={})
        host._pz1_procedural_plan=create_plan(cfg,source_binding)
    result=ready_result(host)
    reference=result['path'] if result else host._pz1_protocol_state['evaluation'].get('reuse_from') or str(host.split_src_var.get())
    host._pz1_class_goals=dict(binding=clone(source_binding),increments=goals,reference_dataset=reference) if goals else None
    # The former real-only pending allocation must not remain a second active plan.
    host._pending_character_balance_plan=None
    host._pending_character_balance_real_sources=None
    update_summary(host);host._refresh_dataset_split_cta_state()


def clear_class_goals(host):
    if host._step4_has_active_operation():return
    old=getattr(host,'_pz1_procedural_plan',None)
    if old and old['config'].get('targets'):
        cfg=clone(old['config']);cfg.update(mode='balanced',targets={})
        host._pz1_procedural_plan=create_plan(cfg,old['binding'])
    host._pz1_class_goals=None
    update_summary(host);host._refresh_step4_augmentation_summary('char')


def capture_plan(host,info,profile):
    """One frozen execution envelope, captured on Tk before the native worker."""
    if getattr(host,'_pz1_procedural_editing',False):
        raise ValueError('Zakończ konfigurację nowych tablic.')
    from .z4_image_counts import synchronize
    synchronize(host,info)
    procedural=getattr(host,'_pz1_procedural_plan',None)
    goals=getattr(host,'_pz1_class_goals',None)
    state=getattr(host,'_pz1_protocol_state',None)
    if state:
        from dataclasses import replace
        protocol=state['protocol']
        profile=replace(profile,train_composition='mixed' if protocol==protocols.REAL_MIXED else 'synthetic_only')
        if state.get('phase')=='extend' and not procedural and not profile.extra_count:
            raise ValueError('Wpisz dodatnią liczbę dodawanych obrazów.')
        if protocol==protocols.SYNTHETIC:
            missing=missing_configuration(host)
            if missing:raise ValueError('Wpisz dodatnie liczby obrazów: '+', '.join(missing)+'.')
        elif protocol==protocols.SYNTHETIC_TRAIN and not procedural and not profile.extra_count:
            raise ValueError('Włącz augmentację wycinków lub generowanie nowych tablic do TRAIN.')
        elif protocol==protocols.REAL_MIXED and not procedural and not goals and not profile.extra_count:return None
    elif procedural is None and not goals:return None  # unchanged legacy/no-additions path
    bound=current_binding(host,info)
    if goals and goals['binding']!=bound:
        raise ValueError('Zmieniono źródło lub podział — zastosuj równoważenie klas ponownie lub je wyłącz.')
    if info.get('has_generated') and not state:
        raise ValueError('Wskaż pierwotny materiał bez wcześniejszych syntetyków.')
    extra=dict(protocol=state['protocol'],evaluation=state['evaluation'] if state['protocol']==protocols.SYNTHETIC else None) if state else {}
    if state and state['protocol']==protocols.SYNTHETIC and not state.get('legacy_recipe'):
        extra['material_recipe']=state.get('material_recipe')
    if state and state['protocol']!=protocols.SYNTHETIC and profile.extra_count and state.get('crop_presets'):
        extra['crop_presets']=state['crop_presets']
    return unified.create_plan(procedural,bound,profile,goals['increments'] if goals else {},**extra)


def install_controls(host,parent):
    host.split_procedural_summary_var=tk.StringVar(value='Wyłączone (0 nowych tablic).')
    frame=ttk.Frame(parent);frame.grid(row=8,column=0,columnspan=4,sticky=tk.EW,pady=(10,5))
    frame.columnconfigure(0,weight=1)
    ttk.Label(frame,text='Nowe tablice proceduralne',font=('Segoe UI Semibold',9)).grid(row=0,column=0,columnspan=3,sticky=tk.W)
    ttk.Label(frame,textvariable=host.split_procedural_summary_var,wraplength=550,justify=tk.LEFT).grid(row=1,column=0,columnspan=3,sticky=tk.EW,pady=(3,3))
    ttk.Button(frame,text='Konfiguruj nowe tablice…',command=lambda:open_config(host)).grid(row=2,column=0,sticky=tk.W)
    ttk.Button(frame,text='Wyłącz',command=lambda:clear_plan(host)).grid(row=2,column=1,sticky=tk.W,padx=(8,0))
    ttk.Label(frame,text='Obie metody wykonuje końcowe CTA PZ1. Przy wspólnych celach najpierw wycinki, następnie pozostałe deficyty proceduralne.',wraplength=620,justify=tk.LEFT).grid(row=3,column=0,columnspan=3,sticky=tk.EW,pady=(3,0))
    update_summary(host)


def clear_plan(host):
    if host._step4_has_active_operation() or getattr(host,'_pz1_procedural_editing',False):return
    host._pz1_procedural_plan=None
    if hasattr(host,'_pz1_image_counts'):
        from .z4_image_counts import set_value
        set_value(host,'train',0);host._pz1_count_keys['train']=None
    update_summary(host);host._refresh_dataset_split_cta_state()


def open_config(host,role='train',*,action=None):
    from .synthetic_plate_generator import open_plate_generator
    from .z4_plate_scene_ui import MigrationCancelled
    if host._step4_has_active_operation():return
    if host._pz1_protocol_state.get('phase')=='ready':return
    if getattr(host,'_pz1_procedural_editing',False):
        current=getattr(host,'_procedural_plate_window',None)
        if current is not None and current.winfo_exists():current.lift()
        return
    try:
        info=host._resolve_dataset_split_inputs();bound=current_binding(host,info)
        state=getattr(host,'_pz1_protocol_state',None)
        old=getattr(host,'_pz1_procedural_plan',None) if role=='train' else None
        initial=clone(old['config']) if old else None
        if role!='train':
            if not state or state['protocol']!=protocols.SYNTHETIC:raise ValueError('Osobna konfiguracja VAL/TEST dotyczy całkowicie proceduralnego datasetu.')
            if state['evaluation'].get('reuse_from'):raise ValueError('VAL i TEST są zapisane bez zmian. Dodaj obrazy do TRAIN lub rozpocznij nowy dataset.')
            initial=clone(state['evaluation'].get(role)) if state['evaluation'].get(role) else None
        old_targets=clone(initial.get('targets',{})) if initial else {}
        count_adapter=hasattr(host,'_pz1_image_counts')
        if count_adapter:
            from .z4_image_counts import adopt_models
            adopt_models(host)
        requested=host._pz1_image_counts[role].get() if count_adapter else None
        synthetic=bool(count_adapter and state and state['protocol']==protocols.SYNTHETIC)
        scope='Nowe tablice TRAIN'
        if synthetic:
            from .z4_image_counts import ensure_recipe
            from ..training.pz1_material_recipe import recipe_for
            recipe=ensure_recipe(host)
            initial=clone(recipe_for(recipe,role))
            if role!='train':
                initial.update(mode='random',targets={})
                scope='Osobna receptura '+role.upper()
            elif state['evaluation'].get('reuse_from'):
                scope='Receptura nowych obrazów TRAIN'
            else:
                scope='Receptura ' + '/'.join(r.upper() for r in protocols.ROLES if r not in recipe['exceptions'])
            old_targets=clone(initial.get('targets',{}))
        if count_adapter and not synthetic and role=='train':
            template=host._pz1_count_templates.get(role)
            if template:
                initial=clone(template)
                initial['context']=asdict(resolve_work_context(host))
                old_targets=clone(initial.get('targets',{}))
        if count_adapter and initial is None:
            from .z4_image_counts import default_config
            initial=clone(host._pz1_count_templates.get(role) or default_config(host))
            if state and state.get('last_real_source_config') and role=='train' and not synthetic:
                initial=clone(state['last_real_source_config'])
            initial['context']=asdict(resolve_work_context(host))
        initial_for_counts=clone(initial) if initial else None
        if old_targets:
            initial.update(mode='balanced',targets={})
        def accept(config):
            if host._step4_has_active_operation():raise ValueError('Trwa tworzenie innego datasetu.')
            if current_binding(host,host._resolve_dataset_split_inputs())!=bound:
                raise ValueError('Zmieniono źródło, podział lub projekt. Otwórz konfigurację ponownie.')
            candidate=create_plan(config,bound)
            staged=window.number_editor if role=='train' and window.number_editor and window.number_editor.goals_changed else None
            if old_targets and role=='train' and not staged:
                existing=getattr(host,'_pz1_class_goals',None)
                if existing and existing['binding']==bound and existing['increments']!=old_targets:
                    raise ValueError('Różne ustawienia uzupełniania znaków. Zastosuj równoważenie w histogramie TRAIN.')
            if count_adapter:
                from .z4_image_counts import accept_config
                if role!='train' and (candidate['config']['mode']!='random' or candidate['config']['targets']):
                    raise ValueError('VAL i TEST wymagają losowego doboru numerów.')
                if synthetic:
                    from .z4_image_counts import accept_recipe
                    accept_recipe(host,candidate['config'],bound,role=None if role=='train' else role,
                                  requested=window.image_count_var.get(),
                                  requested_counts=getattr(window,'effect_counts_override',None))
                else:
                    accept_config(host,role,candidate['config'],window.image_count_var.get(),bound,initial_for_counts)
                if staged:
                    save_class_goals(host,bound,staged.goals)
                elif old_targets and role=='train':
                    host._pz1_class_goals=dict(binding=clone(bound),increments=old_targets)
                invalidate_result(host);update_summary(host);return
            if role!='train':
                if candidate['config']['mode']!='random' or candidate['config']['targets']:
                    raise ValueError('VAL i TEST wymagają losowego doboru numerów. Równoważenie klas dotyczy TRAIN.')
                state['evaluation'].pop('reuse_from',None)
                state['evaluation'][role]=candidate['config']
                invalidate_result(host);update_summary(host);return
            if old_targets:
                existing=getattr(host,'_pz1_class_goals',None)
                if existing and existing['binding']==bound and existing['increments']!=old_targets:
                    raise ValueError('Różne ustawienia uzupełniania znaków. Zastosuj równoważenie w histogramie TRAIN.')
                host._pz1_class_goals=dict(binding=clone(bound),increments=old_targets)
            host._pz1_procedural_plan=candidate
            invalidate_result(host)
            update_summary(host)
        direct=action in ('create_effects','pick_effects')
        linked={r:host._pz1_image_counts[r].get() for r in protocols.ROLES
                if r==role or (role=='train' and r not in recipe['exceptions'] and
                               not state['evaluation'].get('reuse_from'))} if synthetic else ({role:requested} if count_adapter else None)
        window=open_plate_generator(host,plan_callback=accept,initial_config=initial,population_role=role,
                                    requested_images=requested,direct_preset=direct,
                                    recipe_counts=linked if action is None else None)
        window.title(scope);window.recipe_scope=scope
        if linked is not None:
            if not window.number_editor:
                window.image_count_entry.pack_forget()
                window.image_count_label.configure(text=scope)
            window.plan_counts=linked
            window.update_plan()
        host._pz1_procedural_editing=True
        def closed(event):
            if event.widget is not window:return
            host._pz1_procedural_editing=False
            try:host._refresh_dataset_split_cta_state()
            except tk.TclError:pass
        window.bind('<Destroy>',closed,add='+')
        host._refresh_dataset_split_cta_state()
        if action in ('effects','quality','pick_effects','create_effects'):
            window._open_effect_picker = action=='pick_effects'
            window._direct_editor_parent=host.frame.winfo_toplevel();window.withdraw()
            import time
            deadline=time.monotonic()+25
            def open_direct():
                if window.closed:return
                if not window.preview_running and getattr(window, 'preview_error', ''):
                    # The generator is withdrawn in this route. Forward its
                    # actual failure immediately instead of a generic timeout.
                    reason = window.preview_error
                    window._close()
                    messagebox.showwarning('Podgląd tablicy', reason, parent=host.frame)
                    return
                if window.preview_running or window.clean is None or window.ready_preview is None:
                    if time.monotonic()<deadline:window.after(100,open_direct);return
                    messagebox.showwarning('Podgląd tablicy','Nie przygotowano próbki do edycji. Otwórz konfigurację tablic i sprawdź konfigurację.',parent=host.frame)
                    window._close();return
                if action=='create_effects':
                    window.create_effects()
                    if not window.closed:
                        window._close()
                    return
                accepted=window.show_quality() if action=='quality' else window.edit_effects()
                if accepted:
                    window._accept_plan()
                    if not window.closed:
                        if direct:
                            window._direct_preset=False
                            window.preview()
                        window.deiconify();window.lift()
                        messagebox.showwarning('Nie zapisano receptury',window.status.get(),parent=window)
                elif not window.closed:window._close()
            window.after(100,open_direct)
    except MigrationCancelled:
        return
    except (ValueError,OSError,RuntimeError,tk.TclError) as exc:
        messagebox.showwarning('Konfiguracja nowych tablic',operator_message(exc),parent=host.frame)


def run_in_native_worker(host,source,plan,parts,destination,workspace):
    expected=WorkContext(**plan['binding']['context'])
    def guard():require_same_context(host,expected)
    def progress(message,value):
        def apply():
            host.split_progress_var.set(value)
            host._set_training_widget_text(host.split_status,operator_message(message))
        host._ui(apply)
    return execute_plan(source,plan,parts,destination,workspace=workspace,progress=progress,guard=guard)


def finish_native(host,result,plan):
    try:
        require_same_context(host,WorkContext(**plan['binding']['context']))
        if current_binding(host,host._resolve_dataset_split_inputs())!=plan['binding']:
            raise ValueError('Wariant zapisano, ale zmieniono wejście PZ1. Wybierz zapisany wariant świadomie: '+result['dataset_path'])
    except (ValueError,RuntimeError,OSError,tk.TclError) as exc:
        host._set_training_widget_text(host.split_status,'Wariant zapisano, lecz nie przypisano go do zmienionego kontekstu.')
        messagebox.showwarning('Wariant zapisany',str(exc),parent=host.frame)
        return
    host.split_out_var.set(result['dataset_path'])
    host._style_training_success_label(host.split_status)
    host._set_training_widget_text(host.split_status,operator_message(result['message']))
    host._handle_step4_dataset_success_result(dataset_path=result['dataset_path'],message=result['message'],target='char',counts=result['counts'],result_meta=result)


def recipe_signature(host,*,ignore_goals=False):
    from ..training.pz1_procedural_plan import fingerprint
    state=host._pz1_protocol_state
    return fingerprint(dict(protocol=state['protocol'],context=asdict(resolve_work_context(host)),
        source=host.split_src_var.get() if state['protocol']!=protocols.SYNTHETIC else None,
        source_revision=host._resolve_dataset_split_inputs().get('source_revision') if state['protocol']!=protocols.SYNTHETIC else None,
        ratios=[host.train_pct.get(),host.val_pct.get()] if state['protocol']!=protocols.SYNTHETIC and not state.get('prepared_split') else None,
        procedural=getattr(host,'_pz1_procedural_plan',None),evaluation=state['evaluation'],
        crop_presets=state.get('crop_presets') if state['protocol']!=protocols.SYNTHETIC else None,
        material=state.get('material_recipe') if state['protocol']==protocols.SYNTHETIC else None,
        goals=None if ignore_goals else getattr(host,'_pz1_class_goals',None),profile=asdict(host._get_step4_augmentation_profile('char'))))


def invalidate_result(host):
    state=getattr(host,'_pz1_protocol_state',None)
    if state:
        state['result']=None
        if state.get('phase')=='ready':state['phase']='prepare'
        state.pop('operation_error',None)
        state.pop('resume_path',None)


def remember_result(host,path,counts,meta=None):
    state=getattr(host,'_pz1_protocol_state',None)
    if not state:return
    state.pop('operation_error',None)
    state.pop('resume_path',None)
    execution=(meta or {}).get('unified_pz1') or {}
    submitted=state.pop('submitted_counts',None)
    if (meta or {}).get('reused_existing'):submitted=None
    if execution.get('protocol')==protocols.SYNTHETIC:
        state['evaluation']=dict(reuse_from=str(path),frozen_sha256=execution['experiment_sha256'],experiment_id=execution['experiment_id'])
        state['frozen_counts']=dict(counts)
        state['last_train_config']=clone(execution['plan']['procedural']['config'])
        state['notice']='VAL i TEST zapisane bez zmian. Możesz dodać kolejne obrazy do TRAIN.'
        host._pz1_procedural_plan=None;host._pz1_class_goals=None
        if hasattr(host,'_pz1_count_keys'):host._pz1_count_keys['train']=None
    from .z4_pz1_lifecycle import remember
    remember(host,path,counts,execution)
    state['result']=dict(path=str(path),counts=dict(counts),signature=recipe_signature(host),immutable_signature=recipe_signature(host,ignore_goals=True),
                         context=asdict(resolve_work_context(host)))
    state['result']['balance']=submitted or state.pop('recorded_balance',None)
    refresh_compact(host)


def ready_result(host):
    state=getattr(host,'_pz1_protocol_state',None)
    result=state.get('result') if state else None
    if result and state.get('phase')=='ready':
        return result if (result['context']==asdict(resolve_work_context(host)) and
            result.get('immutable_signature')==recipe_signature(host,ignore_goals=True)) else None
    return result if result and result['signature']==recipe_signature(host) else None


def switch_protocol(host):
    state=host._pz1_protocol_state;old=state['protocol'];new=host._pz1_protocol_var.get()
    if host._step4_has_active_operation():host._pz1_protocol_var.set(old);return
    if new==old:return
    if new==protocols.SYNTHETIC and resolve_work_context(host).project:
        host._pz1_protocol_var.set(old)
        messagebox.showinfo('Rodzaj datasetu','Całkowicie proceduralny dataset jest dostępny tylko w trybie swobodnym.',parent=host.frame)
        return
    state['protocol']=new;invalidate_result(host)
    state['phase']='prepare';state.pop('extension_base',None);state.pop('submitted_counts',None)
    host.split_aug_composition_var.set('mixed' if new==protocols.REAL_MIXED else 'synthetic_only')
    if protocols.SYNTHETIC in (old,new):
        host._pz1_procedural_plan=None;host._pz1_class_goals=None
        host.split_aug_extra_var.set('0')
        from .z4_image_counts import reset
        reset(host,all_roles=True)
        if new==protocols.SYNTHETIC and state['evaluation'].get('reuse_from'):
            state['phase']='extend'
        state['notice']='Zmieniono rodzaj datasetu. Skonfiguruj dane TRAIN.'
    else:
        # A/B share the same real source assignment; only inclusion of originals changes.
        try:
            bound=current_binding(host,host._resolve_dataset_split_inputs())
            plan=getattr(host,'_pz1_procedural_plan',None)
            if plan:host._pz1_procedural_plan=create_plan(plan['config'],bound)
            goals=getattr(host,'_pz1_class_goals',None)
            if goals:goals['binding']=clone(bound)
        except (ValueError,OSError):pass
        state['notice']='Zmieniono sposób wykorzystania obrazów źródłowych w TRAIN.'
    host._refresh_dataset_split_cta_state()


def open_split_details(host):
    if host._step4_has_active_operation():return
    info=host._resolve_dataset_split_inputs()
    if info.get('prepared_split'):
        counts=info.get('counts',{})
        messagebox.showinfo('Zapisany podział TRAIN/VAL/TEST', ' · '.join(f'{r.upper()}: {counts.get(r,"—")} obrazów' for r in protocols.ROLES)+'\nVAL i TEST pozostają bez zmian po dodaniu syntetyków do TRAIN.',parent=host.frame);return
    window=tk.Toplevel(host.frame);window.title(copy.LABELS['split']);window.transient(host.frame.winfo_toplevel())
    frame=ttk.Frame(window,padding=16);frame.pack(fill='both',expand=True)
    train=tk.StringVar(value=f'{host.train_pct.get():g}');val=tk.StringVar(value=f'{host.val_pct.get():g}')
    ttk.Label(frame,text='Ustal udział obrazów źródłowych w TRAIN, VAL i TEST.\nWycinki z jednej fotografii pozostają razem; wynik może się różnić od podanych udziałów.',justify='left').grid(row=0,column=0,columnspan=2,pady=(0,12))
    for row,(label,var) in enumerate((('TRAIN (%)',train),('VAL (%)',val)),1):
        ttk.Label(frame,text=label).grid(row=row,column=0,sticky='w')
        ttk.Entry(frame,textvariable=var,width=12).grid(row=row,column=1,pady=4)
    ttk.Label(frame,text='TEST = pozostała część. Seed: '+str(host.splitter.random_seed)).grid(row=3,column=0,columnspan=2,pady=8)
    def apply():
        try:
            a=float(train.get().replace(',','.'));v=float(val.get().replace(',','.'))
            if not (a>0 and v>0 and a+v<100):raise ValueError('Każda rola musi mieć dodatni udział.')
            host.train_pct.set(a);host.val_pct.set(v);invalidate_result(host)
            host._refresh_dataset_split_cta_state();window.destroy()
        except ValueError as exc:messagebox.showwarning('Podział danych źródłowych',str(exc),parent=window)
    ttk.Button(frame,text='Zastosuj',command=apply).grid(row=4,column=1,pady=8)
    ttk.Button(frame,text='Anuluj',command=window.destroy).grid(row=4,column=0,pady=8)
    window.bind('<Escape>',lambda e:window.destroy());window.bind('<Return>',lambda e:apply());window.grab_set()


def open_histogram(host):
    from .z4_character_balance import open_character_class_distribution_dialog
    info=host._resolve_dataset_split_inputs()
    if not info.get('ok'):
        messagebox.showwarning('Histogram TRAIN',info.get('message'),parent=host.frame);return
    # Goals remain bound to the selected input of the next creation. A result
    # becomes that input through the existing explicit saved-dataset selection.
    result=ready_result(host)
    root=result['path'] if result else info.get('src')
    open_character_class_distribution_dialog(host,dataset_root=root,read_only=False,context='pz1_shared')


def refresh_compact(host,info=None,error=None):
    if not getattr(host,'_pz1_compact_ui',False):return
    state=host._pz1_protocol_state;protocol=state['protocol'];synthetic=protocol==protocols.SYNTHETIC
    busy=host._step4_has_active_operation() or getattr(host,'_pz1_procedural_editing',False)
    locked=busy or state.get('phase')=='ready'
    info=info or host._resolve_dataset_split_inputs()
    from . import z4_image_counts as image_counts
    image_counts.adopt_models(host)
    state['prepared_split']=bool(info.get('prepared_split'))
    result=ready_result(host)
    frozen=synthetic and bool(state['evaluation'].get('reuse_from'))
    extending=not result and (state.get('phase')=='extend' or frozen)
    phase='ready' if result else 'extend' if extending else 'prepare'
    if synthetic:
        host._pz1_real_source_frame.grid_remove();host._pz1_synthetic_eval_frame.grid()
        host._pz1_real_lock.grid_remove()
        host._pz1_train_methods.grid_remove()
    else:
        host._pz1_synthetic_eval_frame.grid_remove();host._pz1_real_source_frame.grid()
        host._pz1_train_methods.grid()
    for widget in host._pz1_plan_widgets:
        try:widget.configure(state='disabled' if locked else 'readonly' if widget.winfo_class()=='TCombobox' else 'normal',takefocus=True)
        except tk.TclError:pass
    for value,widget in host._pz1_mode_buttons.items():
        widget.configure(state='disabled' if busy or (value==protocols.SYNTHETIC and resolve_work_context(host).project) else 'normal',takefocus=True)
    campaign=bool(resolve_work_context(host).project)
    host.split_src_entry.configure(state='disabled' if busy else 'readonly' if campaign else 'normal')
    host._pz1_pick_source.configure(state='disabled' if busy or campaign else 'normal')
    host._pz1_originals_var.set('Obrazy źródłowe: włączone do TRAIN' if protocol==protocols.REAL_MIXED else 'Oryginały poza aktywnym TRAIN')
    real_available=not synthetic and bool(info.get('ok')) and info.get('real_parent_count',1)>0
    for widget in host._pz1_real_only_widgets:
        widget.grid_remove() if synthetic else widget.grid()
    for widget in (host._pz1_real_toggle,host._pz1_real_budget,host._pz1_real_effects):
        widget.configure(state='normal' if real_available and not locked else 'disabled',takefocus=True)
    parents=info.get('real_parent_count',0)
    host._pz1_real_reason.set(f'Wycinki do augmentacji: {parents} (poza aktywnym TRAIN).' if real_available and protocol==protocols.SYNTHETIC_TRAIN else
        '' if real_available or synthetic else info.get('parent_reason','Nie udało się ustalić przyczyny braku wycinków do augmentacji.') if info.get('ok') else 'Wybierz źródło, aby sprawdzić dostępne wycinki.')
    if host._pz1_real_reason.get():
        host._pz1_real_reason_label.grid(columnspan=4);host._pz1_parent_hint.grid()
    else:
        host._pz1_real_reason_label.grid_remove();host._pz1_parent_hint.grid_remove()
    split_key='saved_split' if info.get('prepared_split') else 'split'
    host._pz1_split_hint.key=split_key
    host._pz1_split_button.configure(state='disabled' if locked or not info.get('ok') else 'normal',
        text=copy.LABELS[split_key]+('…' if split_key=='split' else ''))
    host._pz1_balance_hint.key='balance' if real_available else 'balance_procedural'
    host._pz1_preview_button.configure(state='disabled' if busy or not info.get('ok') else 'normal')
    host._pz1_source_hint.set('Źródło VAL/TEST oraz wycinków do augmentacji TRAIN.' if protocol==protocols.SYNTHETIC_TRAIN else
                            'Dataset znaków z obrazami i etykietami.')
    proc=getattr(host,'_pz1_procedural_plan',None)
    try:host._pz1_proc_enabled.set(int(host._pz1_image_counts['train'].get())>0)
    except ValueError:host._pz1_proc_enabled.set(False)
    host.split_procedural_summary_var.set(f"Maks. {proc['planned_requests']} prób" if proc else 'Nie skonfigurowano')
    host.split_aug_enabled_var.set(int(host.split_aug_extra_var.get() or '0')>0 if host.split_aug_extra_var.get().isdigit() else False)
    goals=getattr(host,'_pz1_class_goals',None)
    host.split_mz_representation_status_var.set(f"Równoważenie zapisane · klasy: {len(goals['increments'])} · dodatkowe wystąpienia: {sum(goals['increments'].values())}" if goals else '')
    for label in (host._pz1_goal_status_label,host._pz1_synthetic_goals_label):
        label.grid() if goals else label.grid_remove()
    mode_cfg=(state.get('material_recipe',{}).get('shared',{}) if synthetic else (proc or {}).get('config',{}))
    balanced=mode_cfg.get('mode')=='balanced'
    host._pz1_goal_mode.set(TRAIN_SELECTIONS[1] if goals or balanced else TRAIN_SELECTIONS[0])
    if synthetic:
        host._pz1_c_goal_choice.grid_remove()
        host._pz1_histogram_button.grid_remove()
        host._pz1_number_summary.grid()
    else:
        host._pz1_number_summary.grid_remove()
        host._pz1_c_goal_choice.grid()
        host._pz1_histogram_button.grid()
    host._pz1_eval_identity.set('Wybrano zapisany dataset. VAL i TEST pozostają bez zmian.' if frozen else '')
    from . import z4_pz1_recipe_view as recipes
    if synthetic:
        recipes.refresh(host,busy,frozen,phase)
        host._pz1_ab_quality.grid_remove()
    else:
        from .z4_pz1_composition_view import preparation_text,show_new_count
        current=result or state.get('extension_base') or {}
        host._pz1_ab_stage.configure(text=preparation_text(phase,current.get('counts')))
        if phase!='prepare':host._pz1_real_only_widgets[0].grid_remove()
        for field in (host._pz1_real_budget,host._pz1_proc_budget):
            show_new_count(field,bool(result))
        cfg=proc['config'] if proc else host._pz1_count_templates.get('train')
        from .z4_pz1_help import status
        from ..training.pz1_effect_presets import assigned
        from ..training.pz1_material_recipe import effect_counts
        if not real_available:host._pz1_pool.set('plates')
        n=host.split_aug_extra_var.get()
        crops=state.get('crop_presets',[])
        used=assigned(crops,'train')
        count,planned=effect_counts(cfg) if proc else (0,0)
        host._pz1_pool_select['crops'].configure(
            text=f"{used} / {n}" if crops and real_available and n!='0' else copy.EFFECTS['current_crop'],
            state='disabled' if locked or not real_available else 'normal')
        host._pz1_pool_select['plates'].configure(
            text=f"{count} / {planned}" if count else copy.EFFECTS['plain_plates'],
            state='disabled' if locked else 'normal')
        pair=host._pz1_train_presets
        if phase=='ready':pair.grid_remove()
        else:pair.grid()
        for w in (pair.create,pair.select,host._pz1_proc_config_button,host._pz1_train_more):
            w.configure(state='disabled' if locked or not info.get('ok') else 'normal')
        template=cfg or image_counts.default_config(host)
        host._pz1_render_menus[None][1].set(template['render_quality']['supersampling'])
        if info.get('prepared_split'):
            status(host._pz1_real_lock,'locked',copy.LABELS['saved_split']+' · VAL / TEST',host.app)
            host._pz1_real_lock.grid()
        else:host._pz1_real_lock.grid_remove()
        summaries=[]
        if crops and real_available and n.isdigit() and int(n):
            summaries.append(f"{copy.EFFECTS['crop_pool']} · {copy.EFFECTS['preset_summary']} {used} / {n}")
        if proc:summaries.append('Nowe tablice · '+recipes.effect_summary(cfg))
        host._pz1_effects_note.configure(text='    ·    '.join(summaries))
        if summaries:host._pz1_effects_note.grid()
        else:host._pz1_effects_note.grid_remove()
        if proc:
            host._pz1_ab_quality.grid()
            host._pz1_ab_criteria.configure(text='Kontrola jakości · '+recipes.policy_summary(cfg))
        else:
            host._pz1_ab_quality.grid_remove()
    notes=[]
    if not synthetic and (not proc or host.split_aug_enabled_var.get()):
        notes.append(copy.QC_CROPS)
    if synthetic or proc:
        config=(proc or {}).get('config') or (state.get('material_recipe') or {}).get('shared')
        legacy=(config or {}).get('qualification_policy',{}).get('enforcement')=='reject'
        notes.append(copy.QC_VISIBILITY if legacy else copy.QC_PLATES)
    host._pz1_qc_note.configure(text='\n'.join(notes))
    host._pz1_histogram_button.configure(state='disabled' if busy or not info.get('ok') else 'normal')
    host._pz1_c_goal_choice.configure(state='disabled' if busy else 'readonly')
    baseline=dict(info.get('counts') or {})
    if protocol==protocols.SYNTHETIC_TRAIN and info.get('prepared_split'):
        baseline['train']=info.get('active_synthetic_train_count')
    proc_count=proc['planned_requests'] if proc else 0
    real=int(host.split_aug_extra_var.get() or '0') if host.split_aug_extra_var.get().isdigit() else 0
    planned=dict(train=(baseline.get('train',0) or 0)+proc_count+real,
                 val=baseline.get('val'),test=baseline.get('test'))
    if not info.get('ok'):
        planned={r:None for r in protocols.ROLES}
    elif not synthetic and not info.get('prepared_split'):
        planned={r:None for r in protocols.ROLES}
    elif not synthetic and baseline.get('train') is None:
        planned['train']=None
    elif protocol==protocols.SYNTHETIC_TRAIN and not proc and not real:
        planned['train']=None
    if synthetic:
        baseline=state.get('frozen_counts',{}) if state['evaluation'].get('reuse_from') else {r:0 for r in protocols.ROLES}
        # A revision keeps admitted TRAIN and appends the new procedural budget.
        planned['train']=baseline.get('train',0)+proc_count if proc or frozen else None
        for role in ('val','test'):
            cfg=state['evaluation'].get(role)
            planned[role]=baseline.get(role) if state['evaluation'].get('reuse_from') else planned_requests(cfg) if cfg else None
    requested_counts=image_counts.request_counts(host)
    submitted=result.get('balance') if result else None
    if submitted:
        baseline=dict(submitted['existing']);requested_counts=dict(submitted['requested'])
        planned={r:baseline[r]+requested_counts[r] if baseline.get(r) is not None
                 and requested_counts.get(r) is not None else None for r in protocols.ROLES}
    elif result:
        # Opening a dataset gives active counts, not a fictional zero-change operation.
        baseline=dict.fromkeys(protocols.ROLES);requested_counts=dict.fromkeys(protocols.ROLES)
        planned=dict.fromkeys(protocols.ROLES)
    for role in protocols.ROLES:
        if not result and role in host._pz1_count_errors:planned[role]=None
    requested_total=sum(requested_counts.values()) if all(n is not None for n in requested_counts.values()) else None
    host._pz1_new_total_var.set(str(requested_counts['train']) if requested_counts['train'] is not None else '—')
    for role in (*protocols.ROLES,'total'):
        n=requested_total if role=='total' else requested_counts.get(role)
        host._pz1_requested_rows[role].set(str(n) if n is not None else '—')
    host._pz1_balance_note.set('VAL/TEST wymagają pełnej zadanej liczby.' if synthetic and phase=='prepare' else '')
    host._pz1_population_rows['total'][0].set('—' if any(baseline.get(r) is None for r in protocols.ROLES) else str(sum(baseline[r] for r in protocols.ROLES)))
    host._pz1_population_rows['total'][1].set('—' if any(planned.get(r) is None for r in protocols.ROLES) else str(sum(planned[r] for r in protocols.ROLES)))
    host._pz1_population_rows['total'][2].set(str(sum(result['counts'].get(r,0) for r in protocols.ROLES)) if result else '—')
    for role,variables in host._pz1_population_rows.items():
        if role=='total':continue
        variables[0].set(str(baseline.get(role) if baseline.get(role) is not None else '—'))
        variables[1].set(str(planned.get(role) if planned.get(role) is not None else '—'))
        variables[2].set(str(result['counts'].get(role,'—')) if result else '—')
    counts=result['counts'] if result else planned
    total=sum(int(counts.get(r) or 0) for r in protocols.ROLES)
    complete=all(counts.get(r) is not None for r in protocols.ROLES)
    host._pz1_final_shares.set('Gotowy dataset: '+' · '.join(f"{r.upper()} {100*int(counts.get(r) or 0)/total:.1f}%" for r in protocols.ROLES) if result and total and complete else '')
    if result and submitted and requested_total is not None and all(baseline.get(r) is not None for r in protocols.ROLES):
        accepted=sum(result['counts'].get(r,0)-baseline.get(r,0) for r in protocols.ROLES)
        host._pz1_balance_note.set(f'Przyjęto {accepted} z {requested_total} żądanych nowych obrazów.'+
            (' Różnicę i odrzucenia sprawdź w szczegółach.' if accepted<requested_total else ''))
        if not requested_total:host._pz1_balance_note.set('Użyto gotowego datasetu — bez nowych obrazów.')
        if synthetic and state.get('operation_counts'):
            rows=state['operation_counts'].values()
            done=sum(r['processed_requests'] for r in rows)
            rejected=sum(r['rejected_requests'] for r in rows)
            host._pz1_balance_note.set(f'Wykonano {done} z {requested_total} prób. Przyjęto {accepted}, odrzucono {rejected}.')
    remaining=[row for row in (state.get('last_balance') or {}).get('rows',[]) if row['remaining']>0] if result else []
    if remaining:
        host._pz1_balance_note.set(host._pz1_balance_note.get()+f" Nieosiągnięte cele: {sum(row['remaining'] for row in remaining)} wystąpień ({len(remaining)} klas). Szczegóły w histogramie.")
    reference=result['path'] if result else ''
    if extending:
        reference=(state.get('extension_base') or {}).get('path') or (state['evaluation'].get('reuse_from') if frozen else '')
    host._pz1_composition.update_counts(baseline,requested_counts,planned,result['counts'] if result else None,
        extending=extending,reference=Path(reference).name if reference else '',note=host._pz1_balance_note.get())
    if result:
        host._pz1_result_preview.pack(side='right',padx=(0,host._pz1_result_action_gap),before=host._pz1_details_button)
    else:
        host._pz1_result_preview.pack_forget()
    host._pz1_domain_var.set(copy.DOMAINS[protocol])
    if getattr(host,'btn_step4_next',None) and getattr(host,'_step4_dataset_mode','char')=='char':
        permitted=not resolve_work_context(host).project or getattr(host,'_step4_train_unlocked',False)
        host.btn_step4_next.configure(text='Dalej do treningu',state='normal' if result and permitted and not busy else 'disabled')
    host._pz1_notice_var.set(state.get('notice',''))
    if hasattr(host,'_pz1_fit_columns'):host._pz1_fit_columns()
    if host._step4_has_active_operation():host.split_progress.pack(fill='x',pady=2,before=host.split_status)
    else:host.split_progress.pack_forget()


def refresh_cta(host):
    info=host._resolve_dataset_split_inputs()
    if (info.get('ok') and info.get('real_parent_count')==0 and host.split_aug_extra_var.get()!='0'
            and not host._step4_has_active_operation() and not getattr(host,'_pz1_procedural_editing',False)):
        # A disabled method cannot retain an inaccessible, positive request.
        # Its effect recipe and last positive number remain available for reuse.
        host.split_aug_extra_var.set('0')
    profile=host._get_step4_augmentation_profile('char')
    enabled=bool(info.get('ok')) and not host._step4_has_active_operation();error=None;plan=None
    try:
        if not host.split_aug_extra_var.get().isdigit():raise ValueError('Maks. liczba nowych obrazów musi być nieujemną liczbą całkowitą.')
        plan=capture_plan(host,info,profile)
    except (ValueError,OSError,RuntimeError,tk.TclError,KeyError) as exc:enabled=False;error=operator_message(exc)
    ready=ready_result(host)
    if ready:
        enabled=False;error=None;info['message']='Dataset sprawdzony. Wybierz „Dalej do treningu”, aby otworzyć PZ2.'
    host.btn_step4_split.configure(state='normal' if enabled else 'disabled',
        text='Użyj gotowego datasetu' if info.get('prepared_split') and plan is None and not error else 'Utwórz dataset')
    if ready:host.btn_step4_split.configure(text='Dodaj obrazy do TRAIN',state='disabled' if host._step4_has_active_operation() else 'normal')
    elif host._pz1_protocol_state.get('phase')=='extend':
        host.btn_step4_split.configure(text='Dodaj obrazy do TRAIN')
        if not enabled and not error:error='Wpisz dodatnią liczbę dodawanych obrazów.'
    if not host._step4_has_active_operation():
        message=info.get('message','')
        if not ready and not info.get('ok'):
            error=None
            message='Wybierz dataset znaków.' if not host.split_src_var.get() else operator_message(info.get('message'))
            if host._pz1_protocol_state['protocol']==protocols.SYNTHETIC:message='Całkowicie proceduralny dataset jest dostępny tylko w trybie swobodnym.'
        elif not ready and info.get('prepared_split') and plan is None:
            message='Zapisany podział TRAIN/VAL/TEST. Możesz użyć datasetu bez kopiowania.'
        if enabled and plan is not None:
            message='Gotowy do utworzenia. Przyjęte obrazy pojawią się w kolumnie „Zapisano”.'
        elif enabled and not info.get('prepared_split'):
            message=f'Podział źródła: TRAIN {host.train_pct.get():g}%, VAL {host.val_pct.get():g}%, TEST {100-host.train_pct.get()-host.val_pct.get():g}%. Gotowy do utworzenia.'
        state=host._pz1_protocol_state
        if state.get('phase')=='extend' and enabled:
            message='Gotowy do rozszerzenia TRAIN. VAL i TEST pozostaną bez zmian.'
        if (state.get('resume_path') and state.get('can_resume') and enabled and plan
                and plan['sha256']==state.get('resume_sha256')):
            message='Wczytano operację. Wznowienie zachowa zakończone próby oraz zapisane VAL/TEST.'
            host.btn_step4_split.configure(text='Wznów generowanie')
        if state.get('operation_error') and not ready:message='Nie utworzono datasetu. '+operator_message(state['operation_error'])
        host.split_status.configure(text=error or message)
    host.btn_step4_split.configure(takefocus=True)
    host._pz1_details_button.configure(takefocus=True)
    refresh_compact(host,info,error)


def build_ui(host,parent):
    from .z4_pz1_mz_view import build
    build(host,parent)


def apply_compact_layout(host):
    """Project compact MZ content inside the shared MT/MZ route surface."""
    active=getattr(host,'_step4_dataset_mode','plate')=='char'
    if active:
        host.btn_step4_split_frame.pack(side='bottom',fill='x',before=host.ds_mode_scroll_host)
    else:
        host.btn_step4_split_frame.pack_forget()
    description=getattr(host,'ds_mode_description',None)
    if description is not None:
        if active:description.pack_forget()
        else:description.pack(anchor='w',pady=(6,0))
    if active:
        host.step4_dataset_summary_frame.pack_forget()
        refresh_compact(host)
    from .z4_pz1_mt_view import apply_layout
    apply_layout(host)


def new_synthetic_experiment(host):
    if host._step4_has_active_operation() or getattr(host,'_pz1_procedural_editing',False):return
    state=host._pz1_protocol_state
    if not messagebox.askyesno('Rozpocznij nowy dataset',
            'Opuścić bieżącą konfigurację i rozpocząć nowy dataset?\nNiezapisane ustawienia zostaną odłączone. Zapisane datasety i postęp generowania pozostaną na dysku.',parent=host.frame):return
    state.update(evaluation={},synthetic_binding=None,result=None,phase='prepare',last_balance=None,notice='Nowy dataset: skonfiguruj TRAIN, VAL i TEST.')
    state.pop('extension_base',None)
    state.pop('submitted_counts',None)
    for key in ('material_recipe','legacy_recipe','saved_roles','saved_stats','saved_exceptions','frozen_counts','last_train_config','operation_counts'):
        state.pop(key,None)
    state.pop('resume_path',None);state.pop('operation_error',None)
    host._pz1_procedural_plan=None;host._pz1_class_goals=None
    from .z4_image_counts import reset
    reset(host,all_roles=True)
    host._refresh_dataset_split_cta_state()


def resume_synthetic_plan(host):
    from tkinter import filedialog
    from ..synthetic_plates.batch import read
    from ..training.dataset_augmentation import augmentation_profile_from_mapping
    if host._step4_has_active_operation():return
    path=filedialog.askopenfilename(parent=host.frame,title='Wczytaj zapisaną operację',
        initialdir=str(host._get_datasets_base_dir()/'_pz1_parts'),filetypes=[('Zapisana operacja PZ1','execution_plan.json')])
    if not path:return
    try:
        plan=unified.validate_plan(read(path))
        if plan.get('protocol')!=protocols.SYNTHETIC or plan['binding']['context']!=asdict(resolve_work_context(host)):
            raise ValueError('Wybierz zapisaną operację całkowicie proceduralnego datasetu w tym samym trybie swobodnym.')
        from .z4_image_counts import reset
        from ..training.pz1_material_recipe import from_plan
        from .z4_pz1_lifecycle import stored_roles
        state=host._pz1_protocol_state
        previous=None
        if plan['evaluation'].get('reuse_from'):
            previous=protocols.read_experiment(plan['evaluation']['reuse_from'])
            if previous['sha256']!=plan['evaluation']['frozen_sha256']:raise ValueError('Zmieniono zapisaną ocenę.')
        reset(host,all_roles=True)
        state.pop('extension_base',None);state.pop('operation_error',None)
        state.update(protocol=protocols.SYNTHETIC,synthetic_binding=clone(plan['binding']),evaluation=clone(plan['evaluation']),result=None,phase='extend' if previous else 'prepare',
            material_recipe=from_plan(plan),legacy_recipe='material_recipe' not in plan,last_balance=None,
            notice='Wczytano przerwane generowanie; zakończone próby zostaną zachowane.')
        host._pz1_protocol_var.set(protocols.SYNTHETIC);host._pz1_procedural_plan=clone(plan['procedural'])
        host._pz1_class_goals=dict(binding=clone(plan['binding']),increments=clone(plan['goals'])) if plan['goals'] else None
        host._set_step4_augmentation_profile('char',augmentation_profile_from_mapping(plan['real_profile'],target='char'))
        state['resume_path']=str(path)
        state['resume_sha256']=plan['sha256']
        work=Path(path).resolve().parent
        expected=(Path(host._get_datasets_base_dir())/'_pz1_parts'/('C_'+plan['sha256'][:20])).resolve()
        state['can_resume']=(work==expected and (work/protocols.ALLOCATION_FILE).is_file()
            and not (work/'execution_status.json').is_file() and
            not any(read(p).get('state')=='no_qualified_output' for p in work.glob('.*.pending/qualification_summary.json')) and
            (any(work.glob('.*.pending')) or not any(work.glob('TRAIN_*/data.yaml'))))
        if not state['can_resume']:state['notice']='Wczytano ustawienia zapisanego planu.'
        if previous:
            state['frozen_counts']=previous['counts'];state['saved_roles']=stored_roles(previous)
            state['saved_exceptions']=list(previous.get('evaluation_exceptions',from_plan(previous['plan'])['exceptions']))
        host._refresh_dataset_split_cta_state()
    except (ValueError,OSError,KeyError,TypeError) as exc:messagebox.showwarning('Wznowienie PZ1',operator_message(exc),parent=host.frame)


def pick_saved_synthetic(host):
    from tkinter import filedialog
    path=filedialog.askdirectory(parent=host.frame,title='Użyj istniejących VAL/TEST — wybierz całkowicie proceduralny dataset')
    if path:use_saved(host,path,require_synthetic=True)


def use_saved(host,path,*,require_synthetic=False):
    """Native library adoption is explicit and validates off the Tk thread."""
    import threading
    from ..config import CONFIG
    from ..synthetic_plates import batch as b
    expected=resolve_work_context(host);signature=recipe_signature(host)
    if expected.project:
        messagebox.showwarning('Materiał projektu','Źródło PZ1 jest przypisane przez istniejący przepływ kampanii. Zapisany wariant projektu wybierz w jego PZ2.',parent=host.frame)
        return
    root=Path(path).resolve();root=root.parent if root.is_file() else root
    if not host._begin_step4_operation('z4.dataset.split','Z4: weryfikacja zapisanego wariantu'):return
    host.dataset_split_is_running=True;refresh_compact(host)
    def worker():
        try:
            from ..registry.source_purpose import require_dataset_allowed
            if (root/protocols.EXPERIMENT_FILE).exists():
                if expected.project:raise ValueError('Ocena syntetyczna jest dostępna tylko w trybie swobodnym.')
                receipt=protocols.read_experiment(root);kind=protocols.SYNTHETIC;counts=receipt['counts']
            else:
                if require_synthetic:raise ValueError('Wybierz zapisany całkowicie proceduralny dataset z gotowymi TRAIN, VAL i TEST.')
                receipt=protocols.verify_real_evaluation(root,workspace=CONFIG.WORKSPACE_DIR);counts=receipt['counts']
                comp=b.read(root/'train_composition.json') if (root/'train_composition.json').is_file() else {}
                kind=protocols.SYNTHETIC_TRAIN if comp.get('policy')=='synthetic_only' else protocols.REAL_MIXED
            require_dataset_allowed(root,workspace=CONFIG.WORKSPACE_DIR)
            def finish():
                try:
                    require_same_context(host,expected)
                    if recipe_signature(host)!=signature:raise ValueError('Zmieniono plan podczas sprawdzania wariantu; wybierz go ponownie.')
                    state=host._pz1_protocol_state;state.update(protocol=kind,evaluation={},notice='Wybrano sprawdzony dataset. Zmiana konfiguracji TRAIN wymaga ponownego utworzenia datasetu.')
                    state.pop('submitted_counts',None);state.pop('extension_base',None)
                    from .z4_image_counts import reset
                    reset(host,all_roles=True)
                    host._pz1_protocol_var.set(kind);host._pz1_procedural_plan=None;host._pz1_class_goals=None
                    host.split_aug_extra_var.set('0');host.split_aug_composition_var.set('mixed' if kind==protocols.REAL_MIXED else 'synthetic_only')
                    if kind==protocols.SYNTHETIC:
                        state['synthetic_binding']=protocols.synthetic_binding(asdict(expected),receipt['allocation']['experiment_id'])
                        state['evaluation']=dict(reuse_from=str(root),frozen_sha256=receipt['sha256'],experiment_id=receipt['allocation']['experiment_id'])
                        state['frozen_counts']=counts;host.split_src_var.set('')
                        state['last_train_config']=clone(receipt['plan']['procedural']['config'])
                    else:host.split_src_var.set(str(root))
                    host.split_out_var.set(str(root))
                    host._handle_step4_dataset_success_result(dataset_path=str(root),message='Wybrano sprawdzony dataset: '+DATASET_LABELS[kind],
                        target='char',counts=counts,result_meta={'reused_existing':True})
                except (ValueError,RuntimeError) as exc:messagebox.showwarning('Wariant PZ1',operator_message(exc),parent=host.frame)
            host._ui(finish)
        except Exception as exc:
            host._ui(lambda message=str(exc):host._handle_step4_dataset_failure_result(message=message,target='char',critical=False,allow_pz2_override=False))
        finally:
            host.dataset_split_is_running=False;host._ui(lambda:host._end_step4_operation('z4.dataset.split'))
            host._ui(host._refresh_dataset_split_cta_state)
    threading.Thread(target=worker,daemon=True).start()
