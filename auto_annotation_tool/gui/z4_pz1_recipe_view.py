"""One C recipe and an explicit, optional exception for either evaluation set."""
import tkinter as tk
from tkinter import ttk, messagebox

from . import z4_image_counts as counts
from . import z4_procedural_plan as controller
from .z4_dialog_geometry import fit_dialog
from .z4_effects_ui import PresetActions
from .z4_pz1_help import Hint,decorate,status
from .z4_pz1_composition_view import metrics
from .z4_pz1_copy import PREPARATION,LABELS,EFFECTS
from ..synthetic_plates.render import qualification_policy_record
from ..training.pz1_material_recipe import ROLES, effect_counts
from ..training.pz1_procedural_plan import planned_requests


def effect_summary(cfg):
    if not cfg:
        return 'Brak ustawień'
    if cfg.get('effect_presets'):
        names = ', '.join(row['name'] for row in cfg['effect_presets'])
        return EFFECTS['preset_summary'] + ' · ' + (names if len(names)<=80 else str(len(cfg['effect_presets'])))
    if cfg['clean_percent']==100:
        return EFFECTS['plain_plates']
    return f"{100-cfg['clean_percent']}% tablic z efektami · warianty ×{cfg['variants']}"


def base_breakdown(role,cfg):
    """The generator rounds each geometry/category quota separately."""
    total=sum(row['count'] for row in cfg['entries'])
    if not total:return ''
    effects,images=effect_counts(cfg)
    plain=images-effects
    share=f'{100*plain/total:.1f}'.replace('.',',')
    return (f"{role.upper()} · bazy bez efektów {plain}/{total} ({share}%)"
            f" · z efektami {total-plain} × {cfg['variants']} = {(total-plain)*cfg['variants']} obrazów")


def policy_summary(cfg):
    if cfg and cfg.get('qualification_policy',{}).get('enforcement')=='geometry':
        return EFFECTS['geometry_policy']
    custom=cfg and cfg.get('qualification_policy')!=qualification_policy_record()
    return ('Własne' if custom else 'Domyślne')+' kryteria widoczności'


def role_details(role,cfg):
    if not cfg:
        return role.upper()+' — brak zapisanej receptury'
    limits=cfg['qualification_policy']['thresholds']
    lines=[role.upper()+'   ·   '+effect_summary(cfg),base_breakdown(role,cfg),
        f"Próby {planned_requests(cfg)}   ·   render {cfg['render_quality']['supersampling']}×   ·   seed {cfg['seed']}",
        policy_summary(cfg)+f"   ·   znak ≥ {limits['min_width']}×{limits['min_height']} px",
        f"Wnętrze / tło ≥ {limits['min_core_pixels']} / {limits['min_ring_pixels']} px   ·   typowy kontrast ≥ {limits['min_median_contrast']:g}",
        f"Udział ≥ {limits['min_contrasting_fraction']*100:g}% przy kontraście ≥ {limits['pixel_contrast']:g}"]
    from ..synthetic_plates.grammar import NAMES
    from ..synthetic_plates.profiles import geometry_spec
    for row in cfg['entries']:
        lines.append(f"{geometry_spec(row['geometry'])['short_name']} · {NAMES[row['category']]} ×{row['count']}  "+', '.join(row['prefixes']))
    if cfg.get('effect_presets'):
        for item in cfg['effect_presets']:
            lines.append(f"{item['name']} · {role.upper()} {item['counts'].get(role,0)}")
    elif cfg['clean_percent']<100:
        from ..training.dataset_augmentation import augmentation_profile_from_mapping,describe_augmentation_components
        profile=augmentation_profile_from_mapping(cfg['effects'],target='char')
        summary=describe_augmentation_components(profile)
        lines.append('Losowość · '+summary['randomness_label'])
        for component in summary['components']:
            if component['active']:
                lines.append(component['label']+' · '+', '.join(component['active_controls']))
    return '\n'.join(lines)


def show_evaluation(host):
    state=host._pz1_protocol_state
    locked=bool(state['evaluation'].get('reuse_from'))
    data=state.get('saved_roles',{}) if locked else state['evaluation']
    parent=host.frame.winfo_toplevel()
    dialog=tk.Toplevel(parent);dialog.transient(parent)
    dialog.title('Zapisana ocena · tylko do odczytu' if locked else 'Podgląd receptur oceny')
    panel=ttk.Frame(dialog,padding=14);panel.pack(fill='both',expand=True)
    panel.columnconfigure(0,weight=1);panel.rowconfigure(1,weight=1)
    ttk.Label(panel,text='VAL i TEST pozostają zamrożone.' if locked else 'Dobór znaków w TRAIN nie zmienia oceny.',
              font=('Segoe UI Semibold',11)).grid(row=0,column=0,sticky='w',pady=(0,8))
    colors=host.app.palette
    text=tk.Text(panel,wrap='word',font=('Segoe UI',10),relief='flat',padx=12,pady=10,
                 bg=colors['panel'],fg=colors['fg'],height=18,width=82)
    text.grid(row=1,column=0,sticky='nsew')
    scroll=ttk.Scrollbar(panel,command=text.yview);scroll.grid(row=1,column=1,sticky='ns')
    text.configure(yscrollcommand=scroll.set)
    text.tag_configure('role',font=('Segoe UI Semibold',11),foreground=colors['success'])
    def show_raw():
        import json
        raw=json.dumps({r:data.get(r) for r in ('val','test')},ensure_ascii=False,indent=2)
        text.configure(state='normal');text.delete('1.0','end');text.insert('end',raw);text.configure(state='disabled')
        details.configure(text='Podsumowanie',command=show_summary)
    def show_summary():
        text.configure(state='normal');text.delete('1.0','end')
        for role in ('val','test'):
            title,_,detail=role_details(role,data.get(role)).partition('\n')
            text.insert('end',title+'\n','role');text.insert('end',detail+'\n\n')
        text.configure(state='disabled')
        details.configure(text='Pełna receptura',command=show_raw)
    details=ttk.Button(panel,text='Pełna receptura',width=18,command=show_raw)
    details.grid(row=2,column=0,sticky='w',pady=(10,0))
    show_summary()
    close=ttk.Button(panel,text='Zamknij',command=dialog.destroy,width=16)
    close.grid(row=2,column=0,sticky='e',pady=(10,0));dialog.bind('<Escape>',lambda e:dialog.destroy())
    fit_dialog(dialog,parent);dialog.grab_set();close.focus_set()


def link_role(host,role):
    state=host._pz1_protocol_state
    if (state['evaluation'].get('reuse_from') or host._step4_has_active_operation()
            or getattr(host,'_pz1_procedural_editing',False)):return
    if not messagebox.askyesno('Przywróć wspólną recepturę',
            f'Zastąpić osobną recepturę {role.upper()} wspólnymi ustawieniami? Liczba obrazów pozostanie bez zmian.',
            parent=host.frame):return
    try:
        bound=controller.current_binding(host,host._resolve_dataset_split_inputs())
        counts.accept_recipe(host,None,bound,role=role,link=True)
        controller.invalidate_result(host);host._refresh_dataset_split_cta_state()
    except ValueError as exc:
        messagebox.showwarning('Nie zmieniono receptury',str(exc),parent=host.frame)


def set_render_quality(host,role,scale):
    from ..training.pz1_procedural_plan import clone
    state=host._pz1_protocol_state
    if state.get('phase')=='ready' or host._step4_has_active_operation() or getattr(host,'_pz1_procedural_editing',False):
        return
    if state['protocol']!='synthetic_experiment':
        cfg=clone(host._pz1_count_templates.get('train') or counts.model(host,'train') or counts.default_config(host))
        cfg['render_quality']=dict(cfg['render_quality'],supersampling=scale)
        try:
            bound=controller.current_binding(host,host._resolve_dataset_split_inputs())
            counts.accept_config(host,'train',cfg,host._pz1_image_counts['train'].get(),bound)
            controller.invalidate_result(host)
            host._refresh_dataset_split_cta_state()
        except ValueError as exc:
            messagebox.showwarning(EFFECTS['render_quality'],str(exc),parent=host.frame)
        return
    recipe=counts.ensure_recipe(host)
    if role and (role not in recipe['exceptions'] or state['evaluation'].get('reuse_from')):
        return
    cfg=clone(recipe['exceptions'][role] if role else recipe['shared'])
    cfg['render_quality']=dict(cfg['render_quality'],supersampling=scale)
    try:
        bound=controller.current_binding(host,host._resolve_dataset_split_inputs())
        counts.accept_recipe(host,cfg,bound,role=role)
        controller.invalidate_result(host)
        controller.update_summary(host)
    except ValueError as exc:
        messagebox.showwarning(EFFECTS['render_quality'],str(exc),parent=host.frame)
    host._refresh_dataset_split_cta_state()


def build(host,prep,button):
    gap=metrics(prep)['gap']
    frame=ttk.Frame(prep);frame.grid(row=0,column=0,sticky='ew')
    host._pz1_synthetic_eval_frame=frame
    frame.columnconfigure(0,weight=1)
    top=ttk.Frame(frame);top.grid(row=0,column=0,sticky='ew',pady=(0,gap))
    top.columnconfigure(0,weight=1)
    host._pz1_recipe_title=ttk.Label(top,font=('Segoe UI Semibold',10),padding=0)
    host._pz1_recipe_title.grid(row=0,column=0,sticky='w')
    host._pz1_more_button=ttk.Menubutton(top,text='Ustawienia zaawansowane…',takefocus=True)
    host._pz1_more_button.grid(row=0,column=1,sticky='e')
    host._pz1_more_menu=tk.Menu(host._pz1_more_button,tearoff=False)
    host._pz1_more_button.configure(menu=host._pz1_more_menu)
    host._pz1_render_menus={}
    for role in (None,'val','test'):
        submenu=tk.Menu(host._pz1_more_menu,tearoff=False)
        variable=tk.IntVar(submenu)
        host._pz1_render_menus[role]=(submenu,variable)
        for scale in (1,2,4,8):
            submenu.add_radiobutton(label=f'{scale}×',variable=variable,value=scale,
                command=lambda r=role,n=scale:set_render_quality(host,r,n))
    matrix=ttk.Frame(frame);matrix.grid(row=1,column=0,sticky='ew')
    for column,weight in enumerate((1,1,1,2,1,0,0)):
        matrix.columnconfigure(column,weight=weight)
    host._pz1_role_count_widgets={};host._pz1_existing={};host._pz1_zero={}
    for col,name in enumerate(('Zbiór','Istnieje','Obrazy')):
        heading=ttk.Label(matrix,text=name,font=('Segoe UI Semibold',9),padding=0)
        heading.grid(row=0,column=col,sticky='w' if col==0 else 'e',padx=(0,gap),pady=(0,3))
        if col==2:host._pz1_count_heading=heading
    ttk.Separator(matrix,orient='vertical').grid(row=0,column=3,rowspan=4,sticky='ns',padx=(gap,gap*2))
    host._pz1_matrix_heading=ttk.Label(matrix,font=('Segoe UI Semibold',9),padding=0)
    host._pz1_matrix_heading.grid(row=0,column=4,columnspan=2,sticky='w',pady=(0,3))
    host._pz1_recipe_actions=[];host._pz1_action_titles=[];host._pz1_saved_stats={}
    methods=[(LABELS['generator'],'Konfiguruj…',None),(LABELS['effects'],None,'effects'),
             (LABELS['quality'],'Kryteria jakości…','quality')]
    for row,(role,(label,action,kind)) in enumerate(zip(ROLES,methods),1):
        ttk.Label(matrix,text=role.upper(),padding=0).grid(row=row,column=0,sticky='w',padx=(0,gap))
        existing=ttk.Label(matrix,text='0',anchor='e',width=8,padding=0)
        existing.grid(row=row,column=1,sticky='e',padx=(0,gap))
        host._pz1_existing[role]=existing
        field=ttk.Spinbox(matrix,from_=0,to=2000000,textvariable=host._pz1_image_counts[role],width=9,justify='right')
        field.grid(row=row,column=2,sticky='e',padx=(0,gap),pady=3)
        host._pz1_role_count_widgets[role]=field;host._pz1_plan_widgets.append(field)
        zero=ttk.Label(matrix,text='0',anchor='e',padding=0)
        zero.grid(row=row,column=2,sticky='e',padx=(0,gap));zero.grid_remove();host._pz1_zero[role]=zero
        title=ttk.Label(matrix,text=label,padding=0)
        title.grid(row=row,column=4,sticky='w',padx=(0,gap))
        hint=Hint(matrix,host,kind or 'generator')
        hint.grid(row=row,column=6,sticky='e',padx=(gap,0))
        host._pz1_action_titles.extend((title,hint))
        if action is None:
            summary=host._pz1_effect_summary=ttk.Label(matrix,anchor='center',width=1,padding=0)
            summary.grid(row=row,column=5,sticky='ew')
            host._pz1_action_titles.append(summary)
        else:
            edit=button(matrix,action,lambda k=kind:controller.open_config(host,action=k),row=row,column=5,width=18,pady=3,sticky='e')
            decorate(edit,kind or 'settings',host.app)
            host._pz1_recipe_actions.append(edit)
        saved=ttk.Label(matrix,padding=0,anchor='w')
        saved.grid(row=row,column=4,columnspan=3,sticky='w',pady=6)
        saved.grid_remove();host._pz1_saved_stats[role]=saved
    matrix.columnconfigure(2,minsize=host._pz1_role_count_widgets['train'].winfo_reqwidth()+gap)
    for row in (1,2,3):matrix.rowconfigure(row,minsize=host._pz1_recipe_actions[0].winfo_reqheight()+4)
    pair=host._pz1_preset_actions=PresetActions(frame,host.app,
        lambda:controller.open_config(host,action='create_effects'),
        lambda:controller.open_config(host,action='pick_effects'))
    pair.grid(row=2,column=0,sticky='ew',pady=(gap,4))
    host._pz1_create_effects,host._pz1_pick_effects=pair.create,pair.select
    note=ttk.Frame(frame);note.grid(row=3,column=0,sticky='ew',pady=(4,0))
    host._pz1_recipe_note=ttk.Label(note,padding=0,justify='left',wraplength=520)
    host._pz1_recipe_note.pack(side='left')
    host._pz1_share_hint=Hint(note,host,'clean_percent');host._pz1_share_hint.pack(side='right',padx=(gap,0))
    frame.bind('<Configure>',lambda e:host._pz1_recipe_note.configure(wraplength=max(200,e.width-5*gap)),add='+')


def refresh(host,busy,frozen,phase):
    state=host._pz1_protocol_state
    ready=phase=='ready'
    recipe=state.get('material_recipe',{})
    exceptions=recipe.get('exceptions',{})
    cfg=recipe.get('shared') or counts.model(host,'train') or counts.default_config(host)
    title=('Stan zbioru' if ready else 'Receptura nowych obrazów TRAIN' if frozen else
           'Wspólna receptura TRAIN/VAL/TEST' if not exceptions else
           'Receptura '+' / '.join(r.upper() for r in ROLES if r not in exceptions))
    host._pz1_recipe_title.configure(text=PREPARATION[phase])
    host._pz1_matrix_heading.configure(text=title)
    host._pz1_count_heading.configure(text='Do dodania' if ready else 'Dodaj obrazów' if frozen else 'Obrazy')
    for role,field in host._pz1_role_count_widgets.items():
        host._pz1_existing[role].configure(text=str(state['frozen_counts'][role]) if frozen else '0')
        fixed=ready or (frozen and role!='train')
        field.configure(state='disabled' if fixed or busy else 'normal')
        if fixed:field.grid_remove();host._pz1_zero[role].grid()
        else:host._pz1_zero[role].grid_remove();field.grid()
        stats=state.get('saved_stats',{}).get(role,{})
        saved=host._pz1_saved_stats[role]
        if ready:
            preserved='Zablokowano' if role!='train' else 'Zapisano'
            effects=stats.get('effect_variants')
            if effects is not None:preserved=f"Bez efektów {stats['images']-effects}   ·   Z efektami {effects}"
            status(saved,'locked' if role!='train' else 'accepted',preserved,host.app);saved.grid()
        else:saved.grid_remove()
    for control in (*host._pz1_recipe_actions,*host._pz1_action_titles):
        control.grid_remove() if ready else control.grid()
    presets=cfg.get('effect_presets',())
    host._pz1_effect_summary.configure(text=(f"{EFFECTS['preset_summary']} · {len(presets)}" if presets else
        EFFECTS['plain_plates'] if cfg['clean_percent']==100 else f"{100-cfg['clean_percent']}%"))
    note=policy_summary(cfg)
    if presets or cfg['clean_percent']!=100:
        note=effect_summary(cfg)+'   ·   '+note
    if exceptions and not frozen:
        note+='\nOsobny profil — '+', '.join(r.upper() for r in exceptions)
    if frozen and not ready and state.get('saved_exceptions'):
        note+='\nOsobny profil zapisanej oceny — '+', '.join(r.upper() for r in state['saved_exceptions'])
    if ready:
        note=LABELS['saved_evaluation']
        if state.get('saved_exceptions'):
            note+='\nOsobny profil oceny — '+', '.join(r.upper() for r in state['saved_exceptions'])
    host._pz1_share_hint.key='saved_evaluation' if ready else 'clean_percent'
    host._pz1_more_button.configure(state='disabled' if busy else 'normal')
    for action in (host._pz1_create_effects,host._pz1_pick_effects):
        action.configure(state='disabled' if busy else 'normal')
    if ready:
        host._pz1_preset_actions.grid_remove()
    else:
        host._pz1_preset_actions.grid()
        rows = []
        for role in (('train',) if frozen else ROLES):
            active = counts.model(host,role)
            if active and role not in host._pz1_count_errors:
                used, total = effect_counts(active)
                rows.append(f'{role.upper()} {used}/{total}')
        if rows:
            note = EFFECTS['before_quality'] + '   ·   ' + '   ·   '.join(rows) + '\n' + note
    host._pz1_recipe_note.configure(text=note)
    menu=host._pz1_more_menu;menu.delete(0,'end')
    if not ready:
        for role in (None,'val','test'):
            if role and (frozen or role not in exceptions):
                continue
            submenu,var=host._pz1_render_menus[role]
            var.set((exceptions[role] if role else cfg)['render_quality']['supersampling'])
            menu.add_cascade(label=(role.upper()+' · ' if role else '')+EFFECTS['render_quality'],menu=submenu)
    if not frozen and not ready:
        for role in ('val','test'):
            menu.add_command(label=f'{role.upper()} · osobna receptura…',command=lambda r=role:controller.open_config(host,r))
            if role in exceptions:
                menu.add_command(label=f'{role.upper()} · przywróć wspólną recepturę…',command=lambda r=role:link_role(host,r))
    if frozen or state['evaluation']:
        menu.add_command(label='Zapisane VAL i TEST · tylko do odczytu…' if frozen else 'Podgląd receptur oceny…',
                         command=lambda:show_evaluation(host))
    menu.add_separator()
    menu.add_command(label='Użyj istniejących VAL/TEST… (wybierz folder)',command=lambda:controller.pick_saved_synthetic(host))
    menu.add_command(label='Wczytaj zapisaną operację…',command=lambda:controller.resume_synthetic_plan(host))
    if recipe or state['evaluation'] or state.get('result') or getattr(host,'_pz1_procedural_plan',None):
        menu.add_command(label='Rozpocznij nowy dataset',command=lambda:controller.new_synthetic_experiment(host))
