"""One editable image count per procedural role, projected into existing plans."""
from dataclasses import asdict
import tkinter as tk
from ..training.pz1_image_count import image_count, fit_image_count
from ..training.pz1_procedural_plan import clone,create_plan,planned_requests,fingerprint
from ..workflow_context import resolve_work_context
from ..training.pz1_material_recipe import materialize

ROLES=('train','val','test')


def default_config(host):
    # New procedural images start without effects. Loaded drafts retain their settings.
    from .synthetic_plate_generator import default_plan_config
    template=default_plan_config(host)
    template['clean_percent']=100
    return template


def initialize(host):
    host._pz1_image_counts={r:tk.StringVar(master=host.frame,value='0') for r in ROLES}
    host._pz1_count_templates={};host._pz1_count_keys={};host._pz1_count_errors={}
    host._pz1_count_dirty=set();host._pz1_count_last={};host._pz1_count_sync=False
    host._pz1_count_committed={r:'0' for r in ROLES}
    for role,var in host._pz1_image_counts.items():
        var.trace_add('write',lambda *args,r=role:changed(host,r))


def set_value(host,role,value):
    host._pz1_count_sync=True
    try:host._pz1_image_counts[role].set(str(value))
    finally:host._pz1_count_sync=False
    host._pz1_count_committed[role]=str(value)


def frozen(host,role):
    return role!='train' and bool(host._pz1_protocol_state['evaluation'].get('reuse_from'))


def changed(host,role):
    if host._pz1_count_sync:return
    if (host._step4_has_active_operation() or getattr(host,'_pz1_procedural_editing',False) or frozen(host,role)
            or host._pz1_protocol_state.get('phase')=='ready'):
        set_value(host,role,host._pz1_count_committed.get(role,'0'));return
    host._pz1_count_dirty.add(role)
    if host._pz1_protocol_state['protocol']=='synthetic_experiment':
        ensure_recipe(host)
        host._pz1_protocol_state.pop('legacy_recipe',None)
    from .z4_procedural_plan import invalidate_result
    invalidate_result(host)
    host._refresh_dataset_split_cta_state()


def model(host,role):
    if role=='train':
        plan=getattr(host,'_pz1_procedural_plan',None)
        return plan['config'] if plan else None
    return host._pz1_protocol_state['evaluation'].get(role)


def adopt_models(host):
    if not hasattr(host,'_pz1_image_counts'):return
    state=host._pz1_protocol_state
    if state['protocol']=='synthetic_experiment' and state.get('phase')=='ready':
        return
    for role in ROLES:
        if role in host._pz1_count_dirty:continue
        if frozen(host,role):
            set_value(host,role,0);continue
        cfg=model(host,role);key=fingerprint(cfg) if cfg else None
        if key==host._pz1_count_keys.get(role):continue
        host._pz1_count_keys[role]=key
        if cfg:
            n=planned_requests(cfg)
            if state['protocol']!='synthetic_experiment':
                host._pz1_count_templates[role]=clone(cfg);host._pz1_count_last[role]=n
            set_value(host,role,n)
        elif not state.get('result'):
            set_value(host,role,0)
        host._pz1_count_errors.pop(role,None)


def synchronize(host,info):
    if not hasattr(host,'_pz1_image_counts'):return
    adopt_models(host)
    roles=ROLES if host._pz1_protocol_state['protocol']=='synthetic_experiment' else ('train',)
    for role in roles:
        if role not in host._pz1_count_dirty:continue
        try:
            n=image_count(host._pz1_image_counts[role].get())
            if frozen(host,role):raise ValueError('Zapisane VAL/TEST pozostają bez zmian.')
            if n==0:
                if role=='train':host._pz1_procedural_plan=None
                else:host._pz1_protocol_state['evaluation'].pop(role,None)
                host._pz1_count_keys[role]=None
            else:
                if not info.get('ok'):continue  # Keep the explicit request until a source is chosen.
                from .z4_procedural_plan import current_binding
                bound=current_binding(host,info)
                if host._pz1_protocol_state['protocol']=='synthetic_experiment':
                    fitted=materialize(ensure_recipe(host),role,n)
                else:
                    template=host._pz1_count_templates.get(role) or model(host,role) or default_config(host)
                    template=clone(template);template['context']=asdict(resolve_work_context(host))
                    from ..training.pz1_effect_presets import for_role
                    fitted=fit_image_count(for_role(template,role,n),n)
                    host._pz1_count_templates.setdefault(role,template)
                candidate=create_plan(fitted,bound)
                if role=='train':host._pz1_procedural_plan=candidate
                else:
                    evaluation=host._pz1_protocol_state['evaluation'];evaluation[role]=candidate['config']
                    if 'minimum_accepted' in evaluation:evaluation['minimum_accepted'][role]=n
                host._pz1_count_keys[role]=fingerprint(candidate['config'])
                if host._pz1_protocol_state['protocol']!='synthetic_experiment':host._pz1_count_last[role]=n
            host._pz1_count_committed[role]=str(n)
            host._pz1_count_errors.pop(role,None);host._pz1_count_dirty.discard(role)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            host._pz1_count_errors[role]=f'{role.upper()}: {exc}'
    for role in roles:
        if role in host._pz1_count_errors:raise ValueError(host._pz1_count_errors[role])


def ensure_recipe(host):
    state=host._pz1_protocol_state
    if 'material_recipe' not in state:
        template=model(host,'train') or default_config(host)
        # Older drafts may contain only one configured evaluation role.
        # Keep its original proportions even when no TRAIN exists yet.
        separate={r:clone(model(host,r)) for r in ('val','test') if model(host,r)}
        state['material_recipe']=dict(shared=clone(template),exceptions=separate)
    return state['material_recipe']


def accept_recipe(host,config,bound,*,role=None,requested=None,link=False,requested_counts=None):
    """Validate all linked roles before committing a single local draft."""
    state=host._pz1_protocol_state
    frozen_eval=bool(state['evaluation'].get('reuse_from'))
    if state.get('phase')=='ready' or (frozen_eval and role not in (None,'train')):
        raise ValueError('Zapisane zbiory są tylko do odczytu.')
    recipe=clone(ensure_recipe(host))
    if role is None or frozen_eval:
        recipe['shared']=clone(config)
    elif link:
        recipe['exceptions'].pop(role,None)
    else:
        recipe['exceptions'][role]=clone(config)
    roles=('train',) if frozen_eval else ROLES
    requested_counts = requested_counts or {}
    editable = {r for r in roles if (r==role if role else r not in recipe['exceptions'])}
    if set(requested_counts)-editable:
        raise ValueError('Zapisane zbiory są tylko do odczytu.')
    fitted={}
    for r in roles:
        if role and r!=role:continue
        if role is None and r in recipe['exceptions']:continue
        try:
            fallback=requested if requested is not None and r==(role or 'train') else host._pz1_image_counts[r].get()
            count=image_count(requested_counts.get(r,fallback))
            if not count and any(x['counts'].get(r) for x in config.get('effect_presets',())):
                raise ValueError('Presetom przypisano więcej obrazów niż zaplanowano.')
            fitted[r]=(count,create_plan(materialize(recipe,r,count),bound) if count else None)
        except ValueError as exc:
            raise ValueError(f'{r.upper()} — {exc}') from exc
    state['material_recipe']=recipe
    state.pop('legacy_recipe',None)
    for r,(n,plan) in fitted.items():
        if r=='train':host._pz1_procedural_plan=plan
        else:
            if plan:state['evaluation'][r]=plan['config']
            else:state['evaluation'].pop(r,None)
            if 'minimum_accepted' in state['evaluation']:state['evaluation']['minimum_accepted'][r]=n
        host._pz1_count_keys[r]=fingerprint(plan['config']) if plan else None
        host._pz1_count_dirty.discard(r);host._pz1_count_errors.pop(r,None)
        set_value(host,r,n)


def accept_config(host,role,config,requested,bound,initial=None):
    """Apply is the only commit point for the generator's local draft."""
    n=image_count(requested)
    # Preserve the user's original proportions when opening and applying an
    # unchanged fitted recipe; editing the recipe explicitly replaces them.
    from ..training.pz1_effect_presets import for_role
    if not n and config.get('effect_presets'):
        raise ValueError('Presetom przypisano więcej obrazów niż zaplanowano.')
    cfg=fit_image_count(for_role(config,role,n),n) if n else config
    candidate=create_plan(cfg,bound)  # Existing normalization/QC policy contract.
    if initial is None or config!=initial or role not in host._pz1_count_templates:
        host._pz1_count_templates[role]=clone(config)
    if role=='train':host._pz1_procedural_plan=candidate if n else None
    else:
        evaluation=host._pz1_protocol_state['evaluation']
        if n:evaluation[role]=candidate['config']
        else:evaluation.pop(role,None)
        if 'minimum_accepted' in evaluation:
            if n:evaluation['minimum_accepted'][role]=n
            else:evaluation['minimum_accepted'].pop(role,None)
    host._pz1_count_keys[role]=fingerprint(candidate['config']) if n else None
    host._pz1_count_errors.pop(role,None);host._pz1_count_dirty.discard(role)
    if n:host._pz1_count_last[role]=n
    set_value(host,role,n)


def toggle_train(host):
    if hasattr(host,'_pz1_pool'):host._pz1_pool.set('plates')
    if not host._pz1_proc_enabled.get():host._pz1_image_counts['train'].set('0')
    else:
        n=host._pz1_count_last.get('train') or planned_requests(host._pz1_count_templates.get('train') or default_config(host))
        host._pz1_image_counts['train'].set(str(n))


def reset(host,*,all_roles=False):
    if not hasattr(host,'_pz1_image_counts'):return
    for role in ROLES if all_roles else ('train',):
        set_value(host,role,0);host._pz1_count_keys[role]=None
        host._pz1_count_errors.pop(role,None);host._pz1_count_dirty.discard(role)
    host._pz1_protocol_state.pop('submitted_counts',None)


def request_counts(host):
    out={}
    for role,var in host._pz1_image_counts.items():
        try:out[role]=image_count(var.get())
        except ValueError:out[role]=None
    if host._pz1_protocol_state['protocol']!='synthetic_experiment':
        try:real=image_count(host.split_aug_extra_var.get())
        except ValueError:real=None
        out['train']=out['train']+real if out['train'] is not None and real is not None else None
        out['val']=out['test']=0
    elif host._pz1_protocol_state['evaluation'].get('reuse_from'):out['val']=out['test']=0
    return out


def submit(host,info):
    if not hasattr(host,'_pz1_image_counts'):return
    state=host._pz1_protocol_state
    if state['protocol']=='synthetic_experiment':
        baseline=dict(state.get('frozen_counts',{})) if state['evaluation'].get('reuse_from') else dict.fromkeys(ROLES,0)
    else:
        baseline=dict(info.get('counts') or {})
        if state['protocol']=='synthetic_train_real_evaluation':baseline['train']=info.get('active_synthetic_train_count')
    state['submitted_counts']=dict(existing=baseline,requested=request_counts(host))
