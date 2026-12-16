"""Explicit preparation, saved-result and TRAIN-extension states for PZ1."""
from pathlib import Path
from . import z4_image_counts as image_counts
from ..training.pz1_composition import balance_rows
from ..training.pz1_procedural_plan import clone
from ..training.train_composition import read_json
from ..training.pz1_material_recipe import from_plan,recipe_for


def stored_roles(receipt):
    return {job['role']:clone(job['config']) for job in receipt['allocation']['jobs']}


def is_ready(host):
    return getattr(host,'_pz1_protocol_state',{}).get('phase')=='ready'


def recorded_balance(receipt):
    """Only reconstruct a completed operation from its recorded accepted outputs."""
    revision=bool(receipt['plan']['evaluation'].get('reuse_from'))
    jobs=receipt['jobs'][-1:] if revision else receipt['jobs']
    if revision and not receipt.get('val_test_unchanged'):return None
    expected={'train'} if revision else set(image_counts.ROLES)
    if len(jobs)!=len(expected) or {job['role'] for job in jobs}!=expected:return None
    before={r:receipt['counts'][r] for r in image_counts.ROLES}
    requested=dict.fromkeys(image_counts.ROLES,0)
    for job in jobs:
        role=job['role'];account=job['accounting']
        added=account.get('accepted_outputs');limit=account.get('planned_requests')
        if type(added) is not int or type(limit) is not int or not 0<=added<=limit:return None
        if added>before[role] or (not revision and added!=before[role]):return None
        before[role]-=added
        requested[role]=limit
    return dict(existing=before,requested=requested)


def remember(host,path,counts,execution):
    state=host._pz1_protocol_state
    execution=execution or read_json(Path(path)/'pz1_train_composition.json')
    before=execution.get('train_before',{})
    after=execution.get('train_after',{})
    requested=execution.get('plan',{}).get('goals',{})
    state['last_balance']=dict(rows=balance_rows(before,requested,after),path=str(path),
        goal_status=execution.get('goal_status','NOT_REQUESTED')) if after else None
    if execution.get('plan',{}).get('procedural'):
        state['last_train_config']=clone(execution['plan']['procedural']['config'])
        if state['protocol']!='synthetic_experiment':
            state['last_real_source_config']=clone(state['last_train_config'])
    state['phase']='ready';state.pop('extension_base',None)
    state.pop('operation_counts',None)
    state.pop('recorded_balance',None)
    # Fulfilled requests are history. New goals must be explicitly applied.
    host._pz1_class_goals=None
    if state['protocol']=='synthetic_experiment':
        from ..training.pz1_protocol import EXPERIMENT_FILE
        receipt=read_json(Path(path)/EXPERIMENT_FILE)
        if receipt:
            if all(receipt['counts'].get(r)==counts.get(r) for r in image_counts.ROLES):
                state['recorded_balance']=recorded_balance(receipt)
            state['saved_roles']=stored_roles(receipt)
            state['saved_stats']=clone(receipt.get('population_stats',{}))
            state['saved_exceptions']=list(receipt.get('evaluation_exceptions',
                from_plan(receipt['plan'])['exceptions']))
            state['last_train_config']=clone(recipe_for(from_plan(receipt['plan']),'train'))
            state['material_recipe']=dict(shared=clone(state['last_train_config']),exceptions={})
            state.pop('legacy_recipe',None)
            active=receipt['jobs'][-1:] if receipt['plan']['evaluation'].get('reuse_from') else receipt['jobs']
            state['operation_counts']={job['role']:{k:job['accounting'][k] for k in (
                'planned_requests','processed_requests','accepted_outputs','rejected_requests')} for job in active}
        for role in image_counts.ROLES:image_counts.set_value(host,role,0)


def begin_extension(host):
    from .z4_procedural_plan import ready_result,current_binding
    if host._step4_has_active_operation() or getattr(host,'_pz1_procedural_editing',False):return
    result=ready_result(host)
    if not result:return
    state=host._pz1_protocol_state;previous=clone(result)
    goals=getattr(host,'_pz1_class_goals',None)
    goals=clone(goals) if goals and goals.get('reference_dataset')==previous['path'] else None
    state['result']=None;state['phase']='extend'
    host._pz1_procedural_plan=None
    if state.get('last_real_source_config') and state['protocol']!='synthetic_experiment':
        host._pz1_count_templates['train']=clone(state['last_real_source_config'])
    # A new TRAIN revision has its own policy. Never rewrite a saved evaluation or resume plan.
    template = (state.get('material_recipe',{}).get('shared') if state['protocol']=='synthetic_experiment'
                else host._pz1_count_templates.get('train'))
    if template:
        from dataclasses import asdict
        from ..synthetic_plates.render import GeometryPolicy, qualification_policy_from_record, qualification_policy_record
        previous_policy = qualification_policy_from_record(template.get('qualification_policy'))
        template['qualification_policy'] = qualification_policy_record(GeometryPolicy(**asdict(previous_policy)))
    image_counts.reset(host)
    host.split_aug_extra_var.set('0')
    if state['protocol']!='synthetic_experiment':host.split_src_var.set(previous['path'])
    state['extension_base']=previous;state['phase']='extend'
    state['notice']='Ustaw liczbę dodawanych obrazów. Zapisany dataset i VAL/TEST pozostają bez zmian.'
    if goals:goals['binding']=current_binding(host,host._resolve_dataset_split_inputs())
    host._pz1_class_goals=goals
    host._refresh_dataset_split_cta_state()


def primary_action(host):
    if is_ready(host):begin_extension(host)
    else:host._split_dataset_thread()


def preview_result(host):
    from .z4_procedural_plan import ready_result
    from .z4_dataset_preview import open_yolo_dataset_preview
    result=ready_result(host)
    if result:open_yolo_dataset_preview(host,Path(result['path']))
