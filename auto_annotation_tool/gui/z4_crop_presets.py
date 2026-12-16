"""Photo-crop side of the PZ1 selector. Only the TRAIN budget belongs to this editor."""
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox

from ..training import dataset_augmentation as api
from ..training.pz1_protocol import real_train_origins
from .z4_pz1_copy import EFFECTS as E


def sources(root, prepared, metadata):
    """Use the same lineage exclusion as production, even for small pools."""
    root=Path(root).resolve()
    if root.is_file():
        root=root.parent
    if prepared:
        originals=real_train_origins(root)
        return [root/name for name,origin in originals.items() if origin=='original']
    from ..training.train_composition import read_json
    generated={(root/r["image"]).resolve() for r in
               read_json(root/'augmentation_manifest.json').get("generated_files",[])}
    result=[]
    for row in metadata.get("items",[]):
        if (row.get('reference_only') or row.get('procedural_root') or row.get('material_origin')=='synthetic'
                or row.get('origin') in ('AUG_REAL','AUG_SYNTH','SYNTH_GENERATED')
                or row.get('split') in ('val','test') or not row.get('image_path')):
            continue
        path=(root/row['image_path']).resolve()
        if path.is_relative_to(root) and path not in generated:
            result.append(path)
    return result


def entries(raw,path,signature):
    from .z4_effect_picker import Entry
    from .z4_plate_scene_ui import frame_rain_rows, PlateSceneProfile, FRAME_RAIN
    data=raw.get('profile',raw)
    if (not isinstance(data,dict) or data.get('task_target')!='char' or 'scene_version' in data
            or not any(k in data for k in ('brightness_limit','randomness_mode','sample_size'))):
        raise ValueError(E['preset_bad_file'])
    profile=api.augmentation_profile_from_mapping(raw,target='char')
    review=frame_rain_rows(profile)
    if review:
        defaults=PlateSceneProfile()
        def retain(d):
            return {k:retain(v) if isinstance(v,dict) else v for k,v in d.items() if k not in FRAME_RAIN}
        profile=replace(profile,manual_randomness=retain(profile.manual_randomness),
                        **{k:getattr(defaults,k) for k in FRAME_RAIN}).normalized()
    return [Entry(raw.get('name') or path.stem,path,profile,review,signature)]


def open_effects(host,create):
    from .z4_augmentation_modal import ask_step4_augmentation_profile
    from .z4_procedural_plan import current_binding, invalidate_result
    from ..training.pz1_effect_presets import normalize
    from ..training.pz1_image_count import image_count
    state=host._pz1_protocol_state
    if (host._step4_has_active_operation() or state.get('phase')=='ready'
            or getattr(host,'_pz1_procedural_editing',False)):
        return
    try:
        info=host._resolve_dataset_split_inputs()
        bound=current_binding(host,info)
        samples=host._get_step4_augmentation_preview_images('char')
        if not samples:
            raise ValueError(info.get('parent_reason') or E['missing_quality'])
        n=image_count(host.split_aug_extra_var.get())
        profile=host._get_step4_augmentation_profile('char')
        if create:
            profile=api.AugmentationProfile(task_target='char',randomness_mode='fixed').normalized()
        if not hasattr(host,'_pz1_crop_files'):host._pz1_crop_files=set()
        files=host._pz1_crop_files
        draft=dict(crop_mode=True,scope='Augmentacje wycinków · TRAIN',role='train',counts={'train':n},
                   create_preset=create,open_picker=not create,files=files,
                   effect_presets=state.get('crop_presets',[]),clean_percent=100,variants=1)
        result=ask_step4_augmentation_profile(host.frame,target='char',profile=profile,
            sample_images=samples,procedural_settings=draft,sample_pool_limit=len(samples),
            install_callback=lambda:host._install_step4_albumentations_dependency('char'))
        if result is None or create:return
        if current_binding(host,host._resolve_dataset_split_inputs())!=bound:
            raise ValueError(E['file_changed'])
        count=image_count(draft['requested_counts']['train'])
        if count>100000:
            raise ValueError(E['preset_invalid'])
        state['crop_presets']=normalize(draft['effect_presets'],crops=True) if draft['effect_presets'] else []
        host.split_aug_extra_var.set(str(count))
        invalidate_result(host)
        host._refresh_dataset_split_cta_state()
    except (ValueError,OSError,RuntimeError,KeyError) as exc:
        messagebox.showwarning(E['effect_name'],str(exc),parent=host.frame)
