"""Z2 source handoff using native PhotoReference and Sortownia projects."""
from __future__ import annotations

from copy import copy,deepcopy
from datetime import datetime
import hashlib,json,shutil,sys,uuid
from pathlib import Path

from ..gt_pack import _atomic_write_json
from ..registry.source_purpose import current_store
from . import photo_material,photo_reference as photo,scene_classification


def merge_reserved_reference(target, source):
    """Merge SHA-compatible native states, retaining every other scene/history."""
    incoming=source.reference();previous=target.reference(create=True)
    adapted=copy(target)
    adapted.predictions_exposed=previous.predictions_exposed or incoming.predictions_exposed
    adapted.annotation_protocol=photo.ASSISTED_PROTOCOL if adapted.predictions_exposed else previous.annotation_protocol
    ref=object.__new__(photo.PhotoReference)
    ref.material=adapted;ref.path=target.default_output;ref._disk_sha=photo.digest(ref.path)
    ref.annotation_protocol=adapted.annotation_protocol;ref.predictions_exposed=adapted.predictions_exposed
    ref.data=deepcopy(previous.data);changed=deepcopy(previous.data)
    changed.update(schema=photo.SCHEMA_V3,annotation_protocol=ref.annotation_protocol,predictions_exposed=ref.predictions_exposed)
    mapping={row['source_file_sha256']:key for key,row in target.images.items()};copied=0
    for key,row in source.images.items():
        dest=mapping.get(row['source_file_sha256'])
        if dest is None:continue
        if any(row.get(f)!=target.images[dest].get(f) for f in photo_material.IDENTITY_FIELDS):raise ValueError('Niezgodna geometria źródłowa przekazywanego GT.')
        source.verify(key);target.verify(dest)
        state=incoming.state(key)
        if state['presence']=='UNRESOLVED':continue
        review=changed['reviews'].setdefault(dest,dict(cursor=0,timeline=[],versions={}))
        version='z2-'+uuid.uuid4().hex
        review['versions'][version]=dict(state=deepcopy(state),action='COPY_ACCEPTED_Z2_BY_SOURCE_SHA',annotation_protocol=incoming.annotation_protocol,predictions_exposed=incoming.predictions_exposed,source_reference_sha256=photo.digest(incoming.path))
        review['timeline']=review['timeline'][:review['cursor']+1]+[version] if review['timeline'] else [version]
        review['cursor']=len(review['timeline'])-1;copied+=1
    if copied:ref._save(changed,next(iter(target.order)),'MERGE_EXISTING_REFERENCE_BY_SHA')
    return copied


def publish_z2_selection(annotations, *, destination, workspace, negatives=(), image_paths=None):
    """Copy already supplied annotations; never infer or invent missing text."""
    workspace=Path(workspace);policy=current_store(workspace)
    annotations=list(annotations);negative_names=set(negatives)
    root=photo_material.storage_root()/('z2_'+uuid.uuid4().hex[:10])
    images=root/'photographs';images.mkdir(parents=True,exist_ok=False)
    sources={};bindings={}
    for ann in annotations:
        path=Path((image_paths or {}).get(ann.filename) or getattr(ann,'image_path',ann.filename));sha=photo.digest(path)
        if destination=='test':policy.reserve([sha],track='Z2_RESERVED_TEST')
        if sha in sources:continue
        target=images/(sha+path.suffix.lower());shutil.copy2(path,target)
        if photo.digest(target)!=sha:raise ValueError('Niezgodna kopia fotografii.')
        sources[sha]=ann
        bindings[ann.filename]=sha
    material=photo_material.DirectoryMaterial.select(images,store=root/'m',remember_recent=False)
    adapted=copy(material);adapted.annotation_protocol=photo.ASSISTED_PROTOCOL;adapted.predictions_exposed=True
    ref=photo.PhotoReference(adapted);data=deepcopy(ref.data);data['schema']=photo.SCHEMA_V3
    for key in material.order:
        sha=material.images[key]['source_file_sha256'];ann=sources[sha]
        plates=[d for d in ann.detections if d.label.lower()=='plate']
        if ann.filename in negative_names:
            if plates:raise ValueError('Fotografia z ramkami tablicy nie może zostać potwierdzona jako negatyw.')
            state=dict(presence='NO_PLATES',objects=[])
        else:
            state=dict(presence='PRESENT' if plates else 'UNRESOLVED',objects=[])
            for index,det in enumerate(plates):
                attrs=deepcopy(det.attributes or {});quad=deepcopy(det.polygon)
                obj=dict(object_id='PGT:'+str(attrs.get('plate_annotation_id') or sha[:20]+'_'+str(index)),quad=quad,gt_text='',text_exclusion_reason='',geometry_exclusion_reason='',source_z2_attributes=attrs)
                if quad is None:raise ValueError('Brak narożników: uzupełnij anotację przed przekazaniem GT.')
                photo._explicit_geometry(obj)
                text=str(attrs.get('ground_truth_text') or '').strip();origin=str(attrs.get('ground_truth_source') or '').lower()
                if text and origin in {'manual_z2','manual','cvat','manual_reference','manual_confirmed','gt_pack'}:
                    obj.update(gt_text=text,text_state='FULL_TEXT')
                # Missing or filename-derived text remains explicitly unresolved.
                state['objects'].append(obj)
        state['available_character_references']=policy.character_references(sha)
        data['reviews'][key]=dict(cursor=0,timeline=['z2'],versions=dict(z2=dict(state=state,action='COPY_SAVED_Z2_ANNOTATIONS',annotation_protocol=photo.ASSISTED_PROTOCOL,predictions_exposed=True)))
    ref._save(data,material.order[0],'COPY_SAVED_Z2_ANNOTATIONS_NO_MODEL_EXECUTION')
    _atomic_write_json(images/'.alpr_material.json',dict(schema='alpr.photo_material_location.v1',material_directory=str(material.directory),material_sha256=photo.digest(material.sort_path)))
    for sha in sources:policy.assign(sha,destination)
    if destination=='test':
        for directory in policy.reserved_materials(sources):merge_reserved_reference(photo_material.DirectoryMaterial(directory),material)
    return material


def sorter_project(material, *, workspace, name='Materiał z Z2', purpose='classification'):
    """Prepare only the explicitly routed photos, preserving native GT bindings."""
    from . import sorter_bridge
    checkout=sorter_bridge.default_checkout();sys.path.insert(0,str(checkout))
    from alpr_eval_sorter.session import SortingSession
    from alpr_eval_sorter.project import Project,session_metadata
    output=photo_material.storage_root()/('sorter_'+uuid.uuid4().hex[:10])
    catalog=scene_classification.Store(material).data['tag_catalog']
    session=SortingSession.scan(material.root,output,[],selection_mode='multilabel',tags=catalog or None,selection_target=len(material.order),material_origin='original',material_purpose=purpose)
    try:
        if purpose=='classification':
            for index in session.pool:session.assign(session.buckets[0],index=index)
        session.flush()
        setup,binding=session_metadata(output)
        project_path=output/'material.sortownia.json'
        project=Project.create(project_path,lambda error:None,setup=setup,binding=binding,display_name=name)
        project.close()
    finally:session.close()
    return project_path
