"""Result rules shared by Z2's worker and the final preview merge."""

from ..config import CONFIG
import copy
import json
from pathlib import Path


def remove_vehicle_assistance(annotations) -> int:
    """Remove auxiliary vehicle detections from a new plate-only result.

    Call only on the new result, never on the pre-run rollback snapshot.
    Imported/manual plate geometry and its attributes remain unchanged.
    """
    removed = 0
    for annotation in annotations:
        detections = list(annotation.detections or [])
        retained = [
            detection for detection in detections
            if str(detection.label or "").strip().lower() not in CONFIG.VEHICLE_LABELS
        ]
        removed += len(detections) - len(retained)
        annotation.detections = retained
    return removed


def merge_completed_view(annotations, image_map, previous_state):
    """Keep unprocessed rows before committing the run, outside the Tk thread."""
    previous = list(previous_state.get("annotations") or [])
    if not previous:
        return annotations, image_map
    by_name = {ann.filename.lower(): ann for ann in annotations}
    result, seen = [], set()
    merged_map = dict(previous_state.get("image_map") or {})
    merged_map.update(image_map)
    for old in previous:
        name = old.filename.lower()
        if name in seen:
            continue
        seen.add(name)
        result.append(merge_plate_proposals(old,by_name[name]) if name in by_name else copy.deepcopy(old))
    result.extend(ann for ann in annotations if ann.filename.lower() not in seen)
    return result, merged_map


def merge_plate_proposals(old,predicted):
    """MT assists existing objects; references and identities are never replaced."""
    result=copy.deepcopy(old);used=set()
    for index,value in (getattr(predicted,'mt_roi_attempts',None) or {}).items():
        if 0<=index<len(result.detections):
            result.detections[index].attributes=dict(result.detections[index].attributes or {},mt_roi_attempt=value)
    def overlap(a,b):
        ax,ay,ar,ab=a.bbox;bx,by,br,bb=b.bbox
        inter=max(0,min(ar,br)-max(ax,bx))*max(0,min(ab,bb)-max(ay,by))
        return inter/max(1e-9,min((ar-ax)*(ab-ay),(br-bx)*(bb-by)))
    for prediction in predicted.detections or []:
        if str(prediction.label).lower()!='plate':continue
        candidates=[(overlap(d,prediction),i,d) for i,d in enumerate(result.detections) if str(d.label).lower()=='plate']
        target=(prediction.attributes or {}).get('auto_target_detection_index')
        if target is not None:
            candidates=[v for v in candidates if v[1]==int(target)]
        score,i,match=max(candidates,key=lambda v:v[0]) if candidates else (0,None,None)
        if score>=.5:
            if i in used:continue
            if target is None and sum(v[0]>=.5 for v in candidates)>1:continue
            used.add(i)
            # Store a proposal alongside the reference. This neither changes
            # its geometry nor invalidates an existing external AZ revision.
            from .z2_gt_readiness import plate_geometry_valid
            from ..annotators.plate_roi import needs_pose
            if prediction.polygon and not (getattr(prediction,'geometry',None) or {}).get('bbox_fallback') and (needs_pose(match) or not plate_geometry_valid(match)) and not (match.attributes or {}).get('auto_pose_proposal'):
                match.attributes=dict(match.attributes or {},auto_pose_proposal=json.dumps(prediction.polygon),auto_proposal_confidence=str(prediction.confidence))
                if (prediction.attributes or {}).get('auto_pose_context'):
                    match.attributes['auto_pose_proposal_provenance']=prediction.attributes['auto_pose_context']
        else:
            proposal=copy.deepcopy(prediction)
            proposal.attributes=dict(proposal.attributes or {},auto_proposal='true',annotation_origin='auto_proposal')
            result.detections.append(proposal)
    return result


def accept_selected_proposal(host):
    editable=getattr(host,'_preview_is_editable',None)
    if callable(editable) and not editable():return False
    ann=host._get_preview_annotation()
    if ann is None:return
    index=host._get_selected_plate_index_for_ann(ann)
    plates=host._get_plate_detections(ann)
    if index is None or index>=len(plates):return
    plate=plates[index];attrs=dict(plate.attributes or {})
    raw=attrs.get('source_pose_proposal') or attrs.get('auto_pose_proposal')
    if not raw and attrs.get('auto_proposal')!='true':
        host._update_preview_edit_status('Aktywna tablica nie ma propozycji Pose.');return False
    push=getattr(host,'_push_preview_history_snapshot',None)
    if callable(push):push(ann,lightweight_plate_edit=True)
    from ..pose_geometry import finalize_manual_geometry,hydrate_stored_geometry
    if not isinstance(getattr(plate,'geometry',None),dict):
        hydrate_stored_geometry(plate,image_size=(ann.width,ann.height))
    quad=plate.polygon
    if raw:
        quad=json.loads(raw)
        attrs.setdefault('geometry_before_pose_acceptance',json.dumps(dict(bbox=plate.bbox,polygon=plate.polygon,geometry=plate.geometry)))
    if attrs.get('source_pose_proposal'):
        attrs['accepted_source_pose_proposal']=attrs['source_pose_proposal']
    attrs.pop('source_pose_proposal',None);attrs.pop('auto_pose_proposal',None);attrs.pop('auto_proposal',None)
    attrs.update(manually_edited='true',pose_proposal_accepted='true')
    plate.attributes=attrs
    finalize_manual_geometry(plate,quad,image_size=(ann.width,ann.height))
    host._mark_preview_image_dirty(ann,refresh_list=False,refresh_row=True)
    host._refresh_preview_canvas(refresh_chrome=False)
    host._schedule_preview_post_interaction_refresh(delay_ms=300)
    save=getattr(host,'_schedule_preview_autosave',None)
    if callable(save):save(status_message='Zapisano przyjętą propozycję Pose.')
    return True


def accept_selected_proposal_shortcut(host,event=None):
    if not host._preview_shortcuts_enabled(event,allow_when_fullscreen=True):return None
    widget=getattr(event,'widget',None)
    if widget is not None and widget.winfo_class() in {'Entry','TEntry','Text','TCombobox','Spinbox','TSpinbox'}:return None
    if int(getattr(event,'state',0) or 0)&(0x4|0x8|0x20000):return None
    if host._preview_shortcut_is_duplicate(event,'preview-accept-pose-proposal'):return 'break'
    if getattr(host,'_preview_draw_mode',False) or getattr(host,'_preview_drag_state',None) is not None:
        host._update_preview_edit_status('Dokończ edycję ramki przed przyjęciem propozycji Pose.');return 'break'
    accept_selected_proposal(host)
    return 'break'


def protected_view_bundle(previous_state, protected_names, *, build_manual_override=None):
    """Preserve reviewed images, but only manual shapes in unfinished edits."""
    paths = {str(name).lower(): path for name, path in (previous_state.get("image_map") or {}).items()}
    input_dir = previous_state.get("input_dir")
    approved = {str(name).lower() for name in previous_state.get("approved_filenames", ())}
    bundle = {}
    for ann in previous_state.get("annotations") or []:
        name = ann.filename.lower()
        if name not in protected_names:
            continue
        path = paths.get(name)
        if path is None and input_dir:
            path = Path(input_dir) / ann.filename
        if path is not None:
            is_approved = bool(getattr(ann, "_approved_for_training", False) or name in approved)
            if not is_approved and build_manual_override is not None:
                # Match the persisted manual-overlay policy. Protecting an
                # entire edited image also kept stale auto detections alive.
                preserved = build_manual_override(ann)
            elif is_approved and not getattr(ann, "_approved_for_training", False):
                preserved = copy.deepcopy(ann)
                preserved._approved_for_training = True
            else:
                preserved = ann
            bundle[ann.filename] = (preserved, Path(path))
    return bundle


def vehicle_assistance_visible(owner) -> bool:
    """Imported vehicle geometry is auxiliary; the active choice controls it."""
    if getattr(owner, "_manual_xml_template_enabled", lambda: False)():
        return bool(getattr(owner, "_manual_vehicle_assist_enabled", lambda: False)())
    return getattr(owner, "_get_auto_vehicle_choice", lambda: "skip")() == "use"
