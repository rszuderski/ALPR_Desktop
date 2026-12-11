#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kontrolowany zapis trwałej rewizji AZ z jednego rekordu PZ2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .az_registry import AZRegistry
from .az_revision_store import AZRevisionStore, AZRevisionWriteResult
from .pz2_az_adapter import derive_pz2_revision_context, pz2_metadata_to_az_payload


@dataclass(frozen=True)
class PZ2RevisionSaveResult:
    revision: AZRevisionWriteResult
    source_kind: str
    trust_state: str
    source_status: str
    effective_status: str


def choose_external_az_version(registry, metadata, plate_id, *, project_id):
    """Version choice is one native registry transaction; retain both revisions."""
    import copy
    from ..gui.z3_review_runtime import accept_external_character_reference
    selection=metadata[plate_id].get('annotation_selection') or {}
    if selection.get('requires_version_selection') or selection.get('active') is False:
        object_id=selection['object_id']
        changed={k:copy.deepcopy(v) for k,v in metadata.items() if (v.get('annotation_selection') or {}).get('object_id')==object_id}
        candidates=list(changed) if selection.get('active') is False and not selection.get('requires_version_selection') else [k for k,v in changed.items() if (v.get('annotation_selection') or {}).get('requires_version_selection')]
        if len(candidates)<2 or plate_id not in candidates:raise ValueError('Brak konfliktu wersji obiektu.')
        if len({v.get('source_file_sha256') for v in changed.values()})!=1:raise ValueError('Różne SHA fotografii w konflikcie obiektu.')
        registry.initialize()
        with registry.database.transaction() as connection:
            for key,data in changed.items():
                binding=connection.execute('SELECT az_revision_id FROM project_crop_az WHERE project_id=? AND crop_id=?',(project_id,data['crop_id'])).fetchone()
                if not binding or binding['az_revision_id']!=data['az_reuse']['az_revision_id']:raise ValueError('Zmieniona rewizja AZ. Otwórz ponownie PZ2.')
                active=key==plate_id
                data['annotation_selection'].update(active=active,selected_crop=plate_id,requires_version_selection=False,operator_choice=True)
                data['az_version_choice']=dict(selected=plate_id,candidates=candidates,object_id=object_id)
                status=('approved' if (data.get('gold_state') or {}).get('approved') else 'accepted_external_reference') if active else 'superseded_by_reference'
                data['az_reuse']['effective_status']=status
                connection.execute('UPDATE project_crop_az SET effective_status=? WHERE project_id=? AND crop_id=?',(status,project_id,data['crop_id']))
        return changed
    candidates=(metadata[plate_id].get('az_version_conflict') or {}).get('candidates',[])
    if len(candidates)<2 or plate_id not in candidates:raise ValueError('Brak konfliktu wersji AZ.')
    changed={key:copy.deepcopy(metadata[key]) for key in candidates}
    registry.initialize();store=AZRevisionStore(registry.database)
    with registry.database.transaction() as connection:
        rasters=set()
        for key,data in changed.items():
            binding=connection.execute('SELECT az_revision_id FROM project_crop_az WHERE project_id=? AND crop_id=?',(project_id,data['crop_id'])).fetchone()
            if not binding or binding['az_revision_id']!=data['az_reuse']['az_revision_id']:raise ValueError('Rewizja AZ zmieniła się. Otwórz ponownie PZ2.')
            artifact=connection.execute('SELECT a.sha256 FROM crop_artifacts c JOIN image_artifacts a USING(artifact_id) WHERE c.crop_id=? AND c.is_primary=1',(data['crop_id'],)).fetchone()
            if not artifact:raise ValueError('Brak rastra wersji AZ.')
            rasters.add(artifact['sha256'])
        if len(rasters)!=1:raise ValueError('Wersje AZ nie odnoszą się do identycznego rastra.')
        for key,data in changed.items():
            data.pop('az_version_conflict',None)
            data['az_version_choice']=dict(selected=plate_id,candidates=candidates)
            selected=key==plate_id
            data.setdefault('gold_state',{}).update(approved=False,candidate=False,excluded=not selected,
                excluded_reason='' if selected else 'alternate_AZ_version')
            data['status']='perfect' if selected else 'needs_fix'
            revision=store.save_revision(crop_id=data['crop_id'],payload=pz2_metadata_to_az_payload(data),
                source_kind='recovered_reference_version_choice',trust_state='accepted_external_reference' if selected else 'excluded_alternate_version',
                source_status=data['status'],bind_project_id=project_id,effective_status='accepted_external_reference' if selected else 'excluded',connection=connection)
            data['az_reuse'].update(az_revision_id=revision.az_revision_id,payload_sha256=revision.payload_sha256,
                effective_status='accepted_external_reference' if selected else 'excluded',requires_review=False)
            if selected:accept_external_character_reference(data,revision_id=revision.az_revision_id,payload_sha256=revision.payload_sha256,provider='recovered')
    return changed


def save_pz2_revision(
    registry: AZRegistry,
    data: Mapping[str, Any],
    *,
    project_id: str | None = None,
    iteration_num: int | None = None,
) -> PZ2RevisionSaveResult:
    """Zapisz semantyczny stan PZ2 jako rewizję AZ.

    Wymiary cropa są brane z plate_crops, czyli z kontraktu PZ1/AZ003,
    a nie z efemerycznego stanu renderera GUI.
    """
    if not isinstance(data, Mapping):
        raise TypeError("PZ2 metadata row musi być mapowaniem.")

    crop_id = str(data.get("crop_id") or "").strip()
    if not crop_id:
        raise ValueError("Brak crop_id. Rekord musi pochodzić z AZ003C.")

    registry.initialize()
    with registry.database.read_connection() as connection:
        crop = connection.execute(
            """
            SELECT crop_id, identity_sha256, width, height
            FROM plate_crops
            WHERE crop_id = ?
            """,
            (crop_id,),
        ).fetchone()

    if crop is None:
        raise ValueError(f"Nieznany crop_id: {crop_id}")

    width = int(crop["width"] or 0)
    height = int(crop["height"] or 0)
    if width <= 0 or height <= 0:
        raise ValueError(
            f"Crop {crop_id} nie ma poprawnych wymiarów w plate_crops."
        )

    metadata_identity = str(
        data.get("crop_identity_sha256") or ""
    ).strip().lower()
    registry_identity = str(crop["identity_sha256"] or "").strip().lower()
    if metadata_identity != registry_identity:
        raise ValueError(
            "crop_identity_sha256 metadata PZ2 nie odpowiada plate_crops."
        )

    payload = pz2_metadata_to_az_payload(
        data,
        image_width=width,
        image_height=height,
    )
    context = derive_pz2_revision_context(data)

    normalized_project_id = str(project_id or "").strip() or None
    normalized_iteration = (
        int(iteration_num)
        if iteration_num is not None
        else None
    )

    store = AZRevisionStore(registry.database)
    revision = store.save_revision(
        crop_id=crop_id,
        payload=payload,
        source_kind=context.source_kind,
        trust_state=context.trust_state,
        source_status=context.source_status,
        origin_project_id=normalized_project_id,
        origin_iteration=normalized_iteration,
        bind_project_id=normalized_project_id,
        effective_status=(
            context.effective_status
            if normalized_project_id
            else None
        ),
    )

    return PZ2RevisionSaveResult(
        revision=revision,
        source_kind=context.source_kind,
        trust_state=context.trust_state,
        source_status=context.source_status,
        effective_status=context.effective_status,
    )
