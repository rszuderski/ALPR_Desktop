"""Deterministic source-group assignment; independent of GUI and training."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import PurePosixPath

from .dataset_split_allocation import build_split_entries

ASSIGNMENT_SCHEMA = "alpr.dataset_split_assignment.v1"
GROUPING_SCHEMA = "alpr.dataset_source_groups.v1"
GROUPING_PRIORITY = ["dataset_group", "session_group", "provenance.source_image_id", "crop_identity"]

def assign_project_photograph_pool(items,group_by_sha,protection,*,committed=False,seed=42):
    """Use the standard group allocator before MT/MZ crop production.

    Only the existing protected partitions are frozen on first allocation.
    Subsequent package appends also preserve the committed project assignment.
    """
    records=[]
    for sha,row in items.items():
        record=dict(source_sha256=sha,dataset_group=group_by_sha.get(sha,sha))
        identities={sha,row['content_sha256']}
        if identities&protection['val']:record['split']='test'
        elif identities&protection['train']:record['split']='val'
        elif committed and row.get('assigned_split') in ('train','val','test'):record['split']=row['assigned_split']
        records.append(record)
    # A group's strict test protection wins over its weaker historical val.
    protected={}
    for r in records:
        if r.get('split'):
            previous=protected.get(r['dataset_group'])
            protected[r['dataset_group']]='test' if 'test' in (previous,r['split']) else r['split']
    for r in records:
        if r['dataset_group'] in protected:r['split']=protected[r['dataset_group']]
    partitions,_=build_split_entries(records,dict(train=.8,val=.1,test=.1),shuffle_seed=seed)
    for split,members in partitions.items():
        for r in members:items[r['source_sha256']].update(dataset_group=r['dataset_group'],assigned_split=split)
    return items

def project_source_assignments(*,project_id=None,workspace=None):
    """Use the active campaign's common photograph assignment for both tasks."""
    if project_id:
        from .config import CONFIG
        from .training.mz_project_material import project,source_assignments
        return source_assignments(project(workspace or CONFIG.WORKSPACE_DIR,project_id=project_id))
    from .campaign_manager import CAMPAIGN
    manifest=CAMPAIGN.load_ingest_manifest() if CAMPAIGN.get_active_project_name() else {}
    if not manifest.get('external_resource_import'):return {}
    return {h:r['assigned_split'] for r in manifest.get('selected_images',[]) if r.get('assigned_split') in ('train','val','test') for h in (r['content_sha256'],r['source_identity_sha256'])}

def apply_project_source_assignments(records,*,project_id=None,workspace=None):
    from .registry.source_purpose import record_hashes
    assignments=project_source_assignments(project_id=project_id,workspace=workspace)
    if not assignments:return records
    for row in records:
        if project_id and row.get('mz_project_sample'):
            from .training.dynamic_mz_data import checked
            proof=checked(row['mz_project_sample'],'alpr.mz_project_sample.v1')
            if proof['project_id']!=project_id or proof['image_sha256']!=row.get('image_sha256'):
                raise ValueError('Niezgodne źródło kwalifikowanej tablicy projektu.')
            hashes={proof['source_sha256'],proof['image_sha256']}
        else:hashes=record_hashes(row)
        targets={assignments[h] for h in hashes if h in assignments}
        if len(targets)>1:raise ValueError('Sprzeczny wspólny split fotografii źródłowej.')
        if targets:row['split']=next(iter(targets))
    return records


def canonical_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def crop_identity(item: dict) -> str:
    provenance = item.get("provenance") or {}
    value = item.get("crop_id") or provenance.get("crop_id") or provenance.get("crop_identity_sha256")
    value = value or item.get("source_pid") or item.get("pid")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Source item lacks a stable crop identity")
    return value.strip()


def source_group_id(item: dict) -> str:
    provenance = item.get("provenance") or {}
    for name, value in [("dataset_group", item.get("dataset_group") or provenance.get('dataset_group')),
        ("session_group", item.get("session_group") or provenance.get("session_group")),
        ("source_image_id", provenance.get("source_image_id"))]:
        if value is not None and str(value).strip():
            return name + ":" + str(value).strip()
    return "crop:" + crop_identity(item)


def relative_path(value) -> str:
    path = PurePosixPath(str(value or "").replace("\\", "/"))
    if not str(value or "") or path.is_absolute() or ".." in path.parts or ":" in str(path):
        raise ValueError("Manifest paths must be relative and contained in the dataset")
    return path.as_posix()


def connected_source_group_ids(items):
    """Resolve existing dataset/session/scene relations transitively."""
    parent={};keys=[]
    def find(k):
        parent.setdefault(k,k)
        if parent[k]!=k:parent[k]=find(parent[k])
        return parent[k]
    for item in items:
        p=item.get('provenance') or {}
        identifiers=[k+':'+str(v).strip() for k,v in (
            ('dataset_group',item.get('dataset_group') or p.get('dataset_group')),
            ('session_group',item.get('session_group') or p.get('session_group')),
            ('source_image_id',p.get('source_image_id'))) if v and str(v).strip()]
        identifiers=identifiers or [source_group_id(item)]
        first=identifiers[0];keys.append(first)
        for key in identifiers:
            left,right=find(first),find(key);parent[max(left,right)]=min(left,right)
    return [find(k) for k in keys]


def assignment_sha256(manifest: dict) -> str:
    # Capture time is evidence, not assignment identity. Paths are relative.
    return canonical_sha256({key: value for key, value in manifest.items()
        if key not in {"created_at", "assignment_sha256"}})


def build_group_assignment(source_manifest: dict, *, source_dataset_id: str,
                           source_manifest_sha256: str, ratios: dict, seed: int = 42,
                           derivative_parent_by_pid: dict | None = None) -> dict:
    if not ratios or any(name not in {"train", "val", "test"} for name in ratios):
        raise ValueError("Expected train/val/test ratios")
    if any(not math.isfinite(float(v)) or float(v) < 0 for v in ratios.values()) or abs(sum(ratios.values())-1)>1e-9:
        raise ValueError("Ratios must be finite, nonnegative and sum to one")
    items = source_manifest.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("Source manifest has no items")
    prepared = []
    identities = set()
    names = set()
    scene_groups={}
    declared_splits=defaultdict(set)
    all_items=items
    parent_map=derivative_parent_by_pid or {}
    if parent_map:items=[r for r in items if r['pid'] not in parent_map]
    connected=connected_source_group_ids(items)
    items=apply_project_source_assignments([dict(row) for row in items],project_id=(source_manifest.get('mz_project_binding') or {}).get('project_id'))
    for item,group in zip(items,connected):
        provenance=item.get('provenance') or {}
        scene=provenance.get('source_image_id')
        if scene:
            if scene in scene_groups and scene_groups[scene]!=group:
                raise ValueError('Sprzeczne grupy wycinków tej samej fotografii: '+str(scene))
            scene_groups[scene]=group
        if item.get('split') in ('train','val','test'):
            declared_splits[group].add(item['split'])
            if len(declared_splits[group])>1:
                raise ValueError('Grupa ma sprzeczne przypisania do splitów: '+group)
        identity = crop_identity(item)
        if identity in identities:
            raise ValueError("Duplicate source crop identity: " + identity)
        identities.add(identity)
        image = relative_path(item.get("image_path"))
        label = relative_path(item.get("label_path"))
        if PurePosixPath(image).name in names:
            raise ValueError("Ambiguous source image basename")
        names.add(PurePosixPath(image).name)
        from .input_collections import provenance as collection_provenance
        prepared.append({"crop_identity": identity, "source_pid": item.get("source_pid") or item.get("pid"),
            **collection_provenance(item),
            **({'split':item['split']} if item.get('split') in ('train','val','test') else {}),
            "source_item_id": item.get("pid"), "group_id": group,
            "dataset_group": group, "source_image_path": image, "source_label_path": label})
    prepared.sort(key=lambda row: row["crop_identity"])
    splits, image_counts = build_split_entries(prepared, ratios, shuffle_seed=seed)
    rows = []
    counts = {"groups_total": len({row["group_id"] for row in prepared})}
    for split, entries in splits.items():
        counts[split + "_groups"] = len({row["group_id"] for row in entries})
        counts[split + "_images"] = image_counts[split]
        for row in entries:
            row = {k:v for k,v in row.items() if k!="dataset_group"}
            row.update(split=split,
                image_path=f"images/{split}/{PurePosixPath(row['source_image_path']).name}",
                label_path=f"labels/{split}/{PurePosixPath(row['source_label_path']).name}")
            rows.append(row)
    excluded=[]
    if parent_map:
        parents={row['source_item_id']:row for row in rows}
        for item in all_items:
            if item['pid'] not in parent_map:continue
            parent=parents.get(parent_map[item['pid']])
            if not parent:raise ValueError('Brak oryginalnego rodzica w przydziale grup.')
            identity=crop_identity(item)
            if identity in identities:raise ValueError('Powtórzona tożsamość pochodnej.')
            identities.add(identity)
            if parent['split']!='train':
                excluded.append(dict(crop_identity=identity,source_item_id=item['pid'],parent_source_item_id=parent['source_item_id'],
                    reason='derivative_of_evaluation_group',group_id=parent['group_id'],split=parent['split']))
                continue
            image=relative_path(item['image_path']);label=relative_path(item['label_path'])
            if PurePosixPath(image).name in names:raise ValueError('Niejednoznaczna nazwa pochodnej.')
            names.add(PurePosixPath(image).name)
            from .input_collections import provenance as collection_provenance
            rows.append(dict(crop_identity=identity,source_pid=item.get('source_pid') or item['pid'],
                **collection_provenance(item),source_item_id=item['pid'],group_id=parent['group_id'],
                source_image_path=image,source_label_path=label,split='train',
                image_path='images/train/'+PurePosixPath(image).name,label_path='labels/train/'+PurePosixPath(label).name))
            counts['train_images']+=1
    rows.sort(key=lambda row: row["crop_identity"])
    manifest = {"schema": ASSIGNMENT_SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset_id": source_dataset_id, "source_manifest_sha256": source_manifest_sha256,
        "source_contract_sha256": str(source_manifest.get("gold_source_contract_sha256") or ""),
        "seed": int(seed), "ratios": dict(ratios), "grouping_schema": GROUPING_SCHEMA,
        "grouping_priority": list(GROUPING_PRIORITY), "grouping_policy":"connected_source_relations_v2", "items": rows, "counts": counts}
    if parent_map:
        manifest.update(derivative_policy='verified_original_groups_train_only_v1',derivative_parent_by_pid=dict(parent_map),excluded_derivatives=excluded)
    manifest["assignment_sha256"] = assignment_sha256(manifest)
    result = validate_group_assignment(manifest, source_manifest=source_manifest)
    if not result["ok"]:
        raise ValueError("Invalid assignment: " + "; ".join(result["errors"]))
    return manifest


def validate_group_assignment(manifest: dict, *, source_manifest: dict | None = None) -> dict:
    errors = []
    groups = defaultdict(set)
    seen = Counter()
    image_paths = set()
    label_paths = set()
    for row in manifest.get("items") or []:
        identity = row.get("crop_identity")
        group = row.get("group_id")
        split = row.get("split")
        seen[identity] += 1
        if not identity or not group or split not in {"train", "val", "test"}:
            errors.append("Invalid identity/group/split")
        groups[group].add(split)
        try:
            image = relative_path(row.get("image_path"))
            label = relative_path(row.get("label_path"))
            if image in image_paths or label in label_paths:
                errors.append("Duplicate destination path")
            image_paths.add(image)
            label_paths.add(label)
            if not image.startswith("images/"+str(split)+"/") or not label.startswith("labels/"+str(split)+"/"):
                errors.append("Destination path does not match split")
        except ValueError as exc:
            errors.append(str(exc))
    leakage = {str(group): sorted(map(str,splits)) for group,splits in groups.items() if len(splits)>1}
    if leakage:
        errors.append("Source group occurs in more than one split")
    duplicates = [identity for identity,count in seen.items() if count!=1]
    if duplicates:
        errors.append("Duplicate crop identities")
    missing = []
    unexpected = []
    if source_manifest is not None:
        expected = {crop_identity(item): item for item in source_manifest.get("items") or []}
        expected_groups={crop_identity(item):group for item,group in zip(source_manifest.get('items') or [],
            connected_source_group_ids(source_manifest.get('items') or []))} if manifest.get('grouping_policy')=='connected_source_relations_v2' else {}
        excluded=manifest.get('excluded_derivatives',[])
        excluded_ids={r['crop_identity'] for r in excluded}
        if excluded and manifest.get('derivative_policy')!='verified_original_groups_train_only_v1':errors.append('Unknown derivative exclusion policy')
        by_pid={r['source_item_id']:r for r in manifest.get('items',[])}
        parent_map=manifest.get('derivative_parent_by_pid',{})
        for child in excluded:
            parent=by_pid.get(parent_map.get(child['source_item_id']))
            if (not parent or parent['split'] not in ('val','test') or child.get('split')!=parent['split']
                    or child.get('group_id')!=parent['group_id'] or child['crop_identity'] not in expected
                    or child['crop_identity'] in seen):errors.append('Invalid excluded evaluation derivative')
        for child in manifest.get('items',[]):
            if child['source_item_id'] in parent_map:
                parent=by_pid.get(parent_map[child['source_item_id']])
                if not parent or parent['split']!='train' or child['split']!='train' or parent['group_id']!=child['group_id']:
                    errors.append('Derivative does not belong to its TRAIN parent')
        missing = sorted(set(expected)-set(seen)-excluded_ids)
        unexpected = sorted(set(seen)-set(expected))
        if missing or unexpected or len(expected)!=len(source_manifest.get("items") or []):
            errors.append("Assignment is not an exact partition of the source")
        for row in manifest.get("items") or []:
            item = expected.get(row.get("crop_identity"))
            if item and row.get("group_id")!=expected_groups.get(crop_identity(item),source_group_id(item)):
                errors.append("Group identity differs from source contract")
    counts = {"groups_total":len(groups)}
    for split in ["train","val","test"]:
        counts[split+"_groups"] = sum(split in values for values in groups.values())
        counts[split+"_images"] = sum(row.get("split")==split for row in manifest.get("items") or [])
    declared = manifest.get("counts") or {}
    if any(counts.get(key)!=value for key,value in declared.items()) or not declared:
        errors.append("Assignment counts do not match items")
    if manifest.get("schema")!=ASSIGNMENT_SCHEMA or manifest.get("grouping_schema")!=GROUPING_SCHEMA:
        errors.append("Unsupported assignment schema")
    if manifest.get("assignment_sha256")!=assignment_sha256(manifest):
        errors.append("Assignment fingerprint mismatch")
    return {"ok":not errors,"errors":errors,"cross_split_group_leakage":leakage,
        "duplicate_crop_identities":duplicates,"missing_items":missing,"unexpected_items":unexpected,"counts":counts}
