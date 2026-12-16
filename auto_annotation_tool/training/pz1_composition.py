"""Read-only, image-based composition shared by PZ1 and its dataset catalog."""
from collections import Counter
from pathlib import Path
from .train_composition import read_json

ROLES=('train','val','test')
IMAGE_EXTENSIONS={'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'}


def percentages(counts):
    values=[counts.get(role) for role in ROLES]
    if any(not isinstance(n,int) or isinstance(n,bool) or n<0 for n in values):return None
    total=sum(values)
    return {role:100*n/total if total else 0. for role,n in zip(ROLES,values)}


def project_counts(before,requested):
    """Unknown source assignments stay unknown; additions never resplit holdouts."""
    return {role:before.get(role)+requested.get(role,0)
            if isinstance(before.get(role),int) and isinstance(requested.get(role,0),int) else None
            for role in ROLES}


def balance_rows(before,requested,after):
    alphabet='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    return [dict(symbol=c,before=int(before.get(c,0)),requested=int(requested.get(c,0)),
                 gained=int(after.get(c,0))-int(before.get(c,0)),after=int(after.get(c,0)),
                 remaining=max(0,int(requested.get(c,0))-int(after.get(c,0))+int(before.get(c,0))))
            for c in alphabet]


def read_composition(root):
    """Count active files and explicit origins, including all procedural roles.

    A clean procedural base is synthetic. Unknown material is never inferred
    from total minus a TRAIN-only augmentation counter. Older records can use
    the existing scene/source hashes and augmentation file lists.
    """
    root=Path(root)
    metadata=read_json(root/'metadata_manifest.json')
    augmentation=read_json(root/'augmentation_manifest.json')
    assignment=read_json(root/'scene_split_assignment.json') or read_json(root/'split_assignment_manifest.json')
    records={str(row.get('image_path','')).replace('\\','/'):row for row in metadata.get('items',[])
             if not row.get('reference_only')}
    scenes={str(row.get('image_path','')).replace('\\','/'):row for row in assignment.get('items',[])}
    derived={str(row.get('image','')).replace('\\','/') for row in augmentation.get('generated_files',[])}
    counts={};origins=Counter();by_role={};procedural=Counter()
    for role in ROLES:
        directory=root/'images'/role
        if not directory.is_dir():
            counts[role]=None;by_role[role]={};continue
        role_origins=Counter()
        for path in directory.rglob('*'):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:continue
            relative=path.relative_to(root).as_posix();row=records.get(relative,{})
            origin=str(row.get('origin','')).upper();material=row.get('material_origin')
            scene=scenes.get(relative,{})
            if row.get('procedural_root') or origin in ('SYNTH_GENERATED','AUG_SYNTH'):
                kind='procedural'
                if origin=='AUG_SYNTH' or relative in derived:procedural['effects']+=1
                elif origin=='SYNTH_GENERATED' or row.get('variant_index')==0:procedural['plain']+=1
                else:procedural['unclassified']+=1
            elif relative in derived or origin=='AUG_REAL':kind='augmentation'
            elif material in ('original','real') or (scene.get('source_image_sha256') and
                    scene.get('source_image_sha256')==scene.get('artifact_sha256')):
                kind='real'
            else:kind='unknown'
            role_origins[kind]+=1
        counts[role]=sum(role_origins.values());by_role[role]=dict(role_origins);origins.update(role_origins)
    known=all(counts[r] is not None for r in ROLES)
    total=sum(counts.values()) if known else None
    return dict(counts=dict(counts,total=total),origins={k:origins[k] for k in ('real','augmentation','procedural','unknown')},
                plain=procedural['plain'],effects=procedural['effects'],unclassified=procedural['unclassified'],
                by_role=by_role,complete=known,created=metadata.get('created_at') or augmentation.get('created_at') or '—',
                shares=percentages(counts))
