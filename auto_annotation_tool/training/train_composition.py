"""Finalize the train population of a new variant without changing its sources."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from pathlib import Path
import hashlib
import json

POLICIES = {'mixed': 'Oryginały i syntetyki', 'synthetic_only': 'Tylko syntetyki'}


def normalize_policy(value):
    value = str(value or 'mixed')
    if value not in POLICIES:
        raise ValueError('Nieznany skład zbioru treningowego.')
    return value


def read_json(path):
    return json.loads(Path(path).read_text('utf-8-sig')) if Path(path).is_file() else {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_inventory(root):
    from ..utils import get_image_files
    from .scene_split import dataset_scene_hashes, scene_groups
    root = Path(root).resolve()
    cfg = read_json(root/'dataset_source_manifest.json')
    import yaml
    contract = yaml.safe_load((root/'data.yaml').read_text('utf-8-sig')) or {}
    role = 'plate' if contract.get('kpt_shape') else 'character'
    all_paths = [Path(p) for split in ('train','val','test') for p in get_image_files(root/'images'/split)]
    identities = dataset_scene_hashes(root, all_paths, role=role)
    groups = scene_groups(root)
    rows=[]; seen={}
    for path in all_paths:
        split=path.parent.name; label=root/'labels'/split/(path.stem+'.txt')
        if not label.is_file():
            raise ValueError('Brak anotacji: '+str(label))
        identity=identities.get(path.resolve()) or sha(path)
        keys=[identity,sha(path)]
        keys.extend(str(k)+':'+str(v) for k,v in groups.get(identity,{}).items())
        for key in keys:
            if key in seen and seen[key]!=split:
                raise ValueError('Powiązane fotografie znajdują się w różnych częściach zbioru: '+path.name)
            seen[key]=split
        rows.append(dict(image=path.relative_to(root).as_posix(),label=label.relative_to(root).as_posix(),
                         split=split,image_sha256=sha(path),label_sha256=sha(label),
                         source_identity=identity,source_identity_known=bool(identities.get(path.resolve()))))
    return rows


def resolve_base_dataset(root, *, verify=True):
    """Follow only a recorded parent, never infer a parent from a folder name."""
    root=Path(root).resolve(); visited=set()
    while True:
        if root in visited:
            raise ValueError('Pętla w pochodzeniu datasetu. Wskaż pierwotny split.')
        visited.add(root)
        manifest=read_json(root/'augmentation_manifest.json')
        if not manifest.get('generated_files'):
            return root
        scope=read_json(root/'augmentation_scope.json')
        metadata=read_json(root/'dataset_source_manifest.json')
        recorded=scope.get('source_dataset_dir') or metadata.get('base_dataset_dir')
        if not recorded or not (Path(recorded)/'data.yaml').is_file():
            raise ValueError('Wybrany wariant zawiera syntetyki. Wskaż jego pierwotny split — zapisane źródło jest niedostępne.')
        parent=Path(recorded).resolve()
        if verify:
            from .augmentation_evidence import relative_path
            for record in manifest['generated_files']:
                for key,digest in (('source_image','source_image_sha256'),('source_label','source_label_sha256')):
                    path=relative_path(parent,record.get(key),manifest.get('dataset_dir'))
                    if not record.get(digest) or not path.is_file() or sha(path)!=record[digest]:
                        raise ValueError('Nie potwierdzono źródła syntetyka: '+str(record.get('image')))
            for split in ('val','test'):
                for kind in ('images','labels'):
                    folder=root/kind/split
                    for path in folder.glob('*'):
                        if path.is_file():
                            original=parent/path.relative_to(root)
                            if not original.is_file() or sha(original)!=sha(path):
                                raise ValueError('Walidacja lub test różnią się od zapisanego źródła.')
        root=parent


def finalize_train_composition(destination, source, profile, source_inventory):
    """Only a fresh, separate variant may be finalized; source files never move."""
    destination=Path(destination).resolve(); source=Path(source).resolve()
    if destination==source or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError('Nowy wariant musi mieć osobny katalog.')
    policy=normalize_policy(getattr(profile,'train_composition','mixed'))
    manifest_path=destination/'augmentation_manifest.json';manifest=read_json(manifest_path)
    generated=manifest.get('generated_files',[])
    if not generated or not manifest.get('stats',{}).get('completion_ok'):
        raise ValueError('Generowanie nie zostało zakończone. Nie zatwierdzono składu train.')
    # Check all sources and frozen splits again at the commit boundary.
    for row in source_inventory:
        for key,digest in (('image','image_sha256'),('label','label_sha256')):
            path=source/row[key]
            if sha(path)!=row[digest]:
                raise ValueError('Materiał źródłowy zmienił się podczas generowania: '+path.name)
            if row['split']!='train' and sha(destination/row[key])!=row[digest]:
                raise ValueError('Zmieniono walidację lub test: '+path.name)
    train={row['image_sha256']:row for row in source_inventory if row['split']=='train'}
    used=set()
    derived_items=[]
    for record in generated:
        source_row=train.get(record.get('source_image_sha256'))
        if source_row is None or record.get('source_label_sha256')!=source_row['label_sha256']:
            raise ValueError('Syntetyk nie ma potwierdzonego rodzica w źródłowym train.')
        used.add(source_row['source_identity'])
        # Source is explicitly external, including when not copied into final train.
        record['source_image']=str(source/source_row['image'])
        record['source_label']=str(source/source_row['label'])
        item=dict(image_path=record['image'],label_path=record['label'],material_origin='synthetic',
                  source_parent_path=record['source_image'],source_artifact_sha256=source_row['image_sha256'],
                  source_identity_known=source_row['source_identity_known'],split='train')
        if source_row['source_identity_known']:
            item['source_image_id']='img-sha256-'+source_row['source_identity']
            record['source_photo_sha256']=source_row['source_identity']
            record['source_photo_identity']='RECORDED_SOURCE_SHA'
        derived_items.append(item)
    if policy=='synthetic_only':
        for row in source_inventory:
            if row['split']!='train':continue
            for key,digest in (('image','image_sha256'),('label','label_sha256')):
                copied=destination/row[key]
                preserved=destination/'augmentation_sources'/row[key]
                if not copied.resolve().is_relative_to(destination) or not preserved.resolve().is_relative_to(destination):
                    raise ValueError('Niedozwolona ścieżka kopii źródłowej.')
                if sha(copied)!=row[digest] or preserved.exists():
                    raise ValueError('Kopia źródła jest zmieniona albo już przeniesiona.')
                preserved.parent.mkdir(parents=True,exist_ok=True)
                copied.replace(preserved)  # Keep the new copy; never delete or move an input.
        metadata_path=destination/'metadata_manifest.json'
        if metadata_path.is_file():
            metadata=read_json(metadata_path)
            moved={row['image'] for row in source_inventory if row['split']=='train'}
            for item in metadata.get('items',[]):
                path=str(item.get('image_path','')).replace('\\','/')
                if path in moved:
                    item['image_path']='augmentation_sources/'+path
                    item['included_in_train']=False
                    item['source_split']='train'
            metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),'utf-8')
    metadata_path=destination/'metadata_manifest.json'
    metadata=read_json(metadata_path) or {'schema':'alpr.dataset_provenance.v1','items':[]}
    metadata.setdefault('items',[]).extend(derived_items)
    metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),'utf-8')
    originals=sum(row['split']=='train' for row in source_inventory)
    identities={row['source_identity'] for row in source_inventory if row['split']=='train'}
    base_classes=Counter();final_classes=Counter()
    for row in source_inventory:
        if row['split']=='train':
            base_classes.update(line.split()[0] for line in (source/row['label']).read_text('utf-8').splitlines() if line.strip())
    for path in (destination/'labels/train').glob('*.txt'):
        final_classes.update(line.split()[0] for line in path.read_text('utf-8').splitlines() if line.strip())
    missing=sorted(set(base_classes)-set(final_classes))
    warnings=[]
    known_sources = all(r['source_identity_known'] for r in source_inventory if r['split']=='train')
    if not known_sources:
        warnings.append('Brak potwierdzonego pochodzenia części wycinków. Liczba scen źródłowych pozostaje nieustalona.')
    if policy=='synthetic_only' and identities-used:
        warnings.append(f'Syntetyki nie obejmują {len(identities-used)} z {len(identities)} źródłowych scen train.')
    if missing:
        import yaml
        names=(yaml.safe_load((source/'data.yaml').read_text('utf-8-sig')) or {}).get('names',{})
        if isinstance(names,list):names=dict(enumerate(names))
        symbols=[str(names.get(int(k),names.get(k,k))) for k in missing]
        warnings.append('W końcowym train brakuje klas: '+', '.join(symbols)+'.')
    counts=dict(originals_available=originals,originals_in_train=originals if policy=='mixed' else 0,
                generated=len(generated),train=(originals if policy=='mixed' else 0)+len(generated),
                val=sum(r['split']=='val' for r in source_inventory),test=sum(r['split']=='test' for r in source_inventory),
                unique_sources=len(identities) if known_sources else None,
                represented_sources=(len(identities) if policy=='mixed' else len(used)) if known_sources else None)
    identity=dict(policy=policy,sources=source_inventory,profile=asdict(profile))
    manifest['train_composition']=policy;manifest['source_dataset_dir']=str(source)
    manifest['composition_counts']=counts
    manifest['variant_fingerprint_sha256']=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    manifest['stats'].update(train_after=counts['train'],train_composition=policy,originals_in_train=counts['originals_in_train'])
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf-8')
    from .dataset_augmentation import _write_augmentation_profile_files
    _write_augmentation_profile_files(destination, manifest)
    result=dict(schema='alpr.train_composition.v1',policy=policy,source_dataset_dir=str(source),counts=counts,
                source_split=source_inventory,source_split_sha256=hashlib.sha256(json.dumps(source_inventory,sort_keys=True).encode()).hexdigest(),
                variant_fingerprint_sha256=manifest['variant_fingerprint_sha256'],warnings=warnings,
                original_train_classes=dict(base_classes),final_train_classes=dict(final_classes),
                real_scene_classification='unchanged; synthetic effects are not real night labels')
    (destination/'train_composition.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf-8')
    return result
