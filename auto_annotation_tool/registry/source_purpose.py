"""Photograph destinations and sticky test reservations in the native registry.

Annotation quality remains in Z2/PhotoReference/AZ. Existing evaluation tracks,
memberships and reservations store purpose and source relations; no GT copy or
new registry schema is introduced here.
"""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from .database import RegistryDatabase

ROLES = ('train', 'test', 'sorter', 'defer', 'reject')


def _sha(value):
    value=str(value or '').lower().removeprefix('img-sha256-').removeprefix('src-sha256-')
    return value if re.fullmatch('[0-9a-f]{64}', value) else ''


class SourcePurposeStore:
    def __init__(self, workspace):
        self.workspace=Path(workspace)
        self.database=RegistryDatabase(self.workspace/'_registry/alpr_registry.sqlite3')

    @staticmethod
    def _source(c, sha):
        if not _sha(sha):raise ValueError('Brak prawidłowej tożsamości SHA fotografii.')
        # Match the existing partial unique index (SQLite cannot infer the
        # nonempty predicate from a parameter). Avoid a full scan per photo.
        row=c.execute("SELECT source_image_id FROM source_images WHERE canonical_sha256=? AND canonical_sha256<>''",(sha,)).fetchone()
        if row:return row[0]
        sid='SRC-SHA256-'+sha.upper()
        c.execute('INSERT INTO source_images(source_image_id,canonical_sha256,origin_status,created_at) VALUES(?,?,?,?)',
                  (sid,sha,'exact_hash_only',datetime.now(timezone.utc).isoformat()))
        return sid

    @staticmethod
    def _track(c, tid, purpose, name):
        c.execute('INSERT OR IGNORE INTO evaluation_tracks(track_id,name,target,purpose,scope,status,relative_path,created_at) VALUES(?,?,?,?,?,?,?,?)',
                  (tid,name,'source',purpose,'photograph_source_groups','active','',datetime.now(timezone.utc).isoformat()))

    @classmethod
    def _member(cls,c,tid,sha):
        sid=cls._source(c,sha)
        if not c.execute('SELECT 1 FROM evaluation_track_members WHERE track_id=? AND source_image_id=?',(tid,sid)).fetchone():
            index=c.execute('SELECT COALESCE(MAX(member_index),-1)+1 FROM evaluation_track_members WHERE track_id=?',(tid,)).fetchone()[0]
            c.execute('INSERT INTO evaluation_track_members(track_id,member_index,source_image_id,sha256) VALUES(?,?,?,?)',(tid,index,sid,sha))
        return sid

    @staticmethod
    def _relations(c):
        adjacency=defaultdict(set);first={}
        for tid,sha in c.execute("SELECT tm.track_id,si.canonical_sha256 FROM evaluation_track_members tm JOIN evaluation_tracks t USING(track_id) JOIN source_images si USING(source_image_id) WHERE t.purpose='source_group'"):
            if not sha:continue
            previous=first.setdefault(tid,sha);adjacency[previous].add(sha);adjacency[sha].add(previous)
        sql='SELECT si.canonical_sha256,ia.sha256 FROM plate_crops pc JOIN source_images si USING(source_image_id) JOIN crop_artifacts ca USING(crop_id) JOIN image_artifacts ia USING(artifact_id)'
        links=list(c.execute(sql))
        links+=list(c.execute("SELECT a.sha256,b.sha256 FROM image_artifacts a JOIN image_artifacts b ON a.derived_from_artifact_id=b.artifact_id WHERE a.kind<>'legacy_char_labels'"))
        for a,b in links:
            if a and b:adjacency[a].add(b);adjacency[b].add(a)
        return adjacency

    @staticmethod
    def _closure(hashes,adjacency):
        result=set(hashes);queue=deque(result)
        while queue:
            for h in adjacency.get(queue.popleft(),set())-result:result.add(h);queue.append(h)
        return result

    def bind_groups(self, groups):
        self.database.initialize()
        with self.database.transaction() as c:
            for name,hashes in groups.items():
                tid='SRCGROUP-'+hashlib.sha256(str(name).encode()).hexdigest()
                self._track(c,tid,'source_group',str(name))
                for sha in sorted(set(hashes)):self._member(c,tid,sha)

    def blocked(self):
        if not self.database.db_path.is_file():return {'train':set(),'val':set()}
        with self.database.read_connection() as c:
            adjacency=self._relations(c);train=set();val=set()
            for sha,kind in c.execute('SELECT si.canonical_sha256,r.reservation_type FROM reservations r JOIN source_images si USING(source_image_id) WHERE r.active=1'):
                if sha:
                    train.add(sha)
                    if kind=='exclude_train_val':val.add(sha)
            return dict(train=self._closure(train,adjacency),val=self._closure(val,adjacency))

    def reserve(self, hashes, *, track='FINAL500', exclude_val=True):
        self.database.initialize()
        with self.database.transaction() as c:
            related=self._closure({_sha(h) for h in hashes}-{''},self._relations(c))
            if not related:raise ValueError('Brak fotografii do rezerwacji.')
            tid='TEST-'+hashlib.sha256(track.encode()).hexdigest()
            self._track(c,tid,'test',track)
            kind='exclude_train_val' if exclude_val else 'exclude_train'
            for sha in sorted(related):
                sid=self._member(c,tid,sha)
                c.execute('INSERT INTO reservations(source_image_id,track_id,reservation_type,active,created_at) VALUES(?,?,?,1,?) ON CONFLICT(source_image_id,track_id,reservation_type) DO UPDATE SET active=1',
                          (sid,tid,kind,datetime.now(timezone.utc).isoformat()))
        return related

    def assign(self, sha, destination):
        if destination not in ROLES:raise ValueError('Nieznane przeznaczenie fotografii.')
        sha=_sha(sha)
        if destination=='test':self.reserve([sha],track='Z2_RESERVED_TEST')
        self.database.initialize()
        with self.database.transaction() as c:
            related=self._closure({sha},self._relations(c))
            if destination=='train':
                reserved={r[0] for r in c.execute('SELECT si.canonical_sha256 FROM reservations r JOIN source_images si USING(source_image_id) WHERE active=1')}
                if related&reserved:raise ValueError('Fotografia lub jej grupa jest chroniona. Nie można skierować jej do treningu.')
            tid='SOURCE-ROUTE-'+destination
            self._track(c,tid,'source_route',destination)
            for h in sorted(related):
                sid=self._source(c,h)
                c.execute("DELETE FROM evaluation_track_members WHERE source_image_id=? AND track_id IN (SELECT track_id FROM evaluation_tracks WHERE purpose='source_route')",(sid,))
                self._member(c,tid,h)
        return related

    def destinations(self, hashes):
        if not self.database.db_path.is_file():return {}
        wanted=set(hashes);result={}
        with self.database.read_connection() as c:
            for sha,role in c.execute("SELECT si.canonical_sha256,t.name FROM evaluation_track_members m JOIN evaluation_tracks t USING(track_id) JOIN source_images si USING(source_image_id) WHERE t.purpose='source_route'"):
                if sha in wanted:result[sha]=role
        blocked=self.blocked()['val']
        for h in wanted&blocked:result[h]='test'
        return result

    def bind_material(self, track, directory):
        from ..ranking.photo_material import storage_root
        directory=Path(directory).resolve()
        if not any(directory.is_relative_to(root.resolve()) for root in (self.workspace,storage_root())):raise ValueError('Materiał poza Workspace i skonfigurowanym magazynem materiałów.')
        relative=directory.relative_to(self.workspace.resolve()).as_posix() if directory.is_relative_to(self.workspace.resolve()) else str(directory)
        tid='TEST-'+hashlib.sha256(track.encode()).hexdigest()
        with self.database.transaction() as c:
            if not c.execute('SELECT 1 FROM evaluation_tracks WHERE track_id=?',(tid,)).fetchone():raise ValueError('Najpierw zarezerwuj materiał testowy.')
            with (directory/'material.json').open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            c.execute('UPDATE evaluation_tracks SET relative_path=?,gt_format=?,manifest_sha256=? WHERE track_id=?',(relative,'alpr.photo_reference.v3',digest,tid))

    def reserved_materials(self, hashes):
        from ..ranking.photo_material import storage_root
        if not self.database.db_path.is_file():return []
        hashes=set(hashes);paths=set()
        with self.database.read_connection() as c:
            for sha,path,digest in c.execute("SELECT si.canonical_sha256,t.relative_path,t.manifest_sha256 FROM reservations r JOIN evaluation_tracks t USING(track_id) JOIN source_images si USING(source_image_id) WHERE r.active=1 AND t.relative_path<>''"):
                if sha in hashes:
                    resolved=(self.workspace/path).resolve()
                    if resolved in paths:continue
                    if not any(resolved.is_relative_to(root.resolve()) for root in (self.workspace,storage_root())):raise ValueError('Materiał testowy poza zarejestrowanym magazynem.')
                    with (resolved/'material.json').open('rb') as f:
                        if digest and hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Manifest zarezerwowanego materiału zmienił się.')
                    paths.add(resolved)
        return sorted(paths)

    def register_assets(self, records):
        """Keep existing image/label files as native provenance artifacts."""
        self.database.initialize()
        with self.database.transaction() as c:
            for r in records:
                sid=self._source(c,r['source_sha256']);path=str(Path(r['path']).resolve())
                aid='ART-SOURCE-'+hashlib.sha256((sid+'|'+path).encode()).hexdigest()
                if c.execute('SELECT 1 FROM image_artifacts WHERE artifact_id=?',(aid,)).fetchone():continue
                parent=c.execute('SELECT artifact_id FROM image_artifacts WHERE source_image_id=? AND sha256=? LIMIT 1',(sid,r['parent_sha256'])).fetchone() if r.get('parent_sha256') else None
                c.execute('INSERT OR IGNORE INTO image_artifacts(artifact_id,source_image_id,external_path,sha256,kind,derived_from_artifact_id,width,height) VALUES(?,?,?,?,?,?,?,?)',
                          (aid,sid,path,r['sha256'],r['kind'],parent[0] if parent else None,r.get('width'),r.get('height')))

    def character_references(self, sha):
        if not self.database.db_path.is_file():return []
        with self.database.read_connection() as c:
            related=self._closure({sha},self._relations(c));result=[]
            for h,path,digest,crop,w,height in c.execute("SELECT si.canonical_sha256,a.external_path,a.sha256,p.external_path,a.width,a.height FROM image_artifacts a JOIN source_images si USING(source_image_id) LEFT JOIN image_artifacts p ON a.derived_from_artifact_id=p.artifact_id WHERE a.kind='legacy_char_labels'"):
                if h in related:result.append(dict(label_path=path,label_sha256=digest,crop_path=crop,width=w,height=height,coordinate_space='legacy_crop_pixels',association='source_photograph_only'))
        return result


def current_store(workspace=None):
    if workspace is None:
        from ..config import CONFIG
        workspace=CONFIG.WORKSPACE_DIR
    return SourcePurposeStore(workspace)


def record_hashes(row):
    from ..training.source_inventory import _source_sha
    values={_source_sha(row)}
    nested=row.get('data') or {}
    for data in (row,row.get('provenance') or {},nested,nested.get('provenance') or {}):
        values.add(_source_sha(data))
        for key in ('source_sha256','source_file_sha256','source_image_sha256','source_image_id','registry_source_image_id','image_sha256','artifact_sha256','raster_sha256'):
            values.add(_sha(data.get(key)))
    for data in (row,nested):
        for key in ('source_image','image','img_src','image_path'):
            path=Path(str(data.get(key) or ''))
            if path.is_file():
                with path.open('rb') as f:values.add(hashlib.file_digest(f,'sha256').hexdigest())
    return values-{''}


def require_records_allowed(records, *, split='train', workspace=None, allocation=None):
    from ..synthetic_plates.provenance import require_train
    records=list(records)
    if allocation is not None:
        from ..training.pz1_protocol import validate_allocation
        validate_allocation(allocation)
    for row in records:require_train(row,row.get('split',split),allocation=allocation)
    store=current_store(workspace);blocked=store.blocked()
    if not blocked['train']:return
    prepared=[(row,record_hashes(row)) for row in records]
    destinations=store.destinations({h for _,hashes in prepared for h in hashes})
    for row,hashes in prepared:
        actual=row.get('split',split)
        if actual not in ('train','val'):continue
        if not hashes:raise ValueError('Brak tożsamości źródła: nie można sprawdzić ochrony testu.')
        if hashes&blocked[actual]:raise ValueError('Materiał testowy lub chroniona grupa nie może trafić do '+actual+': '+str(row.get('pid') or row.get('image_path') or sorted(hashes)[0]))
        if any(destinations.get(h) in ('defer','reject','sorter') for h in hashes):raise ValueError('Najpierw skieruj odłożony materiał do treningu w Z2.')


def require_dataset_allowed(root, *, workspace=None):
    # Procedural TRAIN-only is independent of whether the local reservation
    # registry happens to be empty. Check typed ancestry, including derivatives.
    candidate=Path(root);candidate=candidate.parent if candidate.is_file() else candidate
    from ..training.pz1_protocol import EXPERIMENT_FILE
    if (candidate/EXPERIMENT_FILE).exists():
        from ..training.source_inventory import build_source_inventory
        require_inventory_allowed(build_source_inventory(candidate,role='char'),workspace=workspace)
        return
    unified=candidate/'pz1_train_composition.json'
    if unified.is_file():
        from ..training.pz1_procedural_plan import fingerprint
        from ..training.pz1_unified_plan import _holdouts
        record=json.loads(unified.read_text('utf-8-sig'))
        payload={k:v for k,v in record.items() if k!='execution_sha256'}
        metadata=json.loads((candidate/'metadata_manifest.json').read_text('utf-8-sig'))
        if (fingerprint(payload)!=record.get('execution_sha256')
                or metadata.get('pz1_unified_execution_sha256')!=record.get('execution_sha256')):
            raise ValueError('Niezgodny podpis rozliczenia PZ1.')
        frozen=record.get('evaluation_files')
        if frozen is None:
            composition=json.loads((candidate/'train_composition.json').read_text('utf-8-sig'))
            frozen=composition['source_split']
        _holdouts(candidate,frozen)
    meta=candidate/'metadata_manifest.json'
    if meta.is_file() and '"procedural_root"' in meta.read_text('utf-8-sig'):
        from ..training.source_inventory import build_source_inventory
        build_source_inventory(candidate,role='char')
    store=current_store(workspace)
    if not store.blocked()['train']:return
    from ..training.source_inventory import build_source_inventory
    import yaml
    root=Path(root);root=root.parent if root.is_file() else root
    cfg=yaml.safe_load((root/'data.yaml').read_text('utf-8-sig'))
    role='plate' if 'kpt_shape' in cfg else 'char'
    saved=root/'training_source_hashes.json'
    inventory=json.loads(saved.read_text('utf-8-sig')) if saved.is_file() else build_source_inventory(root,role=role)
    # A saved native inventory must still enumerate exactly the current inputs.
    if saved.is_file():
        expected={(r['sha256'],r['split']) for r in inventory.get('artifact_hashes',[])}
        manifest=root/'metadata_manifest.json'
        if not manifest.is_file():inventory=build_source_inventory(root,role=role)
        else:
            items=json.loads(manifest.read_text('utf-8-sig')).get('items',[])
            recorded={(r.get('image_sha256'),r.get('split')) for r in items}
            actual={p.relative_to(root).as_posix() for s in ('train','val','test') for p in (root/'images'/s).glob('*') if p.is_file()}
            if expected!=recorded or actual!={r['image_path'] for r in items}:inventory=build_source_inventory(root,role=role)
    require_inventory_allowed(inventory,workspace=workspace)


def require_inventory_allowed(inventory, *, workspace=None):
    """Same admission gate at the atomic publication boundary (before YAML)."""
    from ..training.source_inventory import validate_inventory
    validate_inventory(inventory,role=inventory["role"])
    if inventory['status']!='complete':raise ValueError('Nie można potwierdzić źródeł datasetu wobec trwałej rezerwacji testu.')
    if inventory.get('synthetic_experiment'):
        from ..training.pz1_protocol import reserve_evaluation
        reserve_evaluation(inventory['synthetic_experiment']['allocation'],workspace,check_only=True,
            evaluation_sha256=inventory['synthetic_experiment']['evaluation_sha256'])
    rows=[]
    for r in inventory['source_scene_hashes']:
        rows.extend(dict(source_image_sha256=r['sha256'],split=s) for s in r['splits'])
    rows.extend(dict(image_sha256=r['sha256'],split=r['split']) for r in inventory['artifact_hashes'])
    require_records_allowed(rows,workspace=workspace)
