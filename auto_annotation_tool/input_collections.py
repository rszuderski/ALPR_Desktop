"""Named input collections inside the existing campaign ingest manifest.

Photograph membership is keyed by its stored SHA. Names, import locators and
annotation providers are descriptive metadata, never photograph identities.
"""
from collections import Counter
from pathlib import Path
from uuid import uuid4
from .campaign_image_identity import photograph_sha256, _atomic_write, _write_lock

LEGACY_NAMES={'photographs':'SAMPLE','recovered':'Historia','wasilewski':'Wasilewski',
              'uc3m':'UC3M','native_reference':'FINAL500'}


def new_collection(name,description='',**metadata):
    name=str(name).strip()
    if not name:raise ValueError('Nazwa zbioru nie może być pusta.')
    return dict(id='collection-'+uuid4().hex,name=name,description=str(description).strip(),**metadata)


def prepare(manifest):
    """Shallow copy only edited metadata, keeping annotation evidence untouched."""
    result=dict(manifest)
    catalog={key:dict(value) for key,value in manifest.get('input_collections',{}).items()}
    by_locator={(v.get('legacy_kind'),v.get('import_locator')):key for key,v in catalog.items()}
    rows=[]
    for original in manifest.get('selected_images',[]):
        row=dict(original);ids=list(row.get('collection_ids') or [])
        aliases=[]
        for original_alias in row.get('external_sources',[]):
            alias=dict(original_alias)
            locator=(alias.get('kind'),alias.get('root') or 'legacy:'+str(alias.get('kind')))
            ident=alias.get('collection_id') or by_locator.get(locator)
            if not ident:
                collection=new_collection(LEGACY_NAMES.get(locator[0]) or Path(locator[1]).name or 'Fotografie',
                    legacy_kind=locator[0],import_locator=locator[1],role='photographs_and_annotations')
                ident=collection['id'];catalog[ident]=collection;by_locator[locator]=ident
            alias['collection_id']=ident
            if ident not in ids:ids.append(ident)
            aliases.append(alias)
        if not ids:
            locator=('directory',str(manifest.get('source_dir') or ''))
            ident=by_locator.get(locator)
            if not ident:
                collection=new_collection(Path(locator[1]).name or 'Fotografie',legacy_kind='directory',
                                          import_locator=locator[1],role='photographs')
                ident=collection['id'];catalog[ident]=collection;by_locator[locator]=ident
            ids.append(ident)
        row['collection_ids']=ids
        if aliases:row['external_sources']=aliases
        rows.append(row)
    result.update(input_collections=catalog,selected_images=rows)
    return result


def attach(manifest,collection,*,sha256s=None):
    result=prepare(manifest)
    result['input_collections'][collection['id']]=dict(collection)
    for row in result['selected_images']:
        if sha256s is None or photograph_sha256(row) in sha256s or row.get('content_sha256') in sha256s:
            if collection['id'] not in row['collection_ids']:row['collection_ids'].append(collection['id'])
    return result


def save_metadata(campaign,transform):
    """Metadata-only transaction: no image reads, import, split or AT/AZ writes."""
    path=campaign.get_ingest_manifest_path()
    if path is None or not path.is_file():raise ValueError('Najpierw dodaj fotografie do projektu.')
    with _write_lock(campaign.get_project_state_dir()/'resource_import'):
        original=campaign._read_json_file(path)
        updated=transform(prepare(original))
        if resource_projection(original)!=resource_projection(updated):
            raise ValueError('Zmiana nazwy zbioru nie może zmieniać zasobów ani ich przeznaczenia.')
        _atomic_write(path,updated)
        campaign._ingest_manifest_cache.clear()
        campaign._input_collection_revision=getattr(campaign,'_input_collection_revision',0)+1
    return updated


def resource_projection(manifest):
    result={k:v for k,v in manifest.items() if k!='input_collections'}
    result['selected_images']=[]
    for row in manifest.get('selected_images',[]):
        value={k:v for k,v in row.items() if k!='collection_ids'}
        if 'external_sources' in value:
            value['external_sources']=[{k:v for k,v in a.items() if k!='collection_id'} for a in value['external_sources']]
        result['selected_images'].append(value)
    return result


def ensure(campaign):
    manifest=campaign.load_ingest_manifest()
    if manifest.get('selected_images') and (not manifest.get('input_collections') or any(not r.get('collection_ids') for r in manifest['selected_images'])):
        return save_metadata(campaign,lambda value:value)
    return manifest


def rename(campaign,ident,name,description=''):
    if not name.strip():raise ValueError('Nazwa zbioru nie może być pusta.')
    def update(value):
        value['input_collections'][ident].update(name=name.strip(),description=description.strip())
        return value
    return save_metadata(campaign,update)


def memberships(manifest,row):
    catalog=manifest.get('input_collections',{})
    return [dict(catalog[ident]) for ident in row.get('collection_ids',[]) if ident in catalog]


def context(campaign=None):
    if campaign is None:
        from .campaign_manager import CAMPAIGN
        campaign=CAMPAIGN
    project=campaign.get_active_project_name()
    if not project:return {},{}
    token=(project,campaign.get_current_iteration_num(),getattr(campaign,'_input_collection_revision',0))
    cached=getattr(campaign,'_input_collection_context',None)
    if cached and cached[0]==token:return cached[1],cached[2]
    manifest=campaign.load_ingest_manifest()
    by_sha={}
    for row in manifest.get('selected_images',[]):
        for sha in (photograph_sha256(row),row.get('content_sha256')):
            if sha:by_sha[sha]=row
    campaign._input_collection_context=(token,manifest,by_sha)
    return manifest,by_sha


def provenance(record,campaign=None):
    manifest,by_sha=context(campaign)
    sha=photograph_sha256(record)
    if not sha:sha=photograph_sha256(record.get('provenance') or record.get('plate_attributes') or {})
    row=by_sha.get(sha,{})
    stored=record.get('provenance') or {}
    ids=list(row.get('collection_ids') or record.get('collection_ids') or stored.get('collection_ids') or [])
    snapshots=memberships(manifest,row) or record.get('input_collections') or stored.get('input_collections') or []
    package=record.get('import_batch_id') or (record.get('source_info') or {}).get('package_id')
    annotation_ids=[ident for ident,value in manifest.get('input_collections',{}).items() if package and value.get('annotation_package_id')==package]
    return dict(collection_ids=ids,input_collections=snapshots,
                annotation_collection_ids=annotation_ids or record.get('annotation_collection_ids') or stored.get('annotation_collection_ids') or [])


def counts(manifest):
    result=Counter()
    for row in manifest.get('selected_images',[]):
        for ident in set(row.get('collection_ids') or []):result[ident]+=1
    return result
