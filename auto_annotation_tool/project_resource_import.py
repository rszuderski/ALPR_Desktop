"""External packages -> the campaign's existing image manifest, AT pool and AZ registry.

No datasets or training runs are produced here. Repeat imports merge by photograph
SHA and retain source annotations even when they cannot satisfy a Pose/crop gate.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib,json,os,shutil
from functools import lru_cache
from pathlib import Path

from PIL import Image

from .campaign_image_identity import ImageHashIndex, _atomic_write, _write_lock
from .campaign_image_identity import photograph_sha256
from .data_models import Detection,ImageAnnotation
from .exporters.cvat_exporter import CVATExporter
from .registry.az_registry import AZRegistry,project_id_from_folder_name,crop_contract_sha256
from .registry.az_package_transport import AZPackage,AZPackageCrop,AZPackageAZ,append_az_package
from .registry.az_revision_store import canonicalize_az_payload,compute_az_payload_sha256,AZRevisionStore
from .registry.crop_identity import build_pz1_crop_identity,compute_crop_identity_sha256
from .registry.pz2_append_materializer import materialize_az_append_to_preview
from .registry.source_purpose import SourcePurposeStore
from .training.external_annotations import source_pairs,parse_uc3m,parse_wasilewski,prepare_mz,render_mz,ALPHABET
from .rectification.quad_geometry import analyze_quad
from .plate_ground_truth import materialize_external_plate_gt,ground_truth_reference_metadata

EXTENSIONS={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}


def provider_plate_attributes(scene,plate,sha):
    result=dict(annotation_origin='external_reference',source_provider=scene['provider'],
        source_image_id='img-sha256-'+sha,source_sha256=sha,
        source_annotation_id=scene['provider']+':'+str(plate['source_index']),
        external_source_polygon=json.dumps(plate.get('raw_quad') or plate.get('quad')),
        external_character_boxes=json.dumps(plate.get('characters',[])),
        external_text_reference=plate.get('source_text',''),
        external_geometry_issues=json.dumps(plate.get('mz_issues',[])),
        reference_scope=plate.get('reference_scope','external_provider'),
        ground_truth_source='external_partial' if plate.get('masked_positions') else 'external_reference',
        **({'ground_truth_text':plate['source_text']} if plate.get('source_text') and not plate.get('masked_positions') else {}))
    normalization=plate.get('polygon_normalization')
    if normalization:
        result['source_polygon_normalization']=json.dumps(normalization)
        if normalization.get('proposal'):result['source_pose_proposal']=json.dumps(normalization['proposal'])
    # Component selection is independent: never overwrite reviewed text with
    # an empty/partial supplier transcription during geometry reconciliation.
    result.update(plate.get('attributes') or {})
    materialize_external_plate_gt(result,provider=scene['provider'],characters=plate.get('characters'),
        source_text=plate.get('source_text'),layout=plate.get('layout'))
    if result.get('source_object_key') and sha and not result['source_object_key'].startswith('img-sha256-'):
        result['source_object_key']='img-sha256-'+sha+'/'+result['source_object_key']
    return result


def _plate_iou(left,right):
    a=left.get('bbox');b=right.get('bbox')
    if not a or not b:return 0.
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection,1e-12)


def merge_reference_scenes(scenes,size):
    """Deterministic per-plate AT/text/AZ selection in the native ingest scene.

    All raw scenes remain in annotation_alternatives. Equal trust disagreements
    are explicit alternatives, not silently resolved by package arrival order.
    """
    import copy
    candidates=[]
    for scene in scenes:
        if not scene:continue
        for plate in scene.get('plates',[]):
            p=copy.deepcopy(plate);p['_provider']=p.get('provider') or scene['provider']
            previous=json.loads((p.get('attributes') or {}).get('reference_selection','{}'))
            p['_trust']=4 if scene['provider']=='native_project_approved' else previous.get('AT_trust') or (3 if scene.get('historical_approval') else 2 if scene['provider'] in ('uc3m','wasilewski','native_reference') else 1)
            p['_approval']=scene.get('historical_approval')
            p['_review_pending']=bool(scene.get('review_pending') or ((p.get('attributes') or {}).get('operator_review_pending')=='true' and not (scene['provider']=='native_project_approved' and scene.get('historical_approval'))))
            candidates.append(p)
    canonical=lambda p:json.dumps({k:v for k,v in p.items() if not k.startswith('_')},sort_keys=True,ensure_ascii=False)
    candidates.sort(key=lambda p:(-p['_trust'],p['_provider'],canonical(p)))
    groups=[]
    for p in candidates:
        matches=[g for g in groups if _plate_iou(g[0],p)>=.5]
        if len(matches)==1:matches[0].append(p)
        else:groups.append([p])
    result=[]
    for group in groups:
        winner=copy.deepcopy(group[0]);attrs=provider_plate_attributes(dict(provider=winner['_provider']),winner,'')
        attrs.pop('source_sha256',None);attrs.pop('source_image_id',None)
        # Source character coordinates and explicit text are selected separately
        # from AT. Unknown text is not evidence that a known reference is wrong.
        for p in group:
            p['attributes']=provider_plate_attributes(dict(provider=p['_provider']),p,'')
        text_candidates=[p for p in group if (p.get('attributes') or {}).get('ground_truth_text')]
        def gt_rank(p):
            a=p.get('attributes') or {};source=str(a.get('ground_truth_source') or '').lower()
            if source.startswith('filename') or source in {'unverified','backfill'}:return 0
            if source in {'manual','manual_z2','manual_z3','operator'} and not p['_review_pending']:return 4 if p['_provider']=='native_project_approved' else 3
            if a.get('GT_reference_trust'):return int(a['GT_reference_trust'])
            if p['_provider'] in ('uc3m','wasilewski') or source in {'external_reference','external_full_provider'}:return 2
            return 1
        from .plate_ground_truth import plate_text_reference,GT_REFERENCE_FIELDS
        text=max(text_candidates,key=lambda p:(gt_rank(p),plate_text_reference(p.get('attributes'))[0]=='full')) if text_candidates else None
        if text:
            ta=text.get('attributes') or {}
            chosen_text=ta.get('ground_truth_text') or text['source_text']
            attrs.pop('ground_truth_text',None)
            if gt_rank(text)>=2:
                attrs['ground_truth_text']=chosen_text;attrs['ground_truth_source']=ta.get('ground_truth_source') or 'external_reference'
                for field in GT_REFERENCE_FIELDS:attrs.pop(field,None)
                attrs.update(ground_truth_reference_metadata(ta))
            else:attrs['unverified_ground_truth_proposal']=chosen_text
            same_rank_text={((p.get('attributes') or {}).get('ground_truth_text') or p.get('source_text')) for p in text_candidates if gt_rank(p)==gt_rank(text) and not p.get('masked_positions')}
            if len(same_rank_text)>1:
                attrs['ground_truth_alternatives']=json.dumps(sorted(same_rank_text));attrs['ground_truth_conflict']='true';attrs.pop('ground_truth_text',None)
        def character_rank(p):
            a=p.get('attributes') or {}
            if a.get('character_reference_trust'):return int(a['character_reference_trust'])
            return 2 if (a.get('character_reference_provider') or p['_provider']) in ('uc3m','wasilewski') else 1
        char_candidates=[p for p in group if p.get('characters')]
        chars=max(char_candidates,key=character_rank) if char_candidates else None
        if chars:
            winner['characters']=copy.deepcopy(chars['characters']);attrs['external_character_boxes']=json.dumps(chars['characters']);attrs['character_reference_provider']=chars['_provider']
            if (chars.get('attributes') or {}).get('character_reference_requires_review')=='true':attrs['character_reference_requires_review']='true'
        supplier=next((p for p in group if p['_provider']=='wasilewski'),None)
        attrs.setdefault('source_object_key','wasilewski:'+str(supplier['source_index']) if supplier else winner['_provider']+':'+str(winner['source_index']))
        peers=[p for p in group if p['_trust']==winner['_trust']]
        geometries={json.dumps(p.get('quad'),sort_keys=True) for p in peers}
        conflict=len(geometries)>1
        attrs['reference_selection']=json.dumps(dict(policy='manual_external_prediction.v1',AT=winner['_provider'],GT=((text.get('attributes') or {}).get('GT_reference_provider') or text['_provider']) if text else None,AZ=chars['_provider'] if chars else None,AT_trust=winner['_trust'],conflict=conflict,alternatives=[dict(provider=p['_provider'],quad=p.get('quad'),source_index=p.get('source_index')) for p in group[1:]]))
        if conflict:attrs['reference_version_conflict']='true'
        if winner['_review_pending']:attrs['operator_review_pending']='true'
        else:attrs.pop('operator_review_pending',None)
        winner['attributes']=attrs;winner['provider']=winner['_provider'];winner['reference_accepted']=bool(winner['_trust']>=2 and not winner['_review_pending'] and not conflict and winner.get('quad') and analyze_quad(winner['quad'],size).status=='VALID')
        for key in list(winner):
            if key.startswith('_'):winner.pop(key)
        result.append(winner)
    return dict(provider='merged_references',plates=result,mt_issues=[issue for s in scenes if s for issue in s.get('mt_issues',[])],ready=bool(result) and all(p['reference_accepted'] for p in result))


def repair_uc3m_references(campaign,*,progress=None):
    return complete_source_references(campaign, format_key='uc3m', progress=progress)


def _resource_write(operation):
    from functools import wraps
    @wraps(operation)
    def locked(campaign,*args,**kwargs):
        state=campaign.get_project_state_dir()
        if state is None:raise ValueError('Najpierw otwórz projekt Wizarda.')
        with _write_lock(state/'resource_import'):
            return operation(campaign,*args,**kwargs)
    return locked


@_resource_write
def complete_source_references(campaign, *, format_key, collection_id=None, progress=None):
    """Resume only missing provider references in the existing AT/AZ services.

    No photo import, split assignment or rewriting of accepted annotation data.
    Source JSON is retained in the ingest scene and the native AT attributes.
    """
    import xml.etree.ElementTree as ET
    if format_key not in ('uc3m', 'wasilewski'):
        raise ValueError('Ten format nie udostępnia osobnego uzupełniania referencji.')
    manifest=_read(campaign.get_ingest_manifest_path());project=campaign.get_active_project_name()
    root=campaign.get_project_root_dir(project);state=campaign.get_project_state_dir()
    xml_path=root/'_staging/auto_annotations/project_resources/annotations.xml'
    tree=ET.parse(xml_path);images={i.get('name'):i for i in tree.findall('.//image')}
    preview=root/'3_cropped_characters/project_resources'
    metadata=_read(preview/'metadata.json');existing={(r.get('source_file_sha256'),r.get('source_annotation_id')) for r in metadata.values()}
    by_sha={}
    for image in images.values():
        for attr in image.iter('attribute'):
            if attr.get('name')=='source_sha256' and attr.text:by_sha[attr.text]=image;break
    rows=[];added=0;changed=0
    matched = {}
    all_rows=manifest['selected_images']
    for pos,row in enumerate(all_rows,1):
        if progress and (pos==1 or pos%150==0 or pos==len(all_rows)):
            progress(45*pos/len(all_rows),f'Sprawdzanie źródeł w manifeście: {pos}/{len(all_rows)}')
        if collection_id and collection_id not in row.get('collection_ids', []):
            continue
        aliases=[a for a in row.get('external_sources',[]) if a['kind']==format_key
                 and (not collection_id or a.get('collection_id')==collection_id)]
        if not aliases:continue
        alias=aliases[0];size=[row['width'],row['height']]
        scene=(parse_uc3m(_read(alias['label']),size,image_name=Path(alias['path']).name)
               if format_key=='uc3m' else parse_wasilewski(Path(alias['label']).read_text('utf-8-sig'),size))
        old=row.get('external_annotation')
        if old and old.get('provider')==format_key:
            if old!=scene and old not in row.get('annotation_alternatives',[]):
                row.setdefault('annotation_alternatives',[]).append(old)
            row['external_annotation']=scene
        else:
            alternatives=row.setdefault('annotation_alternatives',[])
            if scene not in alternatives:alternatives.append(scene)
        sha=row['source_identity_sha256'];remaining=[]
        image=by_sha.get(sha)
        if image is None:image=images.get(row['name'])
        if image is None:
            image=ET.SubElement(tree.getroot(),'image',name=row['name'],id=str(len(images)),width=str(size[0]),height=str(size[1]))
            images[row['name']]=image
        matched[sha]=row
        native=list(image.findall("polygon[@label='plate']"))+list(image.findall("box[@label='plate']"))
        used=set()
        for plate in scene['plates']:
            sid=format_key+':'+str(plate['source_index']);bbox=plate.get('bbox')
            if not bbox:raise ValueError('Provider plate has no finite source envelope: '+alias['label'])
            match=None;overlap=[]
            for node in native:
                if id(node) in used:continue
                attrs={a.get('name'):a.text for a in node.findall('attribute')}
                if attrs.get('source_annotation_id')==sid:match=node;break
                if attrs.get('source_provider')==format_key and attrs.get('external_character_boxes'):
                    if json.loads(attrs['external_character_boxes'])==plate['characters']:match=node;break
                if node.tag=='polygon':
                    pts=[[float(v) for v in p.split(',')] for p in node.get('points').split(';')]
                    box=[min(p[0] for p in pts),min(p[1] for p in pts),max(p[0] for p in pts),max(p[1] for p in pts)]
                else:box=[float(node.get(k)) for k in ('xtl','ytl','xbr','ybr')]
                if attrs.get('source_provider')==format_key and max(abs(a-b) for a,b in zip(box,bbox))<2:match=node;break
                if attrs.get('source_provider')!=format_key and _plate_iou(dict(bbox=box),plate)>=.5:
                    overlap.append(node)
            attrs=provider_plate_attributes(scene,plate,sha)
            if match is None and len(overlap)==1:
                # The native plate already holds the active geometry and its
                # provenance. The source scene and AZ keep the alternative.
                match=overlap[0];attrs={}
            if match is None:
                # Do not infer Pose from five/six vertices. The original polygon
                # remains exact in attributes; its envelope is a repair target.
                if plate.get('quad'):
                    points=';'.join(','.join(map(str,point)) for point in plate['quad'])
                    match=ET.SubElement(image,'polygon',label='plate',occluded='0',source='manual',points=points)
                else:
                    match=ET.SubElement(image,'box',label='plate',occluded='0',source='manual',
                        **dict(zip(('xtl','ytl','xbr','ybr'),map(str,bbox))))
                added+=1
            used.add(id(match))
            present={a.get('name') for a in match.findall('attribute')}
            for key,value in attrs.items():
                if key not in present:ET.SubElement(match,'attribute',name=key).text=str(value);changed+=1
            if (sha,sid) not in existing:remaining.append(plate)
        if remaining:rows.append(dict(kind=format_key,image=alias['path'],size=size,source_sha256=sha,scene=dict(scene,plates=remaining)))
    if not matched:
        raise ValueError('W wybranym zbiorze nie ma referencji w podanym formacie.')
    backup=xml_path.with_name('annotations.before_provider_completeness.xml')
    if not backup.exists():shutil.copy2(xml_path,backup)
    if added or changed:
        temp=xml_path.with_suffix('.repairing.xml');tree.write(temp,encoding='utf-8',xml_declaration=True);os.replace(temp,xml_path)
    campaign.save_ingest_manifest(manifest)
    index=ImageHashIndex(state/'image_hash_index.json')
    registry=AZRegistry.for_workspace(Path(campaign.state_file).parent);registry.initialize()
    project_id=project_id_from_folder_name(root.name)
    crops_added=0;issues=[]
    if rows:
        package,_,issues=_crop_package(Path(rows[0]['image']).parent,rows,index,
            package_id=format_key+'-provider-completeness-'+hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()[:16],output=state/'external_crops',progress=progress)
        appended=append_az_package(registry,package,target_project_id=project_id,iteration_num=campaign.get_current_iteration_num(),target_artifact_dir=preview/'images')
        materialize_az_append_to_preview(registry,package,preview_dir=preview,target_project_id=project_id,iteration_num=campaign.get_current_iteration_num(),append_result=appended)
        crops_added=len(package.crops)
    if rows:
        _normalize_imported_preparation(preview,matched,only_matches=True)
        reconcile_imported_az_references(campaign,preview=preview,progress=progress,source_hashes=set(matched))
    result=dict(AT_added=added,AZ_added=crops_added,issues=issues)
    summary=resource_summary(campaign)
    manifest=campaign.load_ingest_manifest()
    manifest.setdefault('external_resource_summary',{}).update(summary)
    manifest['external_reference_adapter_version']=2
    campaign.save_ingest_manifest(manifest)
    campaign.append_project_history_event('resources','Uzupełniono referencje źródłowe',status='ok',details=dict(result,format=format_key,collection_id=collection_id))
    return dict(summary,provider_completeness_repair=result)

def project_character_boxes(characters,trace,*,accepted_source=False):
    """Reproject original character boxes after an operator changes AT geometry.

    Retain the source boxes on failure; never drop them or call transformed AZ
    newly reviewed. This uses exactly the PZ1 source-to-crop matrix.
    """
    import numpy as np
    original=json.loads(characters) if isinstance(characters,str) else characters
    matrix=np.asarray(trace['source_to_crop'],dtype=float);w,h=trace['output_size'];projected=[];errors=[]
    for r in original:
        try:
            x1,y1,x2,y2=r['bbox'];points=np.array([[x1,y1,1],[x2,y1,1],[x2,y2,1],[x1,y2,1]])@matrix.T
            if not np.isfinite(points).all() or np.any(abs(points[:,2])<1e-10):raise ValueError('Nieprawidłowa projekcja AZ')
            xy=points[:,:2]/points[:,2:];box=[float(xy[:,0].min()),float(xy[:,1].min()),float(xy[:,0].max()),float(xy[:,1].max())]
            if box[0]<0 or box[1]<0 or box[2]>w or box[3]>h:raise ValueError('Znak poza nowym cropem')
            projected.append(dict(character=r.get('char') or ALPHABET[r['class_id']],bbox=box,confidence=1.,method='source_geometry_projection',source_kind='external_reference'))
        except (ValueError,KeyError,IndexError) as exc:errors.append(str(exc))
    return dict(characters=projected,source_character_annotations=original,character_geometry_transfer=dict(status=('validated_external_projection' if accepted_source else 'requires_review') if not errors else 'requires_geometry_fix',errors=errors),status='needs_fix',gold_state=dict(approved=False,excluded=False,candidate=False))


@_resource_write
def reconcile_reference_selection(campaign,*,progress=None,collection_id=None):
    """Repair the existing native resources, without photo import or split writes.

    Called from the Z1 resources surface. Original scenes, XML snapshots and AZ
    revisions remain available; the native bindings express the active choice.
    """
    import copy,sqlite3,xml.etree.ElementTree as ET
    manifest=_read(campaign.get_ingest_manifest_path());project=campaign.get_active_project_name()
    root=campaign.get_project_root_dir(project);state=campaign.get_project_state_dir()
    rows={r['source_identity_sha256']:r for r in manifest['selected_images']
          if not collection_id or collection_id in r.get('collection_ids',[])}
    if not rows:raise ValueError('Wybrany zakres nie zawiera fotografii.')
    registry=AZRegistry.for_workspace(Path(campaign.state_file).parent);registry.initialize()
    pid=project_id_from_folder_name(root.name);preview=root/'3_cropped_characters/project_resources'
    index=ImageHashIndex(state/'image_hash_index.json')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    backup=state/'reference_reconciliation_history'/stamp
    if os.name=='nt':backup=Path('\\\\?\\'+str(backup.resolve()))
    backup.mkdir(parents=True)
    paths=[campaign.get_ingest_manifest_path(),campaign.get_plate_approved_set_path(project),preview/'metadata.json',preview/'extract_manifest.json']
    staging=root/'_staging/auto_annotations'
    xml_paths=[staging/'project_resources/annotations.xml']
    active=str(campaign.get_step2_staging_run() or '').strip()
    if not active:
        bundle=campaign.get_iteration_artifact_bundle(iteration_num=campaign.get_current_iteration_num()) or {}
        active=str((bundle.get('step2_active_run') or {}).get('run_dir') or '').strip()
    active_run=Path(active) if active else None
    if active_run and not active_run.is_absolute():active_run=staging/active_run
    if active_run and active_run.resolve().is_relative_to(root.resolve()) and (active_run/'annotations.xml').is_file() and active_run/'annotations.xml' not in xml_paths:
        xml_paths.append(active_run/'annotations.xml');paths.append(active_run/'run_manifest.json')
    for path in paths+xml_paths:
        if path.is_file():
            target=backup/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    with registry.database.read_connection() as source:
        with sqlite3.connect(backup/'alpr_registry.sqlite3') as target:source.backup(target)
    approved={photograph_sha256(e):e for e in campaign.list_plate_approved_entries()}
    result=dict(verified_manual_photographs=0,AT_newly_accepted_photographs=0,AT_conflict_photographs=0,
        normalized_plates=0,proposed_plates=0,normalization_preserved_manual=0,AZ_superseded=0,AZ_objects_with_selection=0,backup=str(backup))
    # Verified historical records were already imported. Re-read only their
    # evidence, using the existing fingerprint cache, not the photo population.
    recovered={};manual_gt={}
    for kind,source in _checkpoint_sources(rows):
        if kind!='recovered':continue
        for line in (source/'RECOVERY_MANIFEST.jsonl').read_text('utf-8-sig').splitlines():
            record=json.loads(line);sha=record['source_sha256']
            if sha not in rows:continue
            if record['role']=='MZ':
                original=record.get('original_item') or {};provenance=original.get('provenance') or {}
                text=(original.get('layout') or {}).get('plate_text_reading_order')
                if provenance.get('ground_truth_source') in ('manual_z2','manual_z3') and text and record.get('status_evidence'):
                    pair=record.get('ready') or dict(image_path=record['image_path'],label_path=record['label_path'])
                    if _recovery_pair_verified(source,pair,index):manual_gt.setdefault(sha,[]).append(record)
                continue
            if record['role']!='MT':continue
            acceptance=_verified_recovery_approval(source,record,index)
            if acceptance:
                recovered.setdefault(sha,[]).append(dict(provider='recovered',plates=_approval_plates(acceptance),historical_approval=acceptance,ready=True,mt_issues=[],record_id=record['record_id']))
    if progress:progress(25,'Uzgadniam ręczne AT i referencje zewnętrzne osobno dla każdej tablicy…')
    affected={};normalization=[];new_approved=[]
    for sha,row in rows.items():
        scenes=[s for s in [row.get('external_annotation')]+row.get('annotation_alternatives',[]) if s and s.get('provider')!='merged_references']
        uc=next((a for a in row.get('external_sources',[]) if a['kind']=='uc3m'),None)
        normalized=None
        if uc:
            source_data=_read(uc['label'])
            if any(len(p.get('poly_coord') or []) in (5,6) for p in source_data.get('lps',[])):
                normalized=parse_uc3m(source_data,[row['width'],row['height']],image_name=Path(uc['path']).name)
                scenes=[s for s in scenes if s['provider']!='uc3m']+[normalized]
                for p in normalized['plates']:
                    n=p.get('polygon_normalization')
                    if n:
                        normalization.append(dict(sha=sha,name=Path(uc['path']).name,source_index=p['source_index'],**n))
                        result['normalized_plates' if n['status']=='normalized_reference' else 'proposed_plates']+=1
        if sha not in recovered and normalized is None:continue
        if sha in recovered:
            result['verified_manual_photographs']+=1
            scenes=[s for s in scenes if s['provider']!='recovered']+recovered[sha]
        _restore_manual_text_components(scenes,manual_gt.get(sha,[]))
        current=approved.get(sha)
        if current and current.get('approval_basis') not in ('retained_historical','external_provider_reference'):
            scenes.append(dict(provider='native_project_approved',plates=_approval_plates(current),historical_approval=current))
        merged=merge_reference_scenes(scenes,[row['width'],row['height']])
        row['annotation_alternatives']=scenes;row['external_annotation']=merged
        row['annotation_quality']='ready' if merged['ready'] else 'needs_fix' if merged['plates'] else 'missing'
        affected[sha]=row
        conflicts=any((p.get('attributes') or {}).get('reference_version_conflict')=='true' for p in merged['plates'])
        if conflicts:result['AT_conflict_photographs']+=1
        accepted=[p for p in merged['plates'] if p.get('reference_accepted')]
        if accepted and (sha in recovered or normalized):
            history=(recovered.get(sha) or [{}])[0].get('historical_approval') or current or {}
            new_approved.append({**history,**dict(image_name=row['name'],source_image_path=row['target_path'],source_file_sha256=row['content_sha256'],source_image_id='img-sha256-'+sha,width=row['width'],height=row['height'],plates=[dict(polygon=p['quad'],confidence=1.,attributes=provider_plate_attributes(dict(provider=p['provider']),p,sha)) for p in accepted],plate_count=len(accepted),approval_basis='retained_historical' if sha in recovered else 'external_provider_reference',human_verified=sha in recovered,approved_from_run=str(root/'_staging/auto_annotations/project_resources'),approved_from_xml=str(root/'_staging/auto_annotations/project_resources/annotations.xml'))})
            if sha not in approved:result['AT_newly_accepted_photographs']+=1
    identity={r['name']:sha for sha,r in rows.items()}
    for path in xml_paths:
        tree=ET.parse(path);changed=False
        added_names=[]
        if path.parent.name!='project_resources':
            represented={n.get('name') for n in tree.findall('.//image')}
            for row in affected.values():
                if row['name'] in represented or row.get('annotation_quality')=='ready':continue
                # Previously photo-level-approved objects may have hidden an
                # extra provider plate. Add it to the existing resumable queue;
                # source_input_dir already points to the native complete pool.
                ET.SubElement(tree.getroot(),'image',id=str(len(represented)),name=row['name'],width=str(row['width']),height=str(row['height']))
                represented.add(row['name']);added_names.append(row['name'])
        for image in tree.findall('.//image'):
            sha=identity.get(image.get('name'));row=affected.get(sha)
            if not row:continue
            nodes=[n for n in image if n.tag in ('polygon','box') and n.get('label')=='plate']
            # Unsaved-in-approval-set manual drafts and extra MT proposals are
            # native operator work; merge them per object rather than replacing.
            drafts=[];proposals=[]
            for n in nodes:
                attrs={a.get('name'):a.text or '' for a in n.findall('attribute')}
                if attrs.get('auto_proposal')=='true':proposals.append(copy.deepcopy(n));continue
                if attrs.get('manually_edited')=='true' and attrs.get('reference_selection') is None:
                    if n.tag=='polygon':
                        q=[[float(v) for v in point.split(',')] for point in n.get('points').split(';')]
                        drafts.append(dict(source_index=len(drafts),quad=q,bbox=[min(v[0] for v in q),min(v[1] for v in q),max(v[0] for v in q),max(v[1] for v in q)],attributes=attrs,characters=[]))
            scene=row['external_annotation']
            if drafts:scene=merge_reference_scenes([scene,dict(provider='native_project_approved',plates=drafts,review_pending=True)], [row['width'],row['height']])
            for n in nodes:image.remove(n)
            for p in scene['plates']:
                attrs=provider_plate_attributes(dict(provider=p.get('provider') or 'merged_references'),p,sha)
                if p.get('quad'):node=ET.SubElement(image,'polygon',label='plate',source='manual',occluded='0',points=';'.join(','.join(format(float(v),'.17g') for v in point) for point in p['quad']))
                else:node=ET.SubElement(image,'box',label='plate',source='manual',occluded='0',**dict(zip(('xtl','ytl','xbr','ybr'),map(str,p['bbox']))))
                for key,value in attrs.items():ET.SubElement(node,'attribute',name=key).text=str(value)
            for n in proposals:image.append(n)
            changed=True
        if changed:
            temporary=path.with_suffix('.reconciling.xml');tree.write(temporary,encoding='utf-8',xml_declaration=True);os.replace(temporary,path)
        if added_names:
            run_manifest=path.parent/'run_manifest.json';run=_read(run_manifest)
            run['reference_reconciliation_added_filenames']=sorted(set(run.get('reference_reconciliation_added_filenames',[]))|set(added_names))
            run['result_total_images']=len(tree.findall('.//image'))
            run['result_total_plates']=len(tree.findall(".//polygon[@label='plate']"))+len(tree.findall(".//box[@label='plate']"))
            _atomic_write(run_manifest,run);result['Z2_added_photographs']=len(added_names)
    campaign.save_ingest_manifest(manifest)
    update=campaign.upsert_plate_approved_entries(new_approved)
    if not update.get('ok'):raise ValueError('Nie zapisano wyboru AT: '+str(update))
    if progress:progress(70,'Uzgadniam aktywne wersje AZ, zachowując cropy i wszystkie rewizje…')
    az=_read(preview/'metadata.json')
    scoped_az={key:r for key,r in az.items() if r.get('source_file_sha256') in rows} if collection_id else az
    _restore_accepted_presentation_provenance(state,scoped_az,result)
    _restore_manual_crop_text(scoped_az,manual_gt,result)
    _select_existing_az_objects(registry,pid,scoped_az,rows,result)
    _atomic_write(preview/'metadata.json',az);_atomic_write(index.path,index.data)
    _bind_imported_preview_source(campaign,preview,reference_reconciliation=True)
    campaign.set_step3_preview_dir(str(preview))
    result['normalization']=normalization
    result['remaining_normalization_photographs']=len({r['sha'] for r in normalization if r['status']!='normalized_reference'})
    result['summary']=resource_summary(campaign)
    _atomic_write(backup/'result.json',result)
    campaign.append_project_history_event('resources','Uzgodniono pierwszeństwo referencji AT/GT/AZ i wielokąty UC3M',status='ok',details={k:v for k,v in result.items() if k!='normalization'})
    if progress:progress(100,'Referencje uzgodnione. Niejednoznaczne narożniki są propozycjami w Z2.')
    return dict(result['summary'],reference_reconciliation=result)


def _restore_accepted_presentation_provenance(state,metadata,result):
    """Undo presentation-only reclassification from a native verified snapshot.

    Compare the current reference proof/revision and exact label coordinates;
    never restore over a manual edit or a changed annotation revision.
    """
    from .gui.z3_review_runtime import external_character_reference_is_current,external_character_digest
    snapshots=sorted((state/'reference_reconciliation_history').glob('*/3_cropped_characters/project_resources/metadata.json'))
    if not snapshots:return
    previous=_read(snapshots[0]);repaired=0
    for key,current in metadata.items():
        old=previous.get(key)
        if not old or not external_character_reference_is_current(current):continue
        if (old.get('az_reuse') or {}).get('az_revision_id')!=(current.get('az_reuse') or {}).get('az_revision_id'):continue
        if external_character_digest(old)!=external_character_digest(current):continue
        if any((old.get('gold_state') or {}).get(k)!=(current.get('gold_state') or {}).get(k) for k in ('approved','excluded')):continue
        # Native accepted references have immutable provider annotations. Only
        # their imported rendering metadata is restored, not text or selection.
        if old.get('characters')!=current.get('characters') or old.get('gold_state')!=current.get('gold_state'):
            old_chars={(c['character'],tuple(c['bbox'])):c for c in old['characters']}
            for char in current['characters']:
                original=old_chars.get((char['character'],tuple(char['bbox'])))
                if not original:continue
                if char.get('source_kind')=='ocr' and original.get('source_kind') in {'uc3m','wasilewski','external_reference','recovered_legacy'}:
                    char['source_kind']=original['source_kind']
                if char.get('source_batch_id')=='' and 'source_batch_id' not in original:char.pop('source_batch_id')
            before=old.get('gold_state') or {};after=current.get('gold_state') or {}
            changes={k for k in set(before)|set(after) if before.get(k)!=after.get(k)}
            if changes<={'candidate','approved_from_bucket','excluded_reason'} and not after.get('approved_from_bucket') and not after.get('excluded_reason'):
                current['gold_state']=old['gold_state']
            repaired+=1
    result['presentation_provenance_repaired']=repaired


def _restore_manual_text_components(scenes,records):
    for record in records:
        original=record['original_item'];text=original['layout']['plate_text_reading_order'];provenance=original['provenance']
        bag=Counter(c['character'] for c in original.get('characters',[]))
        candidates=[]
        for scene in scenes:
            for plate in scene.get('plates',[]):
                if plate.get('characters') and bag==Counter(c.get('char') or ALPHABET[c['class_id']] for c in plate['characters']):candidates.append(plate)
        # A unique source reference inside this SHA is an object match. No OCR
        # transcription is inferred from filenames, masked positions or AZ order.
        if not candidates:
            own=[s for s in scenes if s.get('provider')=='recovered']
            if len(own)==1 and len(own[0]['plates'])==1 and len({r['original_item']['provenance'].get('source_annotation_id') for r in records})==1:candidates=own[0]['plates']
        if not candidates:
            own=[p for s in scenes if s.get('provider')=='recovered' for p in s.get('plates',[])]
            supplier=[p for s in scenes if s.get('provider')=='wasilewski' for p in s.get('plates',[])]
            candidates=_unique_partial_manual_match(supplier,own,text)
            if candidates:candidates[0].setdefault('attributes',{})['character_reference_requires_review']='true'
        if len(candidates)!=1:continue
        attrs=candidates[0].setdefault('attributes',{})
        if attrs.get('ground_truth_text') and attrs['ground_truth_text']!=text:
            attrs['ground_truth_alternatives']=json.dumps(sorted({attrs['ground_truth_text'],text}));attrs['ground_truth_conflict']='true';continue
        attrs.update(ground_truth_text=text,ground_truth_source=provenance['ground_truth_source'],GT_reference_trust='3',GT_reference_provider='recovered_manual',GT_reference_record=record['record_id'])


def _unique_partial_manual_match(supplier,own,text):
    """Link an existing full manual GT to a unique incomplete Was reference.

    No text is reconstructed: the full text and labels already have verified
    manual provenance. Require one missing supplier label and source geometry
    support; ambiguous matches remain unresolved. UC3M masking is not involved.
    """
    bag=Counter(text);matches=[]
    for plate in supplier:
        labelled=Counter(c.get('char') or ALPHABET[c['class_id']] for c in plate.get('characters',[]))
        if not labelled or sum(bag.values())-sum(labelled.values())!=1:continue
        if labelled-bag:continue
        if not any(_plate_iou(p,plate)>=.5 for p in own):continue
        matches.append(plate)
    return matches if len(matches)==1 else []


def _restore_manual_crop_text(az,manual_gt,result):
    from .gui.z3_review_runtime import build_review_reference_snapshot
    count=0
    for crop in az.values():
        sha=crop.get('source_file_sha256');sid=crop.get('source_annotation_id')
        records=[r for r in manual_gt.get(sha,[]) if r['original_item']['provenance'].get('source_annotation_id')==sid]
        texts={r['original_item']['layout']['plate_text_reading_order'] for r in records}
        if len(texts)!=1:continue
        record=records[0];text=next(iter(texts))
        if crop.get('ground_truth_text') and crop['ground_truth_text']!=text:continue
        crop.update(ground_truth_text=text,ground_truth_source=record['original_item']['provenance']['ground_truth_source'],GT_reference_record=record['record_id'])
        complete=all(c in ALPHABET for c in text) and Counter(text)==Counter(c.get('character') for c in crop.get('characters',[]))
        crop['ocr_reference']=dict(complete=complete,text=text if complete else None,scope='verified_historical_manual_text',record_id=record['record_id'])
        state=crop.get('review_state') or {}
        if state.get('source')=='retained_historical_az':state['approved_reference']=build_review_reference_snapshot(crop)
        count+=1
    result['manual_GT_crop_references']=count


def _select_existing_az_objects(registry,pid,az,rows,result):
    """Choose an AZ representation only with a unique within-photo match.

    Original character labels identify a supplier reference within the same SHA;
    matching does not infer a full OCR transcription or invent a legacy matrix.
    """
    groups={};legacy_ids={}
    for crop in az.values():
        if crop.get('append_provenance',{}).get('package_id','').startswith('recovered'):
            legacy_ids.setdefault(crop.get('source_file_sha256'),set()).add(crop.get('source_annotation_id'))
    for key,crop in az.items():
        sha=crop.get('source_file_sha256');row=rows.get(sha)
        if not row:continue
        scenes=[s for s in [row.get('external_annotation')]+row.get('annotation_alternatives',[]) if s and s.get('provider')=='wasilewski']
        plates=[p for s in scenes for p in s.get('plates',[])]
        unique={p['source_index']:p for p in plates};sid=crop.get('source_annotation_id','')
        matches=[]
        if sid.startswith('wasilewski:'):matches=[int(sid.split(':')[1])]
        elif crop.get('append_provenance',{}).get('package_id','').startswith('recovered'):
            own={json.dumps(p.get('quad'),sort_keys=True):p for s in row.get('annotation_alternatives',[]) if s.get('provider')=='recovered' for p in s.get('plates',[])}
            if len(own)==1 and len(legacy_ids.get(sha,()))==1:
                # Geometry can prove that supplier and reviewed AZ describe
                # the same object even when their character labels disagree.
                matches=[i for i,p in unique.items() if _plate_iou(next(iter(own.values())),p)>=.5]
            if len(matches)!=1:
                bag=Counter(c.get('character') for c in crop.get('characters',[]))
                matches=[i for i,p in unique.items() if bag and bag==Counter(c.get('char') or ALPHABET[c['class_id']] for c in p.get('characters',[]))]
            if len(matches)!=1 and crop.get('ground_truth_source') in ('manual_z2','manual_z3') and (crop.get('ocr_reference') or {}).get('complete'):
                partial=_unique_partial_manual_match(list(unique.values()),list(own.values()),crop['ground_truth_text'])
                if partial:matches=[partial[0]['source_index']]
        if len(matches)==1:
            object_id='img-sha256-'+sha+'/wasilewski:'+str(matches[0])
            groups.setdefault(object_id,[]).append((key,crop))
    with registry.database.transaction() as connection:
        for object_id,items in groups.items():
            recovered=[(k,c) for k,c in items if c.get('append_provenance',{}).get('package_id','').startswith('recovered') and not (c.get('gold_state') or {}).get('excluded')]
            if not recovered:continue
            # Conflicting same-trust historical variants require version choice.
            approved=[(k,c) for k,c in items if (c.get('gold_state') or {}).get('approved') and not (c.get('gold_state') or {}).get('excluded')]
            contenders=approved or recovered
            signatures={json.dumps(c.get('characters'),sort_keys=True) for _,c in contenders}
            choices={c['annotation_selection'].get('selected_crop') for _,c in items if (c.get('annotation_selection') or {}).get('operator_choice')}
            chosen=next(iter(choices)) if len(choices)==1 else None
            conflict=len(signatures)>1 and chosen is None
            active=chosen or (min(k for k,_ in contenders) if not conflict else None)
            for key,crop in items:
                crop['annotation_selection']=dict(policy='manual_external_prediction.v1',object_id=object_id,active=key==active,selected_crop=active,operator_choice=chosen is not None,requires_version_selection=conflict and (key,crop) in contenders,reason='version_selection_required' if conflict else 'operator_choice' if chosen else 'reviewed_historical_AZ_precedes_supplier')
                status='version_selection_required' if conflict and (key,crop) in contenders else 'approved' if key==active and approved else 'accepted_external_reference' if key==active else 'superseded_by_reference'
                connection.execute('UPDATE project_crop_az SET effective_status=? WHERE project_id=? AND crop_id=?',(status,pid,crop['crop_id']))
                crop.setdefault('az_reuse',{})['effective_status']=status
                if key!=active:result['AZ_superseded']+=1
            result['AZ_objects_with_selection']+=1

def _read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))

def _inside(root,relative):
    path=(root/relative).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Ścieżka poza pakietem: '+str(relative))
    return path

@lru_cache(maxsize=8)
def _recovery_index(path,size,mtime):
    return _read(path)

def _recovery_pair_verified(root,ready,index):
    manifest=root/'TRANSFER_SHA256.json'
    if not manifest.is_file():return False
    stat=manifest.stat();entries=_recovery_index(str(manifest),stat.st_size,stat.st_mtime_ns)
    for field in ('image_path','label_path'):
        relative=ready[field];path=_inside(root,relative);expected=entries.get(relative)
        if not isinstance(expected,dict) or index.fingerprint(path)!=expected.get('sha256') or path.stat().st_size!=expected.get('bytes'):return False
    return True

def discover_sources(root):
    """Recognize individual sources or a disk containing the documented collections."""
    root=Path(root).resolve(strict=True)
    if (root/'RECOVERY_MANIFEST.jsonl').is_file():return [('recovered',root)]
    if (root/'train.txt').is_file() and (root/'test.txt').is_file():return [('uc3m',root)]
    if (root/'images').is_dir() and (root/'labels').is_dir():return [('wasilewski',root)]
    found=[]
    for kind,relative in [('photographs','Szuderski/SAMPLE_10K'),('wasilewski','Wasilewski/prawdziwe'),('uc3m','UC3M-LP'),('recovered','ALPR_OWN_1000_READY_RTX')]:
        for base in (root,root/'obrazy_trening_dyplom'):
            path=base/relative
            if path.is_dir() and (kind,str(path)) not in [(k,str(p)) for k,p in found]:found.append((kind,path))
    return found or [('photographs',root)]


# Keys describe the adapter on disk. A collection ID and its editable display
# name belong to the ingest manifest independently of this dispatch table.
IMPORT_FORMATS = {
    'photographs': 'Fotografie bez anotacji',
    'uc3m': 'JSON z listami train/test (UC3M-LP)',
    'wasilewski': 'Etykiety Detect 38 klas (obrazy i pliki TXT)',
    'recovered': 'Pakiet historyczny z manifestem odzysku',
}


def import_sources(root, format_key=None):
    if format_key is None:
        return discover_sources(root)
    if format_key not in IMPORT_FORMATS:
        raise ValueError('Nieobsługiwany format zasobu.')
    path = Path(root).resolve(strict=True)
    if not path.is_dir():
        raise ValueError('Wskaż katalog zbioru.')
    if format_key == 'photographs':
        return [(format_key, path)]
    required = {'recovered': ('RECOVERY_MANIFEST.jsonl',), 'uc3m': ('train.txt', 'test.txt'),
                'wasilewski': ('images', 'labels')}[format_key]
    if not all(((path/name).is_dir() if format_key=='wasilewski' else (path/name).is_file()) for name in required):
        raise ValueError('Folder nie odpowiada formatowi. Potrzebne elementy: '+', '.join(required))
    return [(format_key,path)]

def _pose_ready(plates,size):
    return bool(plates) and all(p.get('quad') and analyze_quad(p['quad'],size).status=='VALID' for p in plates)

def _recover_scene(root,r,index):
    ready=r.get('ready');image=_inside(root,(ready or {}).get('image_path') or r['source_image_path'])
    with Image.open(image) as im:size=list(im.size)
    plates=[]
    if ready:
        label=_inside(root,ready['label_path'])
        for number,line in enumerate(label.read_text('utf-8-sig').splitlines()):
            v=list(map(float,line.split()))
            if len(v)!=13 or v[0]!=0:raise ValueError('Nieprawidłowa etykieta MT_READY: '+str(label))
            quad=[[v[i]*size[0],v[i+1]*size[1]] for i in range(5,13,2)]
            plates.append(dict(source_index=number,quad=quad,bbox=[min(p[0] for p in quad),min(p[1] for p in quad),max(p[0] for p in quad),max(p[1] for p in quad)],characters=[],mz_issues=[]))
    else:
        for number,p in enumerate((r.get('approval') or {}).get('plates',[])):
            q=p.get('polygon')
            if q:plates.append(dict(source_index=number,quad=q,bbox=[min(x[0] for x in q),min(x[1] for x in q),max(x[0] for x in q),max(x[1] for x in q)],characters=[],mz_issues=[]))
    approval=_verified_recovery_approval(root,r,index)
    if approval:
        # Use the actual reviewed snapshot, including manual attributes and GT;
        # READY eligibility is a separate split/protection decision.
        plates=_approval_plates(approval)
    verified=bool(approval or (ready and _recovery_pair_verified(root,ready,index)))
    return image,size,dict(provider='recovered',plates=plates,mt_issues=[] if approval else list(r.get('exclusion_reasons',[]))+(['RECOVERY_PAIR_NOT_VERIFIED'] if ready and not verified else []),historical_approval=approval or (r.get('approval') if verified else None),ready=bool(verified and r.get('approval')),dataset_exclusion_reasons=list(r.get('exclusion_reasons',[])))


def _approval_plates(approval):
    result=[]
    for number,p in enumerate(approval.get('plates',[])):
        q=p.get('polygon')
        if q:result.append(dict(source_index=number,quad=q,bbox=[min(v[0] for v in q),min(v[1] for v in q),max(v[0] for v in q),max(v[1] for v in q)],characters=[],attributes=dict(p.get('attributes') or {}),mz_issues=[]))
    return result


def _verified_recovery_approval(root,r,index):
    """Verify historical manual AT independently from dataset admissibility."""
    approval=r.get('approval') or {};info=r.get('image_info') or {}
    if not approval or info!=r.get('approved_image_info') or info.get('exif_orientation',1)!=1:return None
    if r.get('binding') not in ('approved_set_and_paired_export_manifest_and_labels_match','approved_original_corner_indices_preserved__legacy_export_vertex_permutation_proved'):return None
    pair=dict(image_path=r['source_image_path'],label_path=r.get('approved_label_path'))
    if not pair['label_path'] or not _recovery_pair_verified(root,pair,index):return None
    manifest=root/'TRANSFER_SHA256.json';stat=manifest.stat();entries=_recovery_index(str(manifest),stat.st_size,stat.st_mtime_ns)
    if index.fingerprint(root/'RECOVERY_MANIFEST.jsonl')!=(entries.get('RECOVERY_MANIFEST.jsonl') or {}).get('sha256'):return None
    if index.fingerprint(_inside(root,r['source_image_path']))!=r['source_sha256']:return None
    size=[info['width'],info['height']]
    if [approval.get('width'),approval.get('height')]!=size or not _pose_ready(_approval_plates(approval),size):return None
    return approval

def _descriptors(kind,root):
    if kind=='recovered':
        for line in (root/'RECOVERY_MANIFEST.jsonl').read_text('utf-8-sig').splitlines():
            r=json.loads(line)
            if r['role']=='MT':yield dict(kind=kind,root=root,recovery=r,image=root/r['source_image_path'],split=r.get('historical_split',''))
    elif kind in ('uc3m','wasilewski'):
        for provider,split,image,label in source_pairs(root,provider=kind):
            yield dict(kind=provider,root=root,image=image,label=label,split=split)
    else:
        for image in sorted(root.rglob('*')):
            if image.is_file() and image.suffix.lower() in EXTENSIONS:yield dict(kind=kind,root=root,image=image,split='')

def _copy(source,target,index):
    digest=index.fingerprint(source)
    if target.is_file() and index.fingerprint(target)==digest:return
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix(target.suffix+'.importing')
    shutil.copyfile(source,temporary)
    if index.fingerprint(temporary)!=digest:raise ValueError('Niezgodna kopia: '+str(source))
    os.replace(temporary,target)

def _adopt_reserved_native_references(items,policy,raw,index,receipts=None):
    from .ranking.photo_material import DirectoryMaterial
    from .ranking.photo_reference import complete,digest
    receipts=dict(receipts or {})
    for directory in policy.reserved_materials(items):
        version=digest(directory/'reference.json')
        previous=receipts.get(str(directory),{})
        descriptor=_read(directory/'material.json')
        interested={image['source_file_sha256'] for image in descriptor['images'].values()}
        if previous.get('reference_sha256')==version and interested<=set(previous.get('processed_sources',[])):continue
        material=DirectoryMaterial(directory);reference=material.reference()
        for key,image in material.images.items():
            sha=image['source_file_sha256'];row=items.get(sha)
            state=reference.state(key)
            if row is None:
                source=material.verify(key)
                if image['exif_orientation']!=1:
                    temporary=raw/(sha+'.normalized.png')
                    material.image(key).save(temporary)
                    content=index.fingerprint(temporary);target=raw/(content+'.png')
                    if not target.exists():os.replace(temporary,target)
                    else:temporary.unlink()
                else:
                    content=sha;target=raw/(sha+source.suffix.lower());_copy(source,target,index)
                row=dict(name=target.name,source_path=str(target),target_path=str(target),content_sha256=content,source_identity_sha256=sha,source_image_id='img-sha256-'+sha,width=image['width'],height=image['height'],external_sources=[dict(kind='native_reference',root=str(material.root),path=str(source),split='test')],annotation_priority=0,annotation_quality='missing',external_annotation=None,source_split='test')
                items[sha]=row
            if not row or not complete(state) or image['width']!=row['width'] or image['height']!=row['height']:continue
            row['native_reference_binding']=dict(directory=str(directory),reference_sha256=digest(reference.path),image_id=key)
            if (row.get('external_annotation') or {}).get('provider')=='uc3m':continue
            plates=[]
            for number,obj in enumerate(state['objects']):
                quad=obj.get('quad')
                if quad:plates.append(dict(source_index=number,quad=quad,bbox=[min(p[0] for p in quad),min(p[1] for p in quad),max(p[0] for p in quad),max(p[1] for p in quad)],characters=[],mz_issues=[],source_text=obj.get('gt_text',''),reference_scope=obj.get('text_state',''),text_exclusion_reason=obj.get('text_exclusion_reason',''),native_object_id=obj.get('object_id')))
            if state['presence']=='PRESENT' and len(plates)!=len(state['objects']):continue
            previous=row.get('external_annotation')
            if previous and previous not in row.get('annotation_alternatives',[]):row.setdefault('annotation_alternatives',[]).append(previous)
            row['external_annotation']=dict(provider='native_reference',plates=plates,mt_issues=[],ready=True,explicit_negative=state['presence']=='NO_PLATES')
            row['annotation_quality']='ready';row['annotation_priority']=4
        receipts[str(directory)]=dict(reference_sha256=version,processed_sources=sorted(interested))
    return receipts

def _crop_package(root,rows,index,*,package_id,output,progress=None):
    """Validated adapter objects feed the existing AZ transport and PZ2 materializer."""
    import cv2
    crops=[];approvals={};problems=[]
    for number,r in enumerate(rows):
        if progress and number%50==0:progress(78,f"Przygotowanie cropów {r['kind']}: {number}/{len(rows)}")
        try:
            source=Path(r['image']);size=r['size'];sha=r['source_sha256'];scene=r['scene']
            for plate in scene.get('plates',[]):
                if not plate.get('characters'):continue
                try:
                    trace,boxes=prepare_mz(plate,size)
                    geometry=hashlib.sha256(json.dumps(dict(quad=plate.get('quad'),bbox=plate.get('bbox')),sort_keys=True).encode()).hexdigest()
                    identity=build_pz1_crop_identity(source_image_id='img-sha256-'+sha,source_annotation_id=r['kind']+':'+str(plate['source_index']),source_geometry_hash=geometry,rectify=trace['profile']!='bbox_crop',interpolation='linear',output_width=trace['output_size'][0],output_height=trace['output_size'][1])
                    identity['crop_contract'].update(generator='ExternalAnnotationAdapter',contract_version='external_crop.v1',geometry_domain=trace['profile'])
                    ident=compute_crop_identity_sha256(identity);path=output/(ident+'.png')
                    if not path.exists():
                        import numpy as np
                        im=cv2.imdecode(np.fromfile(source,dtype=np.uint8),cv2.IMREAD_COLOR)
                        if im is None:raise ValueError('Nie można odczytać rastra do przygotowania cropu')
                        crop=render_mz(im,trace)
                        path.parent.mkdir(parents=True,exist_ok=True)
                        ok,encoded=cv2.imencode('.png',crop)
                        if not ok:raise ValueError('Nie zapisano cropu')
                        encoded.tofile(path)
                    w,h=trace['output_size']
                    chars=[dict(character=ALPHABET[b['class_id']],bbox=[v/(w if i%2==0 else h) for i,v in enumerate(b['bbox'])],row=1,method='external_reference',source_kind=r['kind'],confidence=1.) for b in boxes]
                    payload=canonicalize_az_payload(dict(crop_identity_sha256=ident,characters=chars,layout=dict(kind='2R' if plate.get('layout')=='two_row' else '1R' if plate.get('layout')=='single_row' else '',confirmed=False),gold_state=dict(approved=False),status='reference_validated'))
                    az=AZPackageAZ(payload,compute_az_payload_sha256(payload),'external_reference','reference_validated','provider_geometry_validated',None,None,None,None)
                    crops.append(AZPackageCrop(len(crops),ident,identity,ident,crop_contract_sha256(identity['crop_contract']),sha,path.name,path,index.fingerprint(path),path.stat().st_size,w,h,az,dict(image_preparation=trace,material_origin='original')))
                except (ValueError,OSError) as exc:problems.append(dict(source_sha256=sha,plate=plate['source_index'],reason=str(exc)))
        except (ValueError,OSError) as exc:problems.append(dict(source_sha256=r['source_sha256'],reason=str(exc)))
    return AZPackage(root,package_id,datetime.now(timezone.utc).isoformat(),dict(kind='external_resource_adapter'),tuple(crops),()),approvals,problems

def _legacy_package(root,index,output):
    crops=[];approvals={};problems=[]
    for line in (root/'RECOVERY_MANIFEST.jsonl').read_text('utf-8-sig').splitlines():
        r=json.loads(line)
        if r['role']!='MZ':continue
        ready=r.get('ready');path=_inside(root,(ready or {}).get('image_path') or r['image_path']);label=_inside(root,(ready or {}).get('label_path') or r['label_path'])
        try:
            with Image.open(path) as im:w,h=im.size
            prov=r['original_item'].get('provenance',{});geometry=prov.get('source_geometry_hash') or hashlib.sha256(r['record_id'].encode()).hexdigest()
            identity=build_pz1_crop_identity(source_image_id='img-sha256-'+r['source_sha256'],source_annotation_id=prov.get('source_annotation_id') or r['record_id'],source_geometry_hash=geometry,rectify=False,interpolation='linear',output_width=w,output_height=h)
            identity['crop_contract'].update(generator='RecoveredLegacy',contract_version='recovered_legacy.v1',geometry_domain='legacy_crop_no_new_rectification',artifact_sha256=index.fingerprint(path))
            ident=compute_crop_identity_sha256(identity);chars=[]
            for number,row in enumerate(label.read_text('utf-8-sig').splitlines()):
                v=list(map(float,row.split()));cid=int(v[0]);cx,cy,bw,bh=v[1:]
                if not 0<=cid<36 or bw<=0 or bh<=0:raise ValueError('Nieprawidłowa klasa/geometria AZ')
                box=[cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2]
                if min(box)<-1e-6 or max(box)>1+1e-6:raise ValueError('AZ poza cropem')
                original_chars=r['original_item'].get('characters',[])
                reading_row=int(original_chars[number].get('reading_row',1)) if len(original_chars)==r.get('objects') else 1
                chars.append(dict(character=ALPHABET[cid],bbox=[min(1.,max(0.,x)) for x in box],row=max(1,reading_row),method='retained_historical',source_kind='recovered_legacy',confidence=1.))
            approved=bool(ready and r.get('status_evidence') and _recovery_pair_verified(root,ready,index))
            verified_reference=bool(r.get('status_evidence') and _recovery_pair_verified(root,ready or dict(image_path=r['image_path'],label_path=r['label_path']),index))
            status='perfect' if approved else 'reference_validated' if verified_reference else 'needs_fix'
            payload=canonicalize_az_payload(dict(crop_identity_sha256=ident,characters=chars,layout=dict(kind='2R' if r.get('layout',{}).get('plate_layout')=='two_row' else '1R',confirmed=approved),gold_state=dict(approved=approved),status=status))
            az=AZPackageAZ(payload,compute_az_payload_sha256(payload),'recovered_legacy',status,'historical_approval' if approved else 'historical_reference_validated' if verified_reference else 'external_pending_review',None,None,None,None)
            preparation=dict(profile='legacy_crop_no_new_rectification',rectification_applied=False,output_size=[w,h],source_to_crop=None,geometry_trace_state='legacy_not_available',geometry_rematch_required_for_new_homography=True)
            crops.append(AZPackageCrop(len(crops),ident,identity,ident,crop_contract_sha256(identity['crop_contract']),r['source_sha256'],path.name,path,index.fingerprint(path),path.stat().st_size,w,h,az,dict(image_preparation=preparation,material_origin='original')))
            if approved:approvals[ident]=r.get('status_evidence')
        except (ValueError,OSError) as exc:problems.append(dict(record=r['record_id'],reason=str(exc)))
    return AZPackage(root,'recovered-'+index.fingerprint(root/'RECOVERY_MANIFEST.jsonl')[:20],datetime.now(timezone.utc).isoformat(),dict(kind='recovered_legacy'),tuple(crops),()),approvals,problems

def _import_existing_protections(workspace,sources,policy):
    """Consume existing indexed partitions; do not scan previous datasets."""
    validation=set();test=set();groups={}
    index_path=workspace.parent/'common_group_assignments.json'
    if index_path.is_file():
        records=_read(index_path)
        if isinstance(records,list):
            for record in records:
                hashes=record.get('source_sha256',[])
                if isinstance(hashes,str):hashes=[hashes]
                groups[record['group_id']]=hashes
                if record.get('split')=='val':validation.update(hashes)
                elif record.get('split')=='test':test.update(hashes)
    for kind,root in sources:
        if kind!='recovered':continue
        path=root/'PROTECTED_SOURCES.json'
        if path.is_file():
            protection=_read(path)
            strict=set(protection.get('protected',{}))
            if strict:policy.reserve(strict,track='RECOVERED_BENCHMARK_PROTECTION')
        for line in (root/'RECOVERY_MANIFEST.jsonl').read_text('utf-8-sig').splitlines():
            row=json.loads(line)
            if row.get('historical_split')=='test':test.add(row['source_sha256'])
            elif row.get('historical_split')=='val':validation.add(row['source_sha256'])
    if groups:policy.bind_groups(groups)
    if validation:policy.reserve(validation,track='IMPORTED_HISTORICAL_VAL',exclude_val=False)
    if test:policy.reserve(test,track='IMPORTED_HISTORICAL_TEST')

def _checkpoint_sources(items):
    roots={}
    for row in items.values():
        for alias in row.get('external_sources',[]):
            kind=alias['kind'];image=Path(alias['path']);root=alias.get('root')
            if root:root=Path(root)
            elif kind in ('uc3m','wasilewski') and alias.get('label'):root=Path(alias['label']).parent.parent
            elif kind=='recovered':root=next((p for p in image.parents if (p/'RECOVERY_MANIFEST.jsonl').is_file()),None)
            elif 'SAMPLE_10K' in image.parts:root=Path(*image.parts[:image.parts.index('SAMPLE_10K')+1])
            else:root=image.parent
            if root:roots[(kind,str(root))]=(kind,root)
    return list(roots.values())

def _discard_uncommitted_project_split(campaign,manifest,policy,project_id):
    """Recover a pre-commit split draft after an interrupted import.

    Explicit Z2/test-cohort reservations are never changed. Only this importer's
    own provisional tracks may be rebuilt, before leaving E1 and before any run.
    """
    if manifest.get('source_assignment_committed') or campaign.get_current_step()!=1 or campaign.get_step1_status()=='approved':return
    with policy.database.transaction() as connection:
        if connection.execute('SELECT 1 FROM training_runs WHERE project_id=? LIMIT 1',(project_id,)).fetchone():return
        for split in ('val','test'):
            name='PROJECT_SPLIT_'+project_id+'_'+split
            tid='TEST-'+hashlib.sha256(name.encode()).hexdigest()
            connection.execute('UPDATE reservations SET active=0 WHERE track_id=?',(tid,))

def _resume_crop_packages(items,sources,index,state_dir,progress):
    packages=[]
    for kind,root in sources:
        if kind=='recovered':packages.append(_legacy_package(root,index,state_dir/'external_crops'));continue
        if kind not in ('uc3m','wasilewski'):continue
        rows=[];seen=set()
        for sha,row in items.items():
            aliases=[a for a in row.get('external_sources',[]) if a['kind']==kind]
            if not aliases:continue
            scenes=[row.get('external_annotation')]+row.get('annotation_alternatives',[])
            for scene in scenes:
                if not scene or scene.get('provider')!=kind:continue
                identity=(sha,json.dumps(scene,sort_keys=True))
                if identity in seen:continue
                seen.add(identity);source=Path(aliases[0]['path'])
                with Image.open(source) as image:size=list(image.size)
                rows.append(dict(kind=kind,image=str(source),size=size,source_sha256=sha,scene=scene))
        packages.append(_crop_package(root,rows,index,package_id=kind+'-'+hashlib.sha256(str(root).encode()).hexdigest()[:20],output=state_dir/'external_crops',progress=progress))
    return packages

def append_project_resources(campaign,source_root,*,progress=None,input_collection=None,format_key=None):
    state_dir=campaign.get_project_state_dir()
    if state_dir is None:raise ValueError('Najpierw otwórz projekt Wizarda.')
    with _write_lock(state_dir/'resource_import'):
        return _append_project_resources(campaign,source_root,progress=progress,input_collection=input_collection,format_key=format_key)

def reconcile_project_resource_identities(campaign,*,progress=None):
    """Persist SHA keys in the existing AT store without importing photographs."""
    state=campaign.get_project_state_dir()
    if state is None:raise ValueError('Najpierw otwórz projekt Wizarda.')
    with _write_lock(state/'resource_import'):
        index=ImageHashIndex(state/'image_hash_index.json')
        rows=(campaign.load_ingest_manifest() or {}).get('selected_images',[])
        for number,row in enumerate(rows,1):
            if index.fingerprint(row['target_path'])!=row['content_sha256']:
                raise ValueError('Zmieniona fotografia SHA-256: '+row['name'])
            if progress and number%250==0:progress(number/max(1,len(rows))*90,f'Sprawdzam SHA-256 fotografii: {number}/{len(rows)}')
        _atomic_write(index.path,index.data)
        path=campaign.get_plate_approved_set_path()
        if path and path.is_file():
            before=_read(path)
            normalized=campaign.load_plate_approved_set()
            if before.get('entries')!=normalized.get('entries'):
                backup=path.with_name(path.stem+'.before_sha256_'+hashlib.sha256(path.read_bytes()).hexdigest()[:16]+'.json')
                if not backup.exists():shutil.copy2(path,backup)
                if not campaign.upsert_plate_approved_entries([]).get('ok'):raise ValueError('Nie zapisano kluczy SHA-256 AT.')
            current=campaign.load_plate_approved_set().get('entries',{})
            historical={}
            for backup in sorted(path.parent.glob(path.stem+'.before_sha256_*.json')):
                for entry in _read(backup).get('entries',{}).values():
                    key=campaign.photograph_identity_key(entry)
                    saved=current.get(key)
                    if saved and entry.get('approved_at') and all(saved.get(f)==entry.get(f) for f in ('plates','width','height')):
                        previous=historical.get(key)
                        if previous is None or entry['approved_at']<previous['approved_at']:historical[key]=entry
            repairs=[dict(saved,approved_at=historical[key]['approved_at']) for key,saved in current.items() if key in historical and saved.get('approved_at')!=historical[key]['approved_at']]
            if repairs and not campaign.upsert_plate_approved_entries(repairs,preserve_approval_timestamp=False).get('ok'):
                raise ValueError('Nie przywrócono historycznych dat AT.')
        reconcile_imported_az_references(campaign,progress=progress)
        return resource_summary(campaign)

def _normalize_imported_preparation(preview,items,*,only_matches=False):
    """Upgrade early adapter metadata without changing a pixel or AZ decision."""
    path=preview/'metadata.json';data=_read(path);changed=False
    for row in data.values():
        source=items.get(row.get('source_file_sha256'))
        if only_matches and not source:continue
        if source:
            binding=dict(source_image=source['target_path'],source_image_name=source['name'],dataset_group=source['dataset_group'])
            if any(row.get(k)!=v for k,v in binding.items()):row.update(binding);changed=True
        value=row.get('image_preparation')
        if isinstance(value,str):
            row['image_preparation']=dict(profile=value,output_size=[row.get('plate_image_width'),row.get('plate_image_height')],geometry_trace_state='not_transported',source_to_crop=None,rectification_applied=False if 'legacy' in value or value=='bbox_crop' else None,geometry_rematch_required_for_new_homography=True)
            changed=True
    if changed:
        from .registry.pz2_append_materializer import _backup_metadata
        _backup_metadata(path);_atomic_write(path,data)

def _bind_imported_preview_source(campaign,preview,*,reference_reconciliation=False):
    """Record the native AT snapshot at transport, retaining each crop's origin.

    Imported crops need not equal the count of approved Pose targets. A later
    geometry edit must still invalidate this snapshot through the normal PZ1
    freshness check. Adding new photographs can extend an unchanged snapshot.
    """
    path=preview/'extract_manifest.json'
    from .gui.z3_approved_source import source_for_campaign
    from .gui.z3_extraction_sources import current_extract_source_payload_with_signature
    from types import SimpleNamespace
    source=source_for_campaign(campaign)
    previous={}
    if path.exists():
        previous=_read(path)
        if previous.get('mode')!='external_az_transport':return
        import xml.etree.ElementTree as ET
        def image_contracts(xml):
            contracts={}
            for image in ET.parse(xml).getroot().findall('.//image'):
                plates=[]
                for polygon in image.findall("polygon[@label='plate']"):
                    geometry=tuple(tuple(round(float(v),6) for v in point.split(',')) for point in polygon.get('points','').split(';'))
                    gt=tuple(sorted((a.get('name'),a.text or '') for a in polygon.findall('attribute') if a.get('name') in ('ground_truth_text','ground_truth_source','plate_layout_gt')))
                    plates.append((geometry,gt))
                contracts[image.get('name')]=(image.get('width'),image.get('height'),tuple(sorted(plates)))
            return contracts
        old=image_contracts(previous['source']['xml_path']);current=image_contracts(source['xml_path'])
        if not reference_reconciliation and any(current.get(name)!=contract for name,contract in old.items()):return
    def variable(value):return SimpleNamespace(get=lambda:str(value))
    host=SimpleNamespace(annotation_run_dir_var=variable(source['run_dir']),xml_path_var=variable(source['xml_path']),images_dir_var=variable(source['images_dir']))
    metadata=_read(preview/'metadata.json')
    if not metadata:return
    history=list(previous.get('reference_selection_history') or [])
    payload=current_extract_source_payload_with_signature(host)
    if reference_reconciliation and previous.get('source')!=payload:
        history.append(dict(source=previous.get('source'),reason='native_reference_selection_reconciliation',at=datetime.now(timezone.utc).isoformat()))
    _atomic_write(path,dict(schema='alpr.extract_manifest.v1',mode='external_az_transport',plate_count=len(metadata),source=payload,reference_selection_history=history,provenance_scope='per_crop_registry_identity',geometry_policy='retain_imported_pixels_until_operator_geometry_change'))

def _retain_historical_az_approvals(registry,project_id,preview):
    from .gui.z3_review_runtime import retained_character_digest,build_review_reference_snapshot
    path=preview/'metadata.json';metadata=_read(path);changed=False
    with registry.database.read_connection() as connection:
        approved={r['crop_id']:dict(r) for r in connection.execute("SELECT p.crop_id,p.az_revision_id,a.payload_json,a.payload_sha256 FROM project_crop_az p JOIN az_revisions a USING(az_revision_id) WHERE p.project_id=? AND p.effective_status='approved' AND (a.source_kind IN ('recovered_historical_gold','package_import:recovered_legacy') OR a.trust_state IN ('retained_historical','historical_approval'))",(project_id,))}
    for row in metadata.values():
        revision=approved.get(row.get('crop_id'))
        review=row.get('review_state') or {}
        if not revision or review.get('source') not in (None,'az_package_append') or (row.get('gold_state') or {}).get('excluded'):continue
        payload=json.loads(revision['payload_json'])
        if not (payload.get('gold_state') or {}).get('approved'):continue
        width,height=float(row['plate_image_width']),float(row['plate_image_height'])
        expected=dict(characters=[dict(character=c['character'],bbox=[v*(width if i%2==0 else height) for i,v in enumerate(c['bbox'])],row=c.get('row',1)) for c in payload.get('characters',[])])
        if not expected['characters'] or retained_character_digest(expected)!=retained_character_digest(row):continue
        row['review_state']=dict(schema='alpr.pz2.review.v1',status='approved',source='retained_historical_az',human_edited=False,approved_at=None,approved_reference=build_review_reference_snapshot(row),retained_character_approval=dict(az_revision_id=revision['az_revision_id'],payload_sha256=revision['payload_sha256'],crop_identity_sha256=row['crop_identity_sha256'],characters_sha256=retained_character_digest(row)))
        row['status']='perfect';row.setdefault('gold_state',{}).update(approved=True,candidate=True);changed=True
    if changed:
        from .registry.pz2_append_materializer import _backup_metadata
        _backup_metadata(path);_atomic_write(path,metadata)

def _append_project_resources(campaign,source_root,*,progress=None,input_collection=None,format_key=None):
    """Worker entrypoint used by Z1; idempotent append, no graph/approval bypass."""
    project=campaign.get_active_project_name()
    if not project:raise ValueError('Najpierw utwórz lub otwórz projekt Wizarda.')
    workspace=Path(campaign.state_file).parent;iteration=campaign.get_current_iteration_num()
    state_dir=campaign.get_project_state_dir();raw=campaign.get_iteration_raw_dir();raw.mkdir(parents=True,exist_ok=True)
    manifest=campaign.load_ingest_manifest() or {};items={r.get('source_identity_sha256') or r['content_sha256']:r for r in manifest.get('selected_images',[])}
    if input_collection:
        manifest.setdefault('input_collections',{})[input_collection['id']]=dict(input_collection)
    resuming=source_root is None and manifest.get('resource_import_in_progress')
    sources=import_sources(source_root,format_key) if source_root is not None else _checkpoint_sources(items) if resuming else []
    plans=[(kind,root,list(_descriptors(kind,root))) for kind,root in sources] if not resuming else []
    total=sum(len(rows) for _,_,rows in plans);done=0;registry=AZRegistry.for_workspace(workspace);registry.initialize()
    folder=campaign.state['projects'][project]['folder_name'];project_id=project_id_from_folder_name(folder)
    with registry.database.transaction() as c:c.execute('INSERT OR IGNORE INTO projects(project_id,campaign_key,folder_name,display_name) VALUES(?,?,?,?)',(project_id,project,folder,project))
    policy=SourcePurposeStore(workspace);packages=[];problems=[];input_counts=Counter();orientation_groups={};official_test=set()
    previous_summary=manifest.get('external_resource_summary',{})
    prior_sources=[(r['kind'],Path(r['path'])) for r in previous_summary.get('import_sources',[])]
    _discard_uncommitted_project_split(campaign,manifest,policy,project_id)
    if progress:progress(2,'Przywracam istniejące grupy oraz chronione podziały źródeł…')
    _import_existing_protections(workspace,sources or prior_sources,policy)
    # Reuse the campaign's existing hash cache; checkpoints make retries inexpensive.
    index_path=state_dir/'image_hash_index.json';index=ImageHashIndex(index_path)
    if resuming:
        if progress:progress(75,'Wznawiam zapisane zasoby i przygotowane cropy bez ponownego kopiowania fotografii…')
        packages=_resume_crop_packages(items,sources,index,state_dir,progress)
        represented={a['path'] for row in items.values() for a in row.get('external_sources',[])}
        for kind,root in sources:
            descriptors=list(_descriptors(kind,root));input_counts[kind]+=len(descriptors)
            for descriptor in descriptors:
                if str(descriptor['image']) not in represented:problems.append(dict(kind=kind,source=str(descriptor['image']),reason='SOURCE_NOT_READABLE_IN_IMPORT_CHECKPOINT',scope='photograph'))
    for kind,root,descriptors in plans:
        package_rows=[]
        for d in descriptors:
            done+=1;input_counts[kind]+=1
            try:
                original_sha=index.fingerprint(d['image']);source=d['image'];scene=None
                if kind=='recovered':source,size,scene=_recover_scene(root,d['recovery'],index);original_sha=d['recovery']['source_sha256']
                else:
                    with Image.open(source) as im:size=list(im.size);orientation=im.getexif().get(274,1)
                    try:
                        if kind=='uc3m':scene=parse_uc3m(_read(d['label']),size,image_name=source.name)
                        elif kind=='wasilewski':scene=parse_wasilewski(d['label'].read_text('utf-8-sig'),size)
                    except (ValueError,OSError) as exc:
                        scene=dict(provider=kind,plates=[],mt_issues=[str(exc)],annotation_error=str(exc))
                        problems.append(dict(source=str(source),kind=kind,reason=str(exc)))
                    if scene and orientation!=1:scene['mt_issues'].append('EXIF_ORIENTATION_REQUIRES_CONVERSION')
                digest=index.fingerprint(source);priority=(3 if scene.get('ready') else 1) if kind=='recovered' else 2 if scene and _pose_ready(scene['plates'],size) and not scene['mt_issues'] else 1 if scene else 0
                existing=items.get(original_sha);aliases=list((existing or {}).get('external_sources',[]));alias=dict(kind=kind,root=str(root),path=str(d['image']),label=str(d.get('label','')),split=d['split'])
                if input_collection:alias['collection_id']=input_collection['id']
                if alias not in aliases:aliases.append(alias)
                if existing and int(existing.get('annotation_priority',0))>=priority:
                    existing['external_sources']=aliases
                    if scene and scene!=existing.get('external_annotation') and scene not in existing.get('annotation_alternatives',[]):existing.setdefault('annotation_alternatives',[]).append(scene)
                else:
                    name=digest+source.suffix.lower();target=raw/name;_copy(source,target,index)
                    row=dict(name=name,source_path=str(target),target_path=str(target),content_sha256=digest,source_identity_sha256=original_sha,source_image_id='img-sha256-'+original_sha,external_sources=aliases,annotation_priority=priority,width=size[0],height=size[1],external_annotation=scene,source_split=d['split'],annotation_quality='ready' if priority>=2 else 'needs_fix' if scene else 'missing',assigned_split=(existing or {}).get('assigned_split'))
                    if existing:
                        # Do not silently drop annotations supplied by another package.
                        row['annotation_alternatives']=(existing.get('annotation_alternatives',[])+([existing['external_annotation']] if existing.get('external_annotation')!=scene and existing.get('external_annotation') else []))
                    items[original_sha]={**(existing or {}),**row}
                    if existing and existing['target_path']!=row['target_path']:
                        previous=Path(existing['target_path'])
                        archive=state_dir/'original_rasters'/previous.name
                        if previous.is_file() and previous.parent==raw:
                            archive.parent.mkdir(parents=True,exist_ok=True)
                            if not archive.exists():shutil.move(str(previous),archive)
                if digest!=original_sha:orientation_groups['orientation:'+original_sha]=[original_sha,digest]
                if kind=='uc3m' and d['split']=='test':official_test.add(original_sha)
                if scene:package_rows.append(dict(kind=kind,image=str(source),size=size,source_sha256=original_sha,scene=scene))
            except (OSError,ValueError,KeyError) as exc:problems.append(dict(source=str(d['image']),kind=kind,reason=str(exc)))
            if done%100==0:
                if done%1000==0:_atomic_write(index_path,index.data)
                if progress:progress(done/max(total,1)*75,f'Import fotografii {done}/{total}; wspólna pula {len(items)}')
        # A committed native checkpoint survives an interrupted source/crop batch.
        _atomic_write(index_path,index.data)
        manifest.update(project=project,iteration=iteration,source_dir=str(raw),target_dir=str(raw),manifest_only=True,selected_images=list(items.values()),selected_count=len(items),external_resource_import=True,resource_import_in_progress=True,external_resource_import_issues=problems)
        if campaign.save_ingest_manifest(manifest) is None:raise ValueError('Nie zapisano punktu wznowienia importu.')
        index=ImageHashIndex(index_path)
        if kind=='recovered':packages.append(_legacy_package(root,index,state_dir/'external_crops'))
        elif kind in ('uc3m','wasilewski'):packages.append(_crop_package(root,package_rows,index,package_id=kind+'-'+hashlib.sha256(str(root).encode()).hexdigest()[:20],output=state_dir/'external_crops',progress=progress))
    _atomic_write(index_path,index.data)
    manifest['native_reference_import_receipts']=_adopt_reserved_native_references(items,policy,raw,index,manifest.get('native_reference_import_receipts'))
    orientation_groups.update({'orientation:'+sha:[sha,row['content_sha256']] for sha,row in items.items() if sha!=row['content_sha256']})
    if progress:progress(82,'Zapisuję tożsamość wspólnej puli oraz jej grupy i rezerwacje…')
    if orientation_groups:policy.bind_groups(orientation_groups)
    if official_test:policy.reserve(official_test,track='UC3M_OFFICIAL_TEST_395')
    policy.register_assets([dict(source_sha256=sha,sha256=r['content_sha256'],path=r['target_path'],kind='source_original') for sha,r in items.items()])
    # Preserve pre-existing source reservations. Conflicting historical splits are
    # visible in provenance; their known holdouts remain protected by the registry.
    frozen=policy.blocked();approved=[];annotations=[]
    with policy.database.read_connection() as c:relations=policy._relations(c)
    group_by_sha={};visited=set()
    for sha in sorted(set(items)|set(relations)):
        if sha in visited:continue
        group=policy._closure({sha},relations);visited.update(group);key=min(group)
        for member in group:group_by_sha[member]=key
    from .dataset_split_assignment import assign_project_photograph_pool
    assign_project_photograph_pool(items,group_by_sha,frozen,committed=bool(manifest.get('source_assignment_committed')))
    # Freeze the common project holdouts before operator annotation or export.
    # The same native reservations also protect crops and subsequent derivatives.
    for split,exclude_val in [('val',False),('test',True)]:
        hashes={sha for sha,row in items.items() if row['assigned_split']==split}
        if hashes:policy.reserve(hashes,track='PROJECT_SPLIT_'+project_id+'_'+split,exclude_val=exclude_val)
    frozen=policy.blocked()
    at_run=campaign.get_project_root_dir(project)/'_staging'/'auto_annotations'/'project_resources'
    at_run.mkdir(parents=True,exist_ok=True)
    # Keep both accepted project edits and unfinished manual Z2 work when a
    # subsequent external package is appended.
    previous_xml=at_run/'annotations.xml'
    manual_drafts={}
    identity_by_raster={r['content_sha256']:sha for sha,r in items.items()}
    if previous_xml.is_file():
        from types import SimpleNamespace
        from .gui.z2_preview_workflow import _parse_cvat_preview_annotations
        helper=SimpleNamespace(_bbox_from_polygon=lambda q:(min(p[0] for p in q),min(p[1] for p in q),max(p[0] for p in q),max(p[1] for p in q)))
        for ann in _parse_cvat_preview_annotations(helper,previous_xml):
            if any(str((d.attributes or {}).get('manually_edited','')).lower()=='true' or (d.attributes or {}).get('annotation_origin')=='manual' for d in ann.detections):
                location=raw/ann.filename
                if location.is_file():
                    sha=identity_by_raster.get(index.fingerprint(location))
                    if sha:
                        ann.filename=items[sha]['name']
                        manual_drafts[sha]=ann
        backup=at_run/'import_history'/('annotations_'+index.fingerprint(previous_xml)[:20]+'.xml')
        backup.parent.mkdir(parents=True,exist_ok=True)
        if not backup.exists():shutil.copy2(previous_xml,backup)
    accepted_by_sha={photograph_sha256(entry):entry for entry in campaign.list_plate_approved_entries()}
    for sha,row in sorted(items.items()):
        scenes=[row.get('external_annotation')]+row.get('annotation_alternatives',[])
        accepted=accepted_by_sha.get(sha)
        if accepted and accepted.get('approval_basis') not in ('retained_historical','retained_native_reference','external_provider_reference'):
            saved_plates=[]
            for number,p in enumerate(accepted.get('plates',[])):
                q=p.get('polygon')
                if q:saved_plates.append(dict(source_index=number,quad=q,bbox=[min(v[0] for v in q),min(v[1] for v in q),max(v[0] for v in q),max(v[1] for v in q)],characters=[],attributes=p.get('attributes',{})))
            if _pose_ready(saved_plates,[row['width'],row['height']]):
                scenes.append(dict(provider='native_project_approved',plates=saved_plates,historical_approval=accepted,mt_issues=[]))
        if sha in manual_drafts:
            drafts=[]
            for number,d in enumerate(manual_drafts[sha].detections):
                if str((d.attributes or {}).get('manually_edited','')).lower()=='true':drafts.append(dict(source_index=number,quad=d.polygon,bbox=list(d.bbox),attributes=d.attributes,characters=[]))
            if drafts:scenes.append(dict(provider='native_project_approved',plates=drafts,historical_approval=None,review_pending=True))
        row['annotation_alternatives']=[s for s in scenes if s and s.get('provider')!='merged_references']
        row['external_annotation']=merge_reference_scenes(row['annotation_alternatives'],[row['width'],row['height']])
        row['annotation_quality']='ready' if row['external_annotation']['ready'] else 'needs_fix' if row['external_annotation']['plates'] or row['external_annotation']['mt_issues'] else 'missing'
        scene=row.get('external_annotation') or {};dets=[]
        row['protected_train']=bool({sha,row['content_sha256']}&frozen['train'])
        row['protected_val']=bool({sha,row['content_sha256']}&frozen['val'])
        for plate in scene.get('plates',[]):
            if not plate.get('bbox'):
                # Invalid provider quads are retained in the source record and
                # repair count; a missing bbox cannot become a native rectangle.
                continue
            attrs=dict(plate.get('attributes') or {})
            attrs.update(provider_plate_attributes(dict(provider=plate.get('provider') or scene['provider']),plate,sha))
            attrs.update(source_provider=str(plate.get('provider') or scene.get('provider')),source_image_id='img-sha256-'+sha,source_sha256=sha,external_character_boxes=json.dumps(plate.get('characters',[])),reference_scope=plate.get('reference_scope','historical_geometry'))
            attrs.setdefault('annotation_origin','external_reference')
            attrs.setdefault('ground_truth_source','external_partial' if plate.get('masked_positions') else 'external_reference')
            if plate.get('source_text') and not plate.get('masked_positions'):attrs['ground_truth_text']=plate['source_text']
            dets.append(Detection('plate',1.,tuple(plate['bbox']),polygon=plate.get('quad'),attributes=attrs))
        annotations.append(ImageAnnotation(row['name'],row['width'],row['height'],dets))
        accepted_dets=[d for p,d in zip([p for p in scene.get('plates',[]) if p.get('bbox')],dets) if p.get('reference_accepted')]
        if accepted_dets:
            historical=scene.get('historical_approval') or next((s.get('historical_approval') for s in row.get('annotation_alternatives',[]) if s.get('historical_approval')),None) or {}
            approved.append({**historical,**dict(entry_key=str(Path(row['target_path'])).lower(),image_name=row['name'],source_image_path=row['target_path'],source_file_sha256=row['content_sha256'],source_image_id='img-sha256-'+sha,approved_from_run=str(at_run),approved_from_xml=str(at_run/'annotations.xml'),width=row['width'],height=row['height'],plate_count=len(accepted_dets),plates=[dict(polygon=d.polygon,confidence=d.confidence,attributes=d.attributes) for d in accepted_dets],annotation_origin='external_reference',approval_basis='retained_historical' if historical else 'external_provider_reference',human_verified=bool(historical),protected_train=row['protected_train'])})
            if scene.get('provider')=='native_reference':approved[-1].update(approval_basis='retained_native_reference',human_verified=True,native_reference_binding=row.get('native_reference_binding'))
    assert CVATExporter(task_name='Project resources — native AT').export(annotations,at_run/'annotations.xml',only_successful=False)
    run_manifest=_read(at_run/'run_manifest.json') if (at_run/'run_manifest.json').exists() else {}
    run_manifest.update(input_dir=str(raw),run_dir=str(at_run),annotation_run_type='external_resource_import',run_status='completed',source_sha_by_name={r['name']:sha for sha,r in items.items()},accepted_external_filenames=[r['image_name'] for r in approved])
    _atomic_write(at_run/'run_manifest.json',run_manifest)
    manifest.update(project=project,iteration=iteration,source_dir=str(raw),target_dir=str(raw),manifest_only=True,selected_images=list(items.values()),selected_count=len(items),external_resource_import=True,resource_import_in_progress=True)
    from .ranking.scene_classification import empty as empty_classification,FILENAME,read as read_classification
    population={r['content_sha256'] for r in items.values()}
    classification=read_classification(raw/FILENAME) if (raw/FILENAME).is_file() else empty_classification(population,['dzień','noc','rozmycie','perspektywa','odblaski','mała tablica','wiele tablic','dwa rzędy','negatyw'])
    classification['population_sha256']=sorted(population)
    classification['groups_by_sha256']={r['content_sha256']:dict(dataset_group=r['dataset_group']) for r in items.values()}
    classification['material_origin_by_sha256']={h:'original' for h in population}
    _atomic_write(raw/FILENAME,classification)
    if campaign.save_ingest_manifest(manifest) is None:raise ValueError('Nie zapisano natywnego manifestu fotografii.')
    campaign.set_master_pool_dir(raw);campaign.set_project_start_mode('assets')
    campaign.set_project_start_plate_source(source_run_path=str(at_run),source_xml_path=str(at_run/'annotations.xml'),source_input_path=str(raw),source_mode='project_resource_import')
    result=campaign.upsert_plate_approved_entries(approved)
    if not result.get('ok'):raise ValueError('Nie zapisano zatwierdzonych AT: '+str(result))
    preview=campaign.get_project_root_dir(project)/'3_cropped_characters'/'project_resources'
    (preview/'images').mkdir(parents=True,exist_ok=True)
    if not (preview/'metadata.json').exists():_atomic_write(preview/'metadata.json',{})
    for package,approval_map,issues in packages:
        if progress:progress(92,'Dopinanie natywnych cropów i AZ: '+package.package_id)
        problems.extend(issues)
        appended=append_az_package(registry,package,target_project_id=project_id,iteration_num=iteration,target_artifact_dir=preview/'images')
        # Only the recovered exact GOLD pairs retain their recorded approval.
        store=AZRevisionStore(registry.database)
        with registry.database.read_connection() as c:registered={r['identity_sha256']:r['crop_id'] for r in c.execute('SELECT crop_id,identity_sha256 FROM plate_crops')}
        for crop in package.crops:
            if crop.crop_identity_sha256 in approval_map and crop.az:
                store.save_revision(crop_id=registered[crop.crop_identity_sha256],payload=crop.az.payload,source_kind='recovered_historical_gold',trust_state='retained_historical',source_status='perfect',bind_project_id=project_id,effective_status='approved')
        materialize_az_append_to_preview(registry,package,preview_dir=preview,target_project_id=project_id,iteration_num=iteration,append_result=appended)
    _normalize_imported_preparation(preview,items)
    _retain_historical_az_approvals(registry,project_id,preview)
    if any(entry.get('plate_count') for entry in approved):_bind_imported_preview_source(campaign,preview)
    campaign.set_step3_preview_dir(str(preview))
    if _read(preview/'metadata.json') and campaign.get_step3_status()!='needs_rework':
        campaign.set_step3_stage1_done(True)
        if campaign.get_step3_substep()<2:campaign.set_step3_substep(2)
    campaign.set_step3_extract_state(annotation_run_dir=str(at_run),xml_path=str(at_run/'annotations.xml'),images_dir=str(raw))
    summary=resource_summary(campaign,manifest=manifest)
    manifest['resource_import_in_progress']=False
    manifest['source_assignment_committed']=True
    summary['import_in_progress']=False
    source_paths={str(p):(k,p) for k,p in prior_sources+sources}
    summary.update(import_sources=[dict(kind=k,path=str(p)) for k,p in source_paths.values()],input_files_by_kind=dict(input_counts) if sources else previous_summary.get('input_files_by_kind',{}),issues=problems if sources else previous_summary.get('issues',[]))
    manifest['external_resource_summary']=summary
    # Save the summary in the same native ingest manifest, not another registry.
    _atomic_write(campaign.get_ingest_manifest_path(),manifest)
    campaign._ingest_manifest_cache.clear()
    reconcile_imported_az_references(campaign,preview=preview,progress=progress)
    summary.update(resource_summary(campaign))
    campaign.append_project_history_event('resources','Dołączono pakiet fotografii i AT/AZ',status='ok',details=summary)
    if progress:progress(100,'Import zakończony. Można wznowić pracę na bramkach Wizarda.')
    return summary

def reconcile_imported_az_references(campaign, *, preview=None, progress=None, source_hashes=None):
    """Resume the native adapter's acceptance, never reimport photos or rewrite splits.

    Only untouched imported annotations matching their native revision and the
    provider geometry can gain acceptance. Human edits/exclusions are retained.
    Decisions are versioned in the existing AZ store; metadata is its projection.
    """
    from .gui.z3_review_runtime import accept_external_character_reference
    from .registry.pz2_az_adapter import pz2_metadata_to_az_payload
    preview=Path(preview or campaign.get_step3_preview_dir() or '')
    path=preview/'metadata.json'
    if not path.is_file():return
    metadata=_read(path);before=json.dumps(metadata,sort_keys=True)
    manifest=campaign.load_ingest_manifest() or {}
    items={photograph_sha256(r):r for r in manifest.get('selected_images',[])}
    registry=AZRegistry.for_workspace(Path(campaign.state_file).parent);registry.initialize()
    store=AZRevisionStore(registry.database)
    project=campaign.get_active_project_name()
    pid=project_id_from_folder_name(campaign.state['projects'][project]['folder_name'])
    index=ImageHashIndex(campaign.get_project_state_dir()/'image_hash_index.json')
    legacy={}
    for source in (manifest.get('external_resource_summary') or {}).get('import_sources',[]):
        if source['kind']!='recovered':continue
        if source_hashes is not None and not any(
            (r.get('append_provenance') or {}).get('package_id','').startswith('recovered-')
            and r.get('source_file_sha256') in source_hashes for r in metadata.values()
        ):continue
        root=Path(source['path'])
        for line in (root/'RECOVERY_MANIFEST.jsonl').read_text('utf-8-sig').splitlines():
            record=json.loads(line)
            if record['role']!='MZ':continue
            prov=record['original_item'].get('provenance',{})
            legacy[(record['source_sha256'],prov.get('source_annotation_id') or record['record_id'],prov.get('source_geometry_hash') or hashlib.sha256(record['record_id'].encode()).hexdigest())]=(root,record)
    # Competing AZ on identical crop pixels require a version choice, irrespective
    # of historical MT flags or split reservations.
    rasters={}
    for key,row in metadata.items():
        if source_hashes is not None and row.get('source_file_sha256') not in source_hashes:continue
        if not (row.get('append_provenance') or {}).get('package_id','').startswith('recovered-'):continue
        raster=preview/'images'/(key+'.jpg')
        if not raster.exists():raster=preview/'images'/(key+'.png')
        if raster.is_file():rasters.setdefault(index.fingerprint(raster),[]).append(key)
    conflicts={}
    for keys in rasters.values():
        if len(keys)<2:continue
        signatures={json.dumps([(c['character'],c['bbox']) for c in metadata[k]['characters']],sort_keys=True) for k in keys}
        if len(signatures)>1:
            for key in keys:conflicts[key]=keys
    accepted=Counter();failures=[]
    with registry.database.transaction() as connection:
        revisions={r['crop_id']:dict(r) for r in connection.execute('SELECT p.*,a.payload_json,a.payload_sha256,a.source_kind FROM project_crop_az p JOIN az_revisions a USING(az_revision_id) WHERE p.project_id=?',(pid,))}
        for number,(key,row) in enumerate(metadata.items()):
            if source_hashes is not None and row.get('source_file_sha256') not in source_hashes:continue
            if progress and number%100==0:progress(90,f'Kwalifikacja referencji AZ: {number}/{len(metadata)}')
            review=row.get('review_state') or {};revision=revisions.get(row.get('crop_id'))
            if not revision or review.get('human_edited') or (row.get('gold_state') or {}).get('excluded'):continue
            if review.get('source') not in ('az_project_import','az_package_append',None,'accepted_external_reference'):continue
            if review.get('source')=='accepted_external_reference' and (review.get('character_reference') or {}).get('geometry_sha256'):continue
            package=(row.get('append_provenance') or {}).get('package_id','')
            provider=next((p for p in ('wasilewski','uc3m','recovered') if package.startswith(p+'-')),None)
            if not provider:continue
            try:
                # Refuse to overwrite local changes after import, even without a UI flag.
                payload=json.loads(revision['payload_json'])
                current=pz2_metadata_to_az_payload(row,image_width=row['plate_image_width'],image_height=row['plate_image_height'])
                def equivalent(left,right):
                    def ordered(p):return sorted((c['character'],tuple(c['bbox'])) for c in p['characters'])
                    a,b=ordered(left),ordered(right)
                    # Canonical AZ uses 8 normalized decimals; preview uses
                    # 6 pixel decimals. Compare their actual quantization bounds.
                    tolerances=[1e-8+1e-6/row['plate_image_width'],1e-8+1e-6/row['plate_image_height']]*2
                    return len(a)==len(b) and all(c==d and all(abs(x-y)<=eps for x,y,eps in zip(box,other,tolerances)) for (c,box),(d,other) in zip(a,b))
                if not equivalent(current,payload):raise ValueError('AZ differs from imported revision')
                source=items[row['source_file_sha256']]
                if provider in ('wasilewski','uc3m'):
                    matches=[]
                    for scene in [source.get('external_annotation')]+source.get('annotation_alternatives',[]):
                        if not scene or scene.get('provider')!=provider:continue
                        for plate in scene.get('plates',[]):
                            geometry=hashlib.sha256(json.dumps(dict(quad=plate.get('quad'),bbox=plate.get('bbox')),sort_keys=True).encode()).hexdigest()
                            if row['source_annotation_id']==provider+':'+str(plate['source_index']) and row['source_geometry_hash']==geometry:matches.append(plate)
                    if not matches:raise ValueError('Source geometry not found')
                    plate=matches[0];trace,boxes=prepare_mz(plate,[source['width'],source['height']])
                    if provider=='uc3m' and Counter(c for c in plate.get('source_text','') if c!='*')!=Counter(c.get('char') for c in plate['characters']):
                        raise ValueError('UC3M visible characters are not fully labelled')
                    w,h=trace['output_size']
                    expected=dict(characters=[dict(character=ALPHABET[b['class_id']],bbox=[v/(w if i%2==0 else h) for i,v in enumerate(b['bbox'])]) for b in boxes])
                    if [w,h]!=[row['plate_image_width'],row['plate_image_height']] or not equivalent(expected,payload):raise ValueError('Source character geometry mismatch')
                    trace.update(geometry_trace_state='restored_from_source_reference',geometry_rematch_required_for_new_homography=False)
                    row.update(image_preparation=trace,source_character_annotations=plate['characters'],
                        ocr_reference=dict(complete=False,text=None,source_text=plate.get('source_text',''),masked_positions=plate.get('masked_positions',[]),scope=plate.get('reference_scope','external_provider_char_boxes')))
                else:
                    root,record=legacy[(row['source_file_sha256'],row['source_annotation_id'],row['source_geometry_hash'])]
                    pair=record.get('ready') or dict(image_path=record['image_path'],label_path=record['label_path'])
                    if not record.get('status_evidence') or not _recovery_pair_verified(root,pair,index):raise ValueError('Historical approval/pair not verified')
                    row['ocr_reference']=dict(complete=False,text=None,scope='historical_character_annotations')
                if key in conflicts:
                    row['az_version_conflict']=dict(reason='competing_AZ_same_raster',candidates=conflicts[key])
                    connection.execute('UPDATE project_crop_az SET effective_status=? WHERE project_id=? AND crop_id=?',('version_selection_required',pid,row['crop_id']))
                    continue
                payload.update(status='perfect',gold_state=dict(approved=False,candidate=False,excluded=False))
                result=store.save_revision(crop_id=row['crop_id'],payload=payload,source_kind=provider+'_reference',trust_state='accepted_external_reference',source_status='accepted_external_reference',bind_project_id=pid,effective_status='accepted_external_reference',parent_revision_id=revision['az_revision_id'],connection=connection)
                accept_external_character_reference(row,revision_id=result.az_revision_id,payload_sha256=result.payload_sha256,provider=provider)
                row['az_reuse'].update(az_revision_id=result.az_revision_id,payload_sha256=result.payload_sha256,effective_status='accepted_external_reference',requires_review=False,trust_state='accepted_external_reference')
                row['source_info'].update(origin='external_reference',last_modified_by='native_reference_qualification')
                accepted[provider]+=1
            except (ValueError,KeyError,OSError) as exc:failures.append(dict(plate_id=key,reason=str(exc)))
    if json.dumps(metadata,sort_keys=True)!=before:
        from .registry.pz2_append_materializer import _backup_metadata
        _backup_metadata(path);_atomic_write(path,metadata)
    _atomic_write(index.path,index.data)
    return dict(accepted=dict(accepted),version_selection=len(conflicts),failures=failures)


@_resource_write
def materialize_project_text_references(campaign,*,progress=None,collection_id=None):
    """Resume GT integration in place, using the existing native per-plate pack.

    No raster reads, source import, AZ revision selection or split writes. Raw
    provider records and historical versions remain untouched in the backup.
    """
    import xml.etree.ElementTree as ET
    from .plate_ground_truth import (GT_REFERENCE_FIELDS,plate_text_reference,get_plate_ground_truth)
    from .gt_pack import ALPRGTPack
    project=campaign.get_active_project_name();root=campaign.get_project_root_dir(project)
    manifest=_read(campaign.get_ingest_manifest_path()) or {}
    rows={photograph_sha256(r):r for r in manifest.get('selected_images',[])
          if not collection_id or collection_id in r.get('collection_ids',[])}
    if not rows:raise ValueError('Brak natywnych zasobów projektu')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    backup=campaign.get_project_state_dir()/'gt_integration_history'/stamp
    if os.name=='nt':backup=Path('\\\\?\\'+str(backup.resolve()))
    backup.mkdir(parents=True)
    preview=root/'3_cropped_characters/project_resources'
    paths={root/'_staging/auto_annotations/project_resources/annotations.xml'}
    active=str(campaign.get_step2_staging_run() or '').strip()
    if active:
        candidate=Path(active)
        if not candidate.is_absolute():candidate=root/'_staging/auto_annotations'/candidate
        if candidate.resolve().is_relative_to(root.resolve()):paths.add(candidate/'annotations.xml')
    bundle=campaign.get_iteration_artifact_bundle(iteration_num=campaign.get_current_iteration_num()) or {}
    run=(bundle.get('step2_active_run') or {}).get('run_dir')
    if run and Path(run).is_absolute() and Path(run).resolve().is_relative_to(root.resolve()):paths.add(Path(run)/'annotations.xml')
    manifest_path=campaign.get_ingest_manifest_path();approved_path=campaign.get_plate_approved_set_path(project)
    metadata_path=preview/'metadata.json';pack_path=root/'_campaign_state/ground_truth/current_work.alprgt'
    for path in [*paths,manifest_path,approved_path,metadata_path,preview/'extract_manifest.json']:
        if path.is_file():
            target=backup/path.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    if pack_path.exists():
        existing_pack=ALPRGTPack.open(pack_path)
        # Revisions are immutable and stay in the native pack. Snapshot mutable
        # heads once, rather than copying thousands of immutable files on resume.
        _atomic_write(backup/'gt_pack_heads.json',dict(manifest=existing_pack.manifest,plates=existing_pack.list_plates()))
    fields=('ground_truth_text','ground_truth_source',*GT_REFERENCE_FIELDS)
    changed=Counter();canonical={};examples={}
    def update(attrs,**kwargs):
        from .plate_ground_truth import ensure_plate_annotation_id
        before=dict(attrs)
        sha=attrs.get('source_sha256') or str(attrs.get('source_image_id') or '').removeprefix('img-sha256-')
        object_key=attrs.get('source_object_key') or attrs.get('source_annotation_id')
        if sha in rows and object_key:
            ensure_plate_annotation_id(attrs,id_factory=lambda:hashlib.sha256((sha+'|'+object_key).encode()).hexdigest()[:32])
        materialize_external_plate_gt(attrs,**kwargs)
        # Text integration must not author/re-author the operator's row layout.
        if 'plate_layout_gt' not in before:attrs.pop('plate_layout_gt',None)
        return before!=attrs
    # First materialize the active native source, retaining all original polygons.
    for path in sorted(paths,key=lambda p:(p.parent.name!='project_resources',str(p))):
        if not path.is_file():continue
        tree=ET.parse(path);count=0
        for image in tree.getroot().findall('.//image'):
            for polygon in image.findall("polygon[@label='plate']")+image.findall("box[@label='plate']"):
                attrs={a.get('name'):a.text or '' for a in polygon.findall('attribute')}
                if collection_id and (attrs.get('source_sha256') or str(attrs.get('source_image_id','')).removeprefix('img-sha256-')) not in rows:
                    continue
                if update(attrs):
                    existing={a.get('name'):a for a in polygon.findall('attribute')}
                    for key in (*fields,'plate_annotation_id'):
                        if key in attrs:
                            element=existing.get(key)
                            if element is None:element=ET.SubElement(polygon,'attribute',name=key)
                            element.text=str(attrs[key])
                    count+=1
                sha=attrs.get('source_sha256') or str(attrs.get('source_image_id','')).removeprefix('img-sha256-')
                plate_id=attrs.get('plate_annotation_id')
                if sha in rows and plate_id:
                    if polygon.tag=='box':
                        x1,y1,x2,y2=(float(polygon.get(k)) for k in ('xtl','ytl','xbr','ybr'))
                        points=[[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
                    else:points=[list(map(float,p.split(','))) for p in polygon.get('points','').split(';') if p]
                    canonical[plate_id]=(sha,attrs,points)
        if count:
            temp=path.with_suffix('.gt.tmp');tree.write(temp,encoding='utf-8',xml_declaration=True);os.replace(temp,path)
        changed['XML_plates']+=count
    if progress:progress(25,'GT: uzupełniono natywne anotacje tablic')
    native_by_object={}
    native_by_sha={}
    for plate_id,(sha,attrs,points) in canonical.items():
        native_by_object.setdefault((sha,attrs.get('source_annotation_id')),[]).append((plate_id,attrs))
        native_by_sha.setdefault(sha,[]).append((plate_id,attrs,points))
    # Older AT already have stable native IDs but no supplier-local ID. Reuse
    # their existing geometry to bind the supplier object; never match names.
    for sha,row in rows.items():
        scene=row.get('external_annotation') or {}
        for plate in scene.get('plates',[]):
            pa=plate.get('attributes') or {}
            source_id=pa.get('source_annotation_id') or str(plate.get('provider') or scene.get('provider'))+':'+str(plate.get('source_index'))
            key=(sha,source_id)
            if native_by_object.get(key):continue
            candidates=[]
            for plate_id,attrs,points in native_by_sha.get(sha,[]):
                box=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)] if points else []
                if _plate_iou(dict(bbox=box),plate)>=.95:candidates.append((plate_id,attrs))
            if len(candidates)==1:native_by_object[key]=candidates
    # Only current scene attributes are enriched; supplier alternatives are history.
    for row in rows.values():
        scene=row.get('external_annotation') or {}
        for plate in scene.get('plates',[]):
            attrs=dict(plate.get('attributes') or {})
            provider=attrs.get('character_reference_provider') or plate.get('provider') or scene.get('provider')
            previous=dict(attrs)
            matches=native_by_object.get((photograph_sha256(row),attrs.get('source_annotation_id') or str(plate.get('provider') or scene.get('provider'))+':'+str(plate.get('source_index'))),[])
            if len(matches)==1:attrs.setdefault('plate_annotation_id',matches[0][0])
            update(attrs,provider=provider,characters=plate.get('characters'),source_text=plate.get('source_text'),layout=plate.get('layout'))
            if attrs!=previous:
                plate['attributes']=attrs;changed['manifest_plates']+=1
    if changed['manifest_plates']:_atomic_write(manifest_path,manifest)
    pack_seeds=dict(canonical)
    if approved_path.is_file():
        approved=_read(approved_path)
        for entry in approved.get('entries',{}).values():
            sha=photograph_sha256(entry)
            if collection_id and sha not in rows:continue
            for plate in entry.get('plates',[]):
                attrs=plate.setdefault('attributes',{})
                before=dict(attrs);plate_id=attrs.get('plate_annotation_id')
                candidate=canonical.get(plate_id)
                matches=[(plate_id,candidate[1])] if candidate and candidate[0]==sha else native_by_object.get((sha,attrs.get('source_annotation_id')),[])
                if len(matches)!=1:
                    matches=[]
                    points=plate.get('polygon') or []
                    if points:
                        box=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]
                        for pid,other,quad in native_by_sha.get(sha,[]):
                            if not quad:continue
                            native_box=[min(p[0] for p in quad),min(p[1] for p in quad),max(p[0] for p in quad),max(p[1] for p in quad)]
                            if _plate_iou(dict(bbox=box),dict(bbox=native_box))>=.95:matches.append((pid,other))
                human=attrs.get('ground_truth_source') in ('manual','manual_z2','manual_z3','operator') and get_plate_ground_truth(attrs)
                if len(matches)==1 and not human and get_plate_ground_truth(matches[0][1]):
                    for field in fields:
                        if field in matches[0][1]:attrs[field]=matches[0][1][field]
                    attrs.setdefault('plate_annotation_id',matches[0][0])
                else:update(attrs)
                if attrs!=before:changed['approved_plates']+=1
                pid=attrs.get('plate_annotation_id')
                if sha in rows and pid and pid not in pack_seeds and get_plate_ground_truth(attrs):pack_seeds[pid]=(sha,attrs,plate.get('polygon') or [])
        if changed['approved_plates']:_atomic_write(approved_path,approved)
    # AZ pixels, character boxes, status, revisions and reservations are immutable here.
    if metadata_path.is_file():
        metadata=_read(metadata_path)
        for record in metadata.values():
            before_record=json.dumps(record,sort_keys=True)
            attrs=dict(record.get('plate_attributes') or {})
            local=dict(attrs,**{k:record[k] for k in ('ground_truth_text','ground_truth_source',*GT_REFERENCE_FIELDS) if record.get(k) is not None})
            sha=record.get('source_file_sha256') or str(record.get('source_image_id','')).removeprefix('img-sha256-')
            if collection_id and sha not in rows:continue
            matches=native_by_object.get((sha,record.get('source_annotation_id')),[])
            human=local.get('ground_truth_source') in ('manual','manual_z2','manual_z3','operator') and local.get('ground_truth_text')
            if len(matches)==1 and not human:
                plate_id,native=matches[0]
                if get_plate_ground_truth(native):
                    for key in fields:
                        if key in native:local[key]=native[key]
                    attrs.setdefault('plate_annotation_id',plate_id)
                    record.setdefault('plate_annotation_id',plate_id)
            elif not human:
                provider=((record.get('review_state') or {}).get('character_reference') or {}).get('provider') or str(record.get('source_annotation_id','')).partition(':')[0]
                update(local,provider=provider,characters=record.get('characters'),source_text=(record.get('ocr_reference') or {}).get('source_text') or None)
            if any(local.get(k)!=record.get(k) or local.get(k)!=attrs.get(k) for k in fields if k in local):
                for key in fields:
                    if key in local:record[key]=local[key];attrs[key]=local[key]
                record['plate_attributes']=attrs
                record['ocr_reference']=dict(record.get('ocr_reference') or {},complete=plate_text_reference(local)[0]=='full',
                    original_text=local.get('ground_truth_original_reference'),working_text=get_plate_ground_truth(local))
            if json.dumps(record,sort_keys=True)!=before_record:changed['Z3_records']+=1
    if progress:progress(50,'GT: zapis referencji w natywnym GT Pack')
    pack=ALPRGTPack.open(pack_path) if (pack_path/'manifest.json').is_file() else ALPRGTPack.create(pack_path,producer='wizard.external_gt')
    counts=Counter();by_provider={};registered=set()
    with pack.batch_updates():
        for number,(plate_id,(sha,attrs,points)) in enumerate(pack_seeds.items()):
            if progress and number%100==0:progress(50+40*number/max(1,len(pack_seeds)),f'GT Pack: {number}/{len(pack_seeds)} tablic')
            state,text=plate_text_reference(attrs);provider=attrs.get('source_provider') or 'native'
            if plate_id in canonical:
                counts[state]+=1;by_provider.setdefault(provider,Counter())[state]+=1
                if attrs.get('ground_truth_derivation')=='provider_detect_reading_order':counts['from_AZ']+=1
            if text:examples.setdefault(provider,dict(sha256=sha,plate_id=plate_id,state=state,working_text=get_plate_ground_truth(attrs),original=text))
            working=get_plate_ground_truth(attrs)
            if not working or len(points)<4:continue
            previous=pack.get_plate(plate_id)
            if previous:
                resolution=pack.resolve_ground_truth(plate_id)
                revisions=[pack.get_revision(r) or {} for r in resolution.get('revision_ids',[])]
                if resolution.get('conflict') or any(r.get('source') in ('manual','manual_z2','manual_z3','operator') for r in revisions):continue
                if resolution.get('text')==working and resolution.get('reference_metadata',{})==ground_truth_reference_metadata(attrs):continue
            if sha not in registered:
                row=rows[sha];pack.add_image(root/'1_raw_images/Iteracja_001'/row['name'],alias=row['name'],indexed_identity=dict(source_file_sha256=sha,width=row['width'],height=row['height']),producer='wizard.external_gt');registered.add(sha)
            pack.ensure_plate(image_id='img-sha256-'+sha,polygon=points,plate_id=plate_id)
            pack.set_ground_truth(plate_id,working,source=attrs.get('ground_truth_source') or 'external_reference',
                reference_metadata=ground_truth_reference_metadata(attrs),producer='wizard.external_gt')
    if metadata_path.is_file():
        from .gui.z3_extraction_sources import build_plate_source_gt_hash
        for record in metadata.values():
            attrs=record.get('plate_attributes') or {};plate_id=record.get('plate_annotation_id') or attrs.get('plate_annotation_id')
            if plate_id not in canonical:continue
            sha,native,_=canonical[plate_id]
            if record.get('ground_truth_text')!=get_plate_ground_truth(native):continue
            resolved=pack.resolve_ground_truth(plate_id)
            if not resolved.get('resolved') or resolved.get('text')!=record.get('ground_truth_text'):continue
            record.update(working_gt_pack_path=str(pack_path),source_gt_revision_ids=resolved['revision_ids'],
                source_gt_revision_id=resolved['revision_ids'][0] if len(resolved['revision_ids'])==1 else None,
                source_gt_hash=build_plate_source_gt_hash(rows[sha]['name'],native))
        if changed['Z3_records']:_atomic_write(metadata_path,metadata)
    campaign._project_at_resource_counts_cache=None
    from .project_cache import PROJECT_CACHE
    for path in [*paths,manifest_path,approved_path,metadata_path]:PROJECT_CACHE.invalidate_json(path)
    campaign._ingest_manifest_cache.clear()
    if (preview/'extract_manifest.json').exists():_bind_imported_preview_source(campaign,preview,reference_reconciliation=True)
    report=dict(counts=dict(counts),by_provider={k:dict(v) for k,v in by_provider.items()},changed=dict(changed),examples=examples,backup=str(backup))
    _atomic_write(backup/'result.json',report)
    summary=resource_summary(campaign,manifest=manifest);summary['GT_integration']=report
    if progress:progress(100,'GT gotowe w natywnym potoku Z2 → Z3')
    return summary


def project_at_resource_counts(campaign,*,manifest=None):
    """Unique active AT resources; cached independently of AZ/source pools."""
    project=campaign.get_active_project_name()
    if not project:return None
    paths=(campaign.get_ingest_manifest_path(),campaign.get_plate_approved_set_path(project))
    def token(path):
        try:stat=Path(path).stat();return str(path),stat.st_mtime_ns,stat.st_size
        except (OSError,TypeError):return str(path),0,0
    key=(project,tuple(token(p) for p in paths))
    cached=getattr(campaign,'_project_at_resource_counts_cache',None)
    if manifest is None and cached and cached[0]==key:return dict(cached[1])
    manifest=manifest if manifest is not None else campaign.load_ingest_manifest()
    rows={photograph_sha256(r):r for r in manifest.get('selected_images',[]) if photograph_sha256(r)}
    if not rows:return None
    accepted={photograph_sha256(e):e for e in campaign.list_plate_approved_entries() if photograph_sha256(e) in rows}
    complete=partial=negative=plates=missing=requires_fix=0
    for sha,row in rows.items():
        entry=accepted.get(sha)
        if not entry:
            if row.get('annotation_quality')=='missing':missing+=1
            else:requires_fix+=1
            continue
        active=entry.get('plates') or []
        unique=set()
        for p in active:
            attrs=p.get('attributes') or {}
            identity=attrs.get('source_object_key') or attrs.get('plate_annotation_id')
            unique.add(identity or json.dumps(p.get('polygon'),sort_keys=True))
        plates+=len(unique);negative+=not active
        def covered(p):
            if (p.get('attributes') or {}).get('reference_version_conflict')=='true':return False
            quad=p.get('quad')
            if not quad:return False
            return any(len(a.get('polygon') or [])==len(quad) and max(abs(float(x)-float(y)) for v,w in zip(quad,a['polygon']) for x,y in zip(v,w))<=.1 for a in active)
        source_plates=(row.get('external_annotation') or {}).get('plates',[])
        if row.get('annotation_quality')=='ready' or all(covered(p) for p in source_plates):complete+=1
        else:partial+=1;requires_fix+=1
    result=dict(photographs=len(rows),AT_ready_photographs=complete,AT_accepted_photographs=len(accepted),AT_partial_photographs=partial,AT_negative_photographs=negative,AT_ready_plates=plates,AT_missing=missing,AT_requires_fix=requires_fix,import_in_progress=bool(manifest.get('resource_import_in_progress')))
    campaign._project_at_resource_counts_cache=(key,dict(result))
    return result


def resource_summary(campaign,*,manifest=None):
    from .registry.az_campaign_resource import summarize_project_az_resource
    manifest=manifest if manifest is not None else campaign.load_ingest_manifest()
    rows=manifest.get('selected_images',[]);quality=Counter(r.get('annotation_quality','missing') for r in rows)
    folder=campaign.state['projects'][campaign.get_active_project_name()]['folder_name']
    az=summarize_project_az_resource(AZRegistry.for_workspace(Path(campaign.state_file).parent),project_id=project_id_from_folder_name(folder)).to_dict()
    from .ranking.scene_classification import FILENAME,read as read_classification,REVIEWED
    classification_path=campaign.get_iteration_raw_dir()/FILENAME
    classification=read_classification(classification_path) if classification_path.is_file() else {}
    at=project_at_resource_counts(campaign,manifest=manifest) or dict(photographs=0,AT_ready_photographs=0,AT_accepted_photographs=0,AT_partial_photographs=0,AT_negative_photographs=0,AT_ready_plates=0,AT_missing=0,AT_requires_fix=0)
    if not rows:at['AT_ready_plates']=campaign.get_plate_approved_set_stats().get('plates',0)
    issues=(manifest.get('external_resource_summary') or {}).get('issues',manifest.get('external_resource_import_issues',[]))
    unavailable=sum(i.get('scope')=='photograph' for i in issues)
    return dict(at,protected_train=sum(r.get('protected_train',False) for r in rows),protected_val=sum(r.get('protected_val',False) for r in rows),scene_classification_reviewed=sum(v==REVIEWED for v in classification.get('classification_by_sha256',{}).values()),scene_classification_total=len(rows),assigned_splits=dict(Counter(r.get('assigned_split') for r in rows)),AZ=az,unavailable_source_files=unavailable,import_in_progress=bool(manifest.get('resource_import_in_progress')))


def project_resource_overview(campaign):
    """Current project counts for resource windows, independent of gate contracts."""
    import xml.etree.ElementTree as ET
    from .plate_ground_truth import plate_text_reference
    manifest=campaign.load_ingest_manifest() or {}
    summary=resource_summary(campaign,manifest=manifest)
    rows=manifest.get('selected_images',[])
    xml_root=campaign.get_project_root_dir(campaign.get_active_project_name())/'_staging/auto_annotations'
    base=xml_root/'project_resources/annotations.xml'
    run=campaign.get_step2_staging_run()
    if not run:
        run=(campaign.get_iteration_artifact_bundle().get('step2_active_run') or {}).get('run_dir')
    paths=[base]
    if run:
        path=xml_root/Path(run)/'annotations.xml'
        if path!=base and path.resolve().is_relative_to(xml_root.resolve()):paths.append(path)
    paths=[path for path in paths if path.is_file()]
    # The current run refines the base XML. Count each native plate ID once.
    stamps=tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths)
    cached=getattr(campaign,'_resource_window_gt_counts',None)
    if cached and cached[0]==stamps:
        gt=cached[1]
    else:
        active={}
        for path in paths:
            for _,node in ET.iterparse(path,events=('end',)):
                if node.tag!='image':continue
                for plate in node:
                    if plate.tag not in ('polygon','box') or plate.get('label')!='plate':continue
                    attrs={a.get('name'):a.text or '' for a in plate.findall('attribute')}
                    if attrs.get('auto_proposal')=='true':continue
                    key=attrs.get('plate_annotation_id') or attrs.get('source_object_key')
                    if key:active[key]=plate_text_reference(attrs)[0]
                node.clear()
        gt=dict(Counter(active.values())) if paths else None
        campaign._resource_window_gt_counts=(stamps,gt)
    summary.update(gt=gt, collections=len(manifest.get('input_collections',{})),
                   project_models={key:Path(model['path']).name for key in ('plate','char')
                                   if (model:=campaign.get_effective_project_model(key)).get('path')},
                   issues=len((manifest.get('external_resource_summary') or {}).get('issues',[])),
                   native_reference_photos=sum(bool(r.get('native_reference_binding')) for r in rows))
    if any(r.get('native_reference_binding') for r in rows):
        import sqlite3
        try:
            _,ctx=sorter_scope_context(campaign,manifest)
            summary.update(frozen_photos=len(ctx['final_order']),frozen_name=ctx.get('study'),frozen_reservations=ctx['final_reserved_count'])
        except (OSError,ValueError,KeyError,sqlite3.Error) as exc:summary['frozen_error']=str(exc)
    return summary


def mobile_package_descriptor(path):
    import zipfile
    with zipfile.ZipFile(path) as archive:
        if archive.getinfo('manifest.json').file_size>2*1024*1024:
            raise ValueError('Manifest pakietu jest zbyt duży.')
        manifest=json.loads(archive.read('manifest.json'))
    if manifest.get('schema')=='alpr.package.v1':return 'alpr'
    if manifest.get('schema')=='alpr.model.v1' and manifest.get('role') in ('plate','character','vehicle'):
        return manifest['role']
    raise ValueError('Nieobsługiwany format lub rola pakietu modelu.')


def import_mobile_package(path, *, progress=None):
    """Add a validated, immutable package to the existing Desktop model library."""
    import tempfile
    from .config import CONFIG
    from .exporters.mobile_model_exporter import MobileModelExporter,MobileAlprPackageExporter
    role=mobile_package_descriptor(path)
    folder=CONFIG.get_mobile_model_packages_dir(role) if role!='alpr' else CONFIG.DIR_6_MODELS_MOBILE_PACKAGES/'alpr'
    folder.mkdir(parents=True,exist_ok=True)
    destination=folder/Path(path).with_suffix('.alprmodel').name
    if progress:progress(10,'Czytam pakiet do weryfikacji…')
    with tempfile.NamedTemporaryFile(dir=folder,suffix='.tmp',delete=False) as out:
        temp=Path(out.name)
    try:
        shutil.copyfile(path,temp)
        if mobile_package_descriptor(temp)!=role:raise ValueError('Plik pakietu uległ zmianie.')
        if progress:progress(50,'Sprawdzam manifest, skład i sumy kontrolne pakietu…')
        (MobileAlprPackageExporter() if role=='alpr' else MobileModelExporter()).validate_package(temp)
        try:os.link(temp,destination)
        except FileExistsError:
            with destination.open('rb') as current,temp.open('rb') as incoming:
                if hashlib.file_digest(current,'sha256').digest()!=hashlib.file_digest(incoming,'sha256').digest():
                    raise ValueError('Biblioteka już zawiera inny pakiet o tej nazwie.')
        return dict(message='Pakiet dostępny w bibliotece modeli: '+destination.name)
    finally:temp.unlink(missing_ok=True)

def sorter_project_binding(campaign, manifest):
    rows=manifest.get('selected_images',[])
    directories={r['native_reference_binding']['directory'] for r in rows if r.get('native_reference_binding')}
    binding=dict(manifest_path=str(campaign.get_ingest_manifest_path()),project_key=str(manifest['project']),
                 registry_path=str(Path(campaign.state_file).parent/'_registry/alpr_registry.sqlite3'))
    if len(directories)==1:binding['frozen_material']=next(iter(directories))
    project=manifest.get('scene_sorter_project')
    if project and Path(project).is_file():
        prior=_read(project).get('setup',{}).get('desktop_project') or {}
        subset=prior.get('subset_sha256')
        if (subset and prior.get('manifest_path')==binding['manifest_path']
                and prior.get('project_key')==binding['project_key']
                and set(subset)<={r['content_sha256'] for r in rows}):
            binding['subset_sha256']=subset
    return binding


def sorter_scope_context(campaign, manifest=None):
    from .ranking import sorter_bridge
    import sys
    checkout=str(sorter_bridge.default_checkout())
    if checkout not in sys.path:sys.path.insert(0,checkout)
    from alpr_eval_sorter import project_scope
    if manifest is None:manifest=campaign.load_ingest_manifest()
    return project_scope, project_scope.load(sorter_project_binding(campaign,manifest),manifest=manifest)


def prepare_project_sorter(campaign,*,progress=None,source_sha256=None,scope_key=None,collection_ids=(),expected_members=None):
    """Use native photograph/reference transport without copying the raw pool."""
    from copy import copy,deepcopy
    from .ranking import photo_material as pm,photo_reference as photo,scene_classification as sc,source_routing,sorter_bridge
    manifest=campaign.load_ingest_manifest()
    if progress:progress(12,'Czytam manifest projektu i zapisane identyfikatory fotografii…')
    rows={r['content_sha256']:r for r in manifest.get('selected_images',[])}
    if not rows or manifest.get('resource_import_in_progress'):raise ValueError('Najpierw zakończ import zasobów projektu.')
    raw=campaign.get_iteration_raw_dir()
    binding=sorter_project_binding(campaign,manifest)
    view=None
    if scope_key is not None:
        scope,context=sorter_scope_context(campaign,manifest)
        if scope_key not in scope.scopes(context).values():raise ValueError('Zakres nie jest dostępny w tym projekcie.')
        hashes=list(scope.members(context,scope_key,collection_ids))
        if not hashes or (expected_members is not None and list(expected_members)!=hashes):
            raise ValueError('Skład zakresu jest pusty lub zmienił się. Wybierz go ponownie.')
        view=dict(scope=scope_key,collection_ids=list(collection_ids))
    elif source_sha256 is not None:
        subset=list(dict.fromkeys(source_sha256))
        if not subset or not set(subset)<=set(rows):raise ValueError('Podzbiór Sortowni jest pusty lub zawiera SHA spoza projektu.')
        binding['subset_sha256']=subset
        view=dict(scope='subset')
    def bind(project):
        # Locators in the existing Sorter project; the Desktop manifest remains authoritative.
        import sys
        sys.path.insert(0,str(sorter_bridge.default_checkout()))
        from alpr_eval_sorter.project import Project
        saved=_read(project).get('setup',{})
        if saved.get('desktop_project')==binding and (view is None or saved.get('operator_view')==view):return
        owner=Project.open(project,lambda *args:None)
        try:
            setup,problem=owner.configuration()
            if problem:raise ValueError(problem)
            setup['desktop_project']=binding
            if view is not None:setup['operator_view']=view
            owner.update(setup,owner.binding);owner.flush()
        finally:owner.close()
    # Resume the same native Sortownia journal, including unfinished tags.
    # A previous launch may have completed before its campaign link was saved.
    for candidate in (manifest.get('scene_sorter_project'),sorter_bridge.latest_project()):
        if not candidate or not Path(candidate).is_file():continue
        if progress:progress(55,'Sprawdzam tożsamość zapisanej sesji Sortowni…')
        existing=sorter_bridge.inspect_project(candidate)
        state=existing.get('state',{})
        if state.get('material_purpose')=='classification' and Path(state.get('source_dir','')).resolve()==raw.resolve() and {r.get('candidate_sha256') for r in state.get('records',[])}==set(rows):
            bind(candidate)
            if manifest.get('scene_sorter_project')!=str(candidate):
                manifest['scene_sorter_project']=str(candidate)
                if campaign.save_ingest_manifest(manifest) is None:raise ValueError('Nie zapisano powiązania projektu Sortowni.')
            if progress:progress(100,'Gotowy zakres zapisanej sesji Sortowni.')
            return dict(project=str(candidate),resumed=True)
    if progress:progress(5,'Przygotowuję natywny materiał fotografii do Sortowni…')
    material=pm.DirectoryMaterial.select(raw,paths=[Path(r['target_path']) for r in rows.values()],header_only=True)
    adapted=copy(material);adapted.annotation_protocol=photo.ASSISTED_PROTOCOL
    adapted.predictions_exposed=any(r.get('native_reference_binding') or (r.get('external_annotation') or {}).get('historical_approval') for r in rows.values())
    if material.default_output.exists():ref=material.reference()
    else:ref=photo.PhotoReference(adapted)
    data=deepcopy(ref.data);data['schema']=photo.SCHEMA_V3
    preview=Path(campaign.get_step3_preview_dir())
    crops=_read(preview/'metadata.json') if (preview/'metadata.json').is_file() else {}
    chars={}
    artifacts={p.stem:p for p in (preview/'images').iterdir() if p.is_file()}
    for pid,crop in crops.items():
        sha=crop.get('source_file_sha256')
        artifact=artifacts.get('crop_'+crop.get('crop_identity_sha256',''))
        chars.setdefault(sha,[]).append(dict(crop_id=crop.get('crop_id'),crop_identity_sha256=crop.get('crop_identity_sha256'),artifact_path=str(artifact) if artifact else None,characters=crop.get('characters',[]),coordinate_space='existing_crop_pixels',image_preparation=crop.get('image_preparation')))
    for key,image in material.images.items():
        row=rows[image['source_file_sha256']];scene=row.get('external_annotation') or {}
        if ref.state(key)['presence']!='UNRESOLVED':continue
        state=dict(presence='UNRESOLVED',objects=[],available_character_references=chars.get(row['source_identity_sha256'],[]))
        if row.get('annotation_quality')=='ready' and [row['width'],row['height']]==[image['width'],image['height']]:
            state['presence']='NO_PLATES' if scene.get('explicit_negative') else 'PRESENT'
            for number,plate in enumerate(scene.get('plates',[])):
                obj=dict(object_id='PGT:'+row['source_identity_sha256'][:20]+'_'+str(number),quad=plate['quad'],gt_text='',geometry_exclusion_reason='',text_exclusion_reason=plate.get('text_exclusion_reason',''))
                photo._explicit_geometry(obj)
                if plate.get('source_text'):
                    if plate.get('masked_positions'):obj.update(text_state='PARTIAL_TEXT',partial_text=plate['source_text'],text_exclusion_reason='UC3M masked fields — excluded from full OCR')
                    else:obj.update(text_state='FULL_TEXT',gt_text=plate['source_text'])
                state['objects'].append(obj)
        else:state['source_annotations_pending_geometry']=scene
        data['reviews'][key]=dict(cursor=0,timeline=['import'],versions={'import':dict(state=state,action='COPY_PROJECT_RESOURCES_NO_NEW_REVIEW',annotation_protocol=ref.annotation_protocol,predictions_exposed=ref.predictions_exposed)})
    ref._save(data,material.order[0],'COPY_PROJECT_RESOURCES_NO_NEW_REVIEW')
    _atomic_write(raw/'.alpr_material.json',dict(schema='alpr.photo_material_location.v1',material_directory=str(material.directory),material_sha256=photo.digest(material.sort_path)))
    if progress:progress(70,'Przygotowuję projekt klasyfikacji fotografii…')
    project=source_routing.sorter_project(material,workspace=Path(campaign.state_file).parent,name=campaign.get_active_project_name()+' — cechy')
    manifest['scene_sorter_project']=str(project)
    bind(project)
    if campaign.save_ingest_manifest(manifest) is None:raise ValueError('Nie zapisano powiązania projektu Sortowni.')
    return dict(project=str(project),material=str(material.directory))

def receive_project_classification(campaign,manifest_path,*,scope_sha256=None,frozen_context=None):
    from copy import deepcopy
    from types import SimpleNamespace
    from .ranking.scene_classification import read,from_sorter,FILENAME,validate,REVIEWED,Store
    raw=campaign.get_iteration_raw_dir();path=raw/FILENAME;original=read(path);data=deepcopy(original)
    source=_read(manifest_path);classification=source.get('material_purpose')=='classification'
    selected=set(source.get('classification_population_sha256',source.get('selected_image_sha256',[]))) if classification else set(source.get('selected_image_sha256',[]))
    population=set(data['population_sha256'])
    if not selected or not selected<=population:raise ValueError('Wynik Sortowni zawiera fotografie spoza projektu.')
    if scope_sha256 is not None:
        scope_set=set(scope_sha256)
        if not scope_set or not scope_set<=selected:raise ValueError('Zakres cech jest pusty lub nie odpowiada manifestowi Sortowni.')
        selected=scope_set
    incoming=from_sorter(manifest_path,selected,require_completed=not classification);count=0
    data['tag_catalog']=list(dict.fromkeys([*data['tag_catalog'],*incoming['tag_catalog']]))
    for sha,state in incoming['classification_by_sha256'].items():
        if state==REVIEWED:
            data['tags_by_sha256'][sha]=incoming['tags_by_sha256'].get(sha,[])
            data['classification_by_sha256'][sha]=state;count+=1
    if count==0:return 0
    for source_info in incoming['sources']:
        if source_info not in data['sources']:data['sources'].append(source_info)
    validate(data,population)
    if frozen_context is None and hasattr(campaign,'get_ingest_manifest_path'):
        _,frozen_context=sorter_scope_context(campaign)
    if frozen_context and frozen_context.get('final_set'):
        material=SimpleNamespace(directory=Path(frozen_context['binding']['frozen_material']),images=frozen_context['frozen_rows'])
        frozen_store=Store(material);subset=deepcopy(frozen_store.data)
        for sha in selected.intersection(frozen_store.population):
            if incoming['classification_by_sha256'].get(sha)!=REVIEWED:continue
            tags=data['tags_by_sha256'][sha];prior=subset['tags_by_sha256'].get(sha,[])
            if (subset['classification_by_sha256'].get(sha)==REVIEWED and prior!=tags
                    and (original['classification_by_sha256'].get(sha)!=REVIEWED or prior!=original['tags_by_sha256'].get(sha,[]))):
                raise ValueError('Materiał pokazu ma inne zapisane cechy tej fotografii: '+sha)
            subset['classification_by_sha256'][sha]=REVIEWED;subset['tags_by_sha256'][sha]=tags
        if subset!=frozen_store.data:
            subset['tag_catalog']=list(dict.fromkeys(subset['tag_catalog']+incoming['tag_catalog']))
            subset['sources']+=[r for r in incoming['sources'] if r not in subset['sources']]
            frozen_store.save(subset)
    if data!=original:
        # Preserve the native history and detect concurrent edits in Desktop.
        material=SimpleNamespace(directory=raw,images={sha:{'source_file_sha256':sha} for sha in population})
        project_store=Store(material)
        if project_store.data!=original:raise ValueError('Klasyfikacja projektu zmieniła się. Ponów odbiór.')
        project_store.save(data)
    return count
