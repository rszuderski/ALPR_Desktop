"""Targeted native label propagation; synthetic outcomes are never study results."""
from copy import deepcopy
from pathlib import Path
import json
import tkinter as tk

import pytest
from PIL import Image

from auto_annotation_tool.ranking import scene_classification as tags
from auto_annotation_tool.ranking import photo_material as mat, photo_reference as photo
from auto_annotation_tool.ranking import final180_reference as ref, final180_mobile as mobile
from auto_annotation_tool.ranking import final180_display as display
from test_final180_desktop import scoring_state, plate, candidate, frozen


def material(tmp_path, n=3):
    source=tmp_path/'photos';source.mkdir(parents=True)
    for i in range(n):Image.new('RGB',(100,100),(i,20,30)).save(source/f'{i}.png')
    return mat.DirectoryMaterial.select(source,store=tmp_path/'store',remember_recent=False)


def test_sha_rename_reorder_reviewed_empty_and_no_image_io_on_save(tmp_path,monkeypatch):
    m=material(tmp_path);pop=tags.population(m);a,b,c=sorted(pop)
    manifest=tmp_path/'sorting_manifest.json'
    manifest.write_text(json.dumps(dict(schema='alpr.eval_sorting_manifest.v2',tag_scope='photograph',
        copy_status='completed',tag_catalog=['blur','small'],selected_image_sha256=[c,a,b],
        tags_by_sha256={a:['blur','small'],b:[]},classification_by_sha256={c:'REVIEWED'})))
    store=tags.Store(m);store.import_sorter(manifest)
    assert tags.describe(store.data,b)=='Brak klasyfikacji'
    assert tags.describe(store.data,c)=='Bez wyróżnionych cech'
    monkeypatch.setattr(m,'verify',lambda *a:pytest.fail('label save must not read photos'))
    store.set_tags(b,[])
    assert tags.Store(m).data==store.data
    assert tags.matches(store.data,a,['blur','small'],all_tags=True)
    assert not tags.matches(store.data,b,['blur'])
    assert tags.matches(store.data,b,state='REVIEWED_EMPTY')
    conflicting=tags.Store(m);store.set_tags(a,['blur'])
    with pytest.raises(ValueError,match='innym oknie'):conflicting.set_tags(a,[])


def test_native_z2_roundtrip_by_bytes_not_name_and_gt_unchanged(tmp_path):
    import shutil
    m=material(tmp_path);g=m.reference(create=True);g.empty(m.order[0]);before=g.path.read_bytes()
    store=tags.Store(m);store.save(tags.empty(tags.population(m),['small']))
    sha=m.images[m.order[0]]['source_file_sha256'];store.set_tags(sha,['small'])
    package=tmp_path/'z2';package.mkdir()
    renamed=package/'renamed.png';shutil.copyfile(m.verify(m.order[0]),renamed)
    binding=tags.carry_z2(package,[renamed],[m.directory])
    assert binding['sha256']==photo.digest(package/tags.FILENAME)
    assert tags.read(package/tags.FILENAME)['tags_by_sha256'][sha]==['small']
    assert before==g.path.read_bytes()
    changed=mat.DirectoryMaterial.select(package,store=tmp_path/'store',remember_recent=False)
    report=mat.reference_compatibility(changed,g.path)
    assert len(report['mapping'])==1
    assert tags.Store(changed).data['tags_by_sha256'][sha]==['small']


def test_native_groups_include_missing_reads_negatives_unknown_and_overlaps():
    exps=[];rows=[];frames=[]
    for i,kind in enumerate(('correct','missing','negative','unknown')):
        e,s,f=scoring_state([] if kind=='negative' else [plate('p'+str(i))],
            [candidate('a',[10,10,40,30])] if kind=='correct' else [])
        e.update(exposure_id='e'+str(i),position=i+1,photo_sha256=str(i)*64)
        f.update(exposure_id=e['exposure_id'],frame_key='f'+str(i))
        if kind=='unknown':f=None
        r=mobile.score_frame(e,s,f);r['gt_status']='GT_COMPLETE'
        rows.append(r);exps.append(e)
        if f:frames.append(f)
    data=tags.empty([e['photo_sha256'] for e in exps],['small','blur'])
    for i in (0,1):
        data['tags_by_sha256'][str(i)*64]=['small','blur'];data['classification_by_sha256'][str(i)*64]='REVIEWED'
    data['classification_by_sha256']['2'*64]='REVIEWED'
    report=dict(rows=rows,frames=frames,scene_classification=data)
    result={r['group_id']:r for r in tags.groups(report,dict(exposures=exps))}
    small=result['TAG:small']
    assert small['photographs']==2 and small['full_read_gt']==2 and small['full_read_rate']==.5
    assert small['fn']==1 and small['no_reads']==1
    assert result['ALL']['photographs']==4 and result['ALL']['full_read_gt']==3
    assert result['ALL']['full_read_rate'] is None and result['ALL']['unassessable_exposures']==1
    assert result['REVIEWED_EMPTY']['exposures']==1 and result['UNCLASSIFIED']['exposures']==1
    assert small['terminal_time_n']==0 and small['terminal_time_p50_ms'] is None
    assert result['TAG:blur']['exposures']==small['exposures']
    assert all('scene_tags' not in p for r in rows for p in r['plates'])


def test_snapshot_immutable_and_no_final500_until_complete(tmp_path):
    m=material(tmp_path);store=tags.Store(m);store.save(tags.empty(tags.population(m),['small']))
    a=next(iter(tags.population(m)));store.set_tags(a,['small'])
    p,_=mat.prepare_presentation(m,screen=(1920,1080),dwell_seconds=5)
    doc,_,_=ref.load(p);snapshot=tags.frozen(p,doc)
    store.set_tags(a,[])
    assert tags.frozen(p,doc)==snapshot
    assert mat.final500_readiness(m)
    (p/tags.FILENAME).write_text('{}')
    with pytest.raises(ValueError,match='Zamrożone cechy'):ref.load(p)


def test_native_existing_gt_subset_preserves_states_qualification_and_labels_only_ui(tmp_path,monkeypatch):
    original=frozen(tmp_path/'old');_,source,gt=ref.load(original)
    before=gt.path.read_bytes();sha={source.images[k]['source_file_sha256'] for k in source.order[:2]}
    merged=mat.assemble_material([(source,gt,sha)],store=tmp_path/'merged',catalog=['small'],station=None,existing_shas=sha)
    copied=merged.reference();old={r['source_file_sha256']:k for k,r in source.images.items()}
    for key,r in merged.images.items():assert copied.state(key)==gt.state(old[r['source_file_sha256']])
    assert before==gt.path.read_bytes() and len(copied.data['prior_native_qualification'])==2
    assert mat.DirectoryMaterial.select(merged.root).directory==merged.directory
    z2=tmp_path/'z2_run';z2.mkdir();tags.inherit_z2(z2,merged.root)
    assert tags.read(z2/tags.FILENAME)['population_sha256']==sorted(sha)
    plan=ref.freeze_photographs(merged.root,tmp_path/'subset_check',screen=(1920,1080),source_material=merged)
    doc=photo.read_json(plan/'manifest.json');doc['material_binding']=merged.binding();ref._write_plan(plan,doc)
    snapshot=mat.reference_for_presentation(merged,plan)
    assert ref.reference_preflight(plan,reference_path=snapshot)['counts']['GT_COMPLETE']==2
    root=tk.Tk();root.withdraw()
    from auto_annotation_tool.gui.z4_photo_reference import PhotoReferenceWindow
    baseline=copied.path.read_bytes()
    win=PhotoReferenceWindow(root,copied.material,reference=copied,labels_only=True);root.update()
    win._save_scene_tags(['small']);win.select(merged.order[1]);win._save_scene_tags([]);root.update()
    assert win.readonly and win.scene_status.get()=='Bez wyróżnionych cech'
    assert copied.path.read_bytes()==baseline
    win.close();root.destroy()
    reloaded=tags.Store(merged)
    assert len(reloaded.data['classification_by_sha256'])==2
    with pytest.raises(ValueError,match='nie jest gotowy'):mat.prepare_presentation(merged,screen=(1920,1080),dwell_seconds=5)


def test_native_display_aggregation_is_identical_and_keeps_latency_denominator():
    from test_final180_display import setup,run
    native=run(setup())
    assert display.summarize_display(native['rows'],planned_exposures=2)==native['summary']
    assert native['summary']['terminal_read_latency_ms']['n']==2
    assert native['summary']['readable_gt']==2


def test_complete_synthetic_132_plus_368_freezes_gt_labels_and_station(tmp_path,monkeypatch):
    """500 tiny synthetic negatives; preparation only, no PresentationRun/phone."""
    from auto_annotation_tool.ranking import station_geometry as station
    source=tmp_path/'synthetic';source.mkdir()
    for i in range(500):Image.new('RGB',(8,8),(i%256,i//256,33)).save(source/f'{i}.png')
    m=mat.DirectoryMaterial.select(source,store=tmp_path/'input',remember_recent=False)
    gt=m.reference(create=True);gt.empty(m.order[0]);data=deepcopy(gt.data)
    for k in m.order[1:]:data['reviews'][k]=deepcopy(data['reviews'][m.order[0]])
    gt._save(data,m.order[0],'SYNTHETIC_FIXTURE_ALL_NEGATIVES')
    labels=tags.empty(tags.population(m),['small'])
    labels['classification_by_sha256']={s:tags.REVIEWED for s in labels['population_sha256']}
    tags.Store(m).save(labels)
    synthetic=dict(status='VERIFIED',sha256='c'*64,synthetic_test_only=True)
    monkeypatch.setattr(station,'bound_profile',lambda b:synthetic)
    monkeypatch.setattr(station,'load',lambda p:synthetic)
    binding=dict(path=str(tmp_path/'synthetic_station.json'),sha256='c'*64)
    merged=mat.assemble_material([(m,gt,tags.population(m))],store=tmp_path/'combined',catalog=['small'],
        station=binding,existing_shas=sorted(tags.population(m))[:132])
    assert mat.final500_readiness(merged)==[]
    prepared,bound=mat.prepare_presentation(merged,screen=(1920,1080),dwell_seconds=5)
    manifest,_,frozen_gt=ref.load(prepared)
    assert bound is None and manifest['study_freeze']['photographs']==500
    assert ref.reference_preflight(prepared)['counts']['GT_COMPLETE']==500
    assert frozen_gt.data['reviews']==merged.reference().data['reviews']
    assert not (prepared/'runs').exists()
    with pytest.raises(ValueError,match='OVERRIDE_FORBIDDEN'):
        ref.load(prepared,reference_path=merged.reference().path)
    # Later label work does not change the frozen snapshot.
    sha=next(iter(tags.population(merged)));tags.Store(merged).set_tags(sha,['small'])
    assert tags.frozen(prepared,manifest)['tags_by_sha256'].get(sha,[])==[]
    (prepared/'station_geometry.json').write_text('{}')
    with pytest.raises(ValueError,match='STATION_SNAPSHOT_CHANGED'):ref.load(prepared)
