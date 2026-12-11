"""Photograph labels, joined only by source SHA. No object labels or scorer."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import re

from ..gt_pack import _atomic_write_json

SCHEMA = 'alpr.scene_classification.v1'
FILENAME = 'scene_classification.json'
UNCLASSIFIED = 'UNCLASSIFIED'
REVIEWED = 'REVIEWED'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def empty(population, catalog=()):
    return dict(schema=SCHEMA, tag_scope='photograph', tag_catalog=list(catalog),
                population_sha256=sorted(set(population)), tags_by_sha256={},
                classification_by_sha256={}, sources=[])


def validate(data, population=None):
    if data.get('schema') != SCHEMA or data.get('tag_scope') != 'photograph':
        raise ValueError('Nieobsługiwany zapis cech fotografii.')
    catalog = data.get('tag_catalog')
    if not isinstance(catalog, list) or any(not isinstance(t, str) or not t.strip() for t in catalog) or len(set(catalog)) != len(catalog):
        raise ValueError('Nieprawidłowy katalog cech fotografii.')
    hashes = data.get('population_sha256', [])
    if not isinstance(hashes, list) or len(set(hashes)) != len(hashes) or any(not re.fullmatch('[0-9a-f]{64}', s) for s in hashes):
        raise ValueError('Nieprawidłowa populacja SHA fotografii.')
    if population is not None and set(hashes) != set(population):
        raise ValueError('Cechy dotyczą innej populacji fotografii (SHA).')
    tags = data.get('tags_by_sha256', {})
    states = data.get('classification_by_sha256', {})
    if not isinstance(tags, dict) or not isinstance(states, dict) or (set(tags) | set(states)) - set(hashes):
        raise ValueError('Cechy wskazują fotografię spoza materiału.')
    for sha in hashes:
        values = tags.get(sha, [])
        if not isinstance(values, list) or len(set(values)) != len(values) or set(values) - set(catalog):
            raise ValueError('Nieznana lub powtórzona cecha fotografii.')
        state = states.get(sha, UNCLASSIFIED)
        if state not in (UNCLASSIFIED, REVIEWED) or (values and state != REVIEWED):
            raise ValueError('Niezgodny status klasyfikacji fotografii.')
    groups=data.get('groups_by_sha256',{})
    origins=data.get('material_origin_by_sha256',{})
    if not isinstance(origins,dict) or set(origins)-set(hashes) or any(v not in ('original','synthetic','unknown') for v in origins.values()):
        raise ValueError('Nieprawidłowe pochodzenie fotografii.')
    if not isinstance(groups,dict) or set(groups)-set(hashes):
        raise ValueError('Grupy wskazują fotografię spoza materiału.')
    for group in groups.values():
        if not isinstance(group,dict) or set(group)-{'dataset_group','session_group'}:
            raise ValueError('Nieprawidłowe powiązanie grup fotografii.')
        if any(not isinstance(v,str) or not v.strip() for v in group.values()):
            raise ValueError('Pusta nazwa grupy fotografii.')
    return data


def read(path, population=None):
    return validate(json.loads(Path(path).read_text(encoding='utf-8-sig')), population)


def from_sorter(path, population, *, require_completed=True):
    path = Path(path)
    raw = path.read_bytes()
    source = json.loads(raw.decode('utf-8-sig'))
    if source.get('schema') != 'alpr.eval_sorting_manifest.v2' or source.get('tag_scope') != 'photograph':
        raise ValueError('Wybierz manifest wieloetykietowy Sortowni.')
    if require_completed and source.get('copy_status') != 'completed':
        raise ValueError('Najpierw zatwierdź zapis fotografii w Sortowni.')
    selected = set(source.get('selected_image_sha256', []))
    if not require_completed and source.get('material_purpose')=='classification':
        selected=set(source.get('classification_population_sha256',selected))
    if not set(population) <= selected:
        raise ValueError('Manifest Sortowni nie obejmuje fotografii materiału (SHA).')
    data = empty(population, source['tag_catalog'])
    data['groups_by_sha256']={s:deepcopy(v) for s,v in source.get('groups_by_sha256',{}).items() if s in population}
    data['material_origin_by_sha256']={s:v for s,v in source.get('material_origin_by_sha256',{}).items() if s in population}
    for sha in data['population_sha256']:
        tags = list(source.get('tags_by_sha256', {}).get(sha, []))
        # Old manifests wrote [] even for selection with no classification.
        explicit = source.get('classification_by_sha256', {}).get(sha) == REVIEWED
        data['tags_by_sha256'][sha] = tags
        data['classification_by_sha256'][sha] = REVIEWED if tags or explicit else UNCLASSIFIED
    data['sources'] = [dict(kind='SORTOWNIA_MANIFEST', path=str(path.resolve()),
                            sha256=hashlib.sha256(raw).hexdigest())]
    if path.read_bytes() != raw:
        raise ValueError('Manifest Sortowni zmienił się podczas odczytu.')
    return validate(data)


def population(material):
    return {r['source_file_sha256'] for r in material.images.values()}


def material_directory(source):
    """An explicit inverse location binding for owned composite photo folders."""
    from .photo_reference import digest
    root=Path(source).resolve();link=root/'.alpr_material.json'
    if not link.is_file():return None
    data=json.loads(link.read_text(encoding='utf-8-sig'))
    directory=Path(data['material_directory']).resolve()
    if data.get('schema')!='alpr.photo_material_location.v1' or digest(directory/'material.json')!=data.get('material_sha256'):
        raise ValueError('Niezgodne powiązanie folderu fotografii z materiałem.')
    location=json.loads((directory/'location.json').read_text(encoding='utf-8-sig'))
    if Path(location['source_root']).resolve()!=root:raise ValueError('Powiązanie wskazuje inny katalog fotografii.')
    return directory


class Store:
    """Small atomic sidecar. Saving a tag never reads photographs or exclusions."""
    def __init__(self, material):
        self.path = material.directory / FILENAME
        self.population = population(material)
        self.data = read(self.path, self.population) if self.path.exists() else empty(self.population)
        self.disk_sha = hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path.exists() else None

    def save(self, data):
        validate(data, self.population)
        actual = hashlib.sha256(self.path.read_bytes()).hexdigest() if self.path.exists() else None
        if actual != self.disk_sha:
            raise ValueError('Cechy zmieniły się w innym oknie. Otwórz materiał ponownie.')
        if self.path.exists():
            history = self.path.parent / 'scene_classification_history'
            history.mkdir(exist_ok=True)
            target = history / (self.disk_sha + '.json')
            if not target.exists():
                with target.open('xb') as stream:
                    stream.write(self.path.read_bytes())
        _atomic_write_json(self.path, data)
        self.disk_sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.data = deepcopy(data)

    def set_tags(self, sha, tags):
        if sha not in self.population:
            raise ValueError('Fotografia spoza materiału.')
        data = deepcopy(self.data)
        data['tags_by_sha256'][sha] = list(tags)
        data['classification_by_sha256'][sha] = REVIEWED
        self.save(data)

    def import_sorter(self, path):
        incoming = from_sorter(path, self.population)
        # Never silently discard subsequent local operator decisions.
        for sha in self.population:
            if self.data['classification_by_sha256'].get(sha) == REVIEWED:
                incoming['tags_by_sha256'][sha] = self.data['tags_by_sha256'].get(sha, [])
                incoming['classification_by_sha256'][sha] = REVIEWED
        self.save(incoming)


def describe(data, sha):
    if data.get('classification_by_sha256', {}).get(sha, UNCLASSIFIED) != REVIEWED:
        return 'Brak klasyfikacji'
    return ', '.join(data.get('tags_by_sha256', {}).get(sha, [])) or 'Bez wyróżnionych cech'


def matches(data, sha, tags=(), *, all_tags=False, state='ALL'):
    status = data.get('classification_by_sha256', {}).get(sha, UNCLASSIFIED)
    values = set(data.get('tags_by_sha256', {}).get(sha, []))
    if state == UNCLASSIFIED and status != UNCLASSIFIED:
        return False
    if state == 'REVIEWED_EMPTY' and (status != REVIEWED or values):
        return False
    return not tags or (set(tags) <= values if all_tags else bool(set(tags) & values))


def frozen(prepared, manifest):
    """Only the snapshot pinned by the presentation can classify its results."""
    hashes = {e['photo_sha256'] for e in manifest['exposures']}
    binding = manifest.get('scene_classification')
    if not binding:
        return empty(hashes)
    if binding.get('path') != FILENAME:
        raise ValueError('Nieprawidłowa ścieżka zamrożonych cech.')
    path = Path(prepared) / FILENAME
    if hashlib.sha256(path.read_bytes()).hexdigest() != binding['sha256']:
        raise ValueError('Zamrożone cechy fotografii zostały zmienione.')
    return read(path, hashes)


def carry_z2(destination, image_paths, source_roots):
    """Carry document-level labels through native Z2 import/export, never XML shapes.

    Hash only the explicitly imported/exported photographs; no directory scan.
    """
    from .photo_reference import digest
    candidates = []
    for root in source_roots:
        if not root:
            continue
        root = Path(root)
        linked=material_directory(root)
        for parent in ([linked] if linked else [])+[root,root.parent]:
            for name in (FILENAME, 'sorting_manifest.json'):
                p = parent / name
                if p.is_file() and p not in candidates:
                    candidates.append(p)
    if not candidates:
        return None
    hashes = {digest(Path(p)) for p in image_paths}
    merged = empty(hashes)
    for path in candidates:
        if path.name == FILENAME:
            data = read(path)
            common = hashes & set(data['population_sha256'])
        else:
            raw = json.loads(path.read_text(encoding='utf-8-sig'))
            if raw.get('tag_scope') != 'photograph':
                continue
            common = hashes & set(raw.get('selected_image_sha256', []))
            data = from_sorter(path, common)
        for tag in data['tag_catalog']:
            if tag not in merged['tag_catalog']:
                merged['tag_catalog'].append(tag)
        for sha in common:
            _merge_origin(merged,data,sha)
            group=data.get('groups_by_sha256',{}).get(sha,{})
            if group:
                previous=merged.setdefault('groups_by_sha256',{}).get(sha,{})
                if any(k in previous and previous[k]!=v for k,v in group.items()):
                    raise ValueError('Sprzeczne grupy tej samej fotografii (SHA).')
                merged['groups_by_sha256'][sha]={**previous,**group}
            status = data['classification_by_sha256'].get(sha, UNCLASSIFIED)
            tags = data['tags_by_sha256'].get(sha, [])
            if merged['classification_by_sha256'].get(sha) == REVIEWED:
                if status == REVIEWED and set(merged['tags_by_sha256'][sha]) != set(tags):
                    raise ValueError('Sprzeczne cechy tej samej fotografii (SHA).')
                continue
            merged['tags_by_sha256'][sha] = tags
            merged['classification_by_sha256'][sha] = status
        merged['sources'].append(dict(path=str(path.resolve()), sha256=digest(path)))
    validate(merged)
    target = Path(destination) / FILENAME
    _atomic_write_json(target, merged)
    return dict(path=FILENAME, sha256=digest(target), tag_scope='photograph')


def inherit_z2(destination, source_root):
    """At Z2 run creation preserve metadata only, without scanning any images.

    The record is a source catalog, not a claim that every SHA is in this run.
    Actual exported/imported photos are intersected by SHA in carry_z2.
    """
    from .photo_reference import digest
    root=Path(source_root);linked=material_directory(root)
    for folder in ([linked] if linked else [])+[root,root.parent]:
        path=folder/FILENAME
        if path.is_file():
            data=read(path);break
        path=folder/'sorting_manifest.json'
        if path.is_file():
            source=json.loads(path.read_text(encoding='utf-8-sig'))
            if source.get('tag_scope')!='photograph':continue
            data=from_sorter(path,source.get('selected_image_sha256',[]));break
    else:return None
    target=Path(destination)/FILENAME
    if target.exists():
        # Existing local classifications must not be overwritten by reopening.
        read(target)
    else:_atomic_write_json(target,data)
    return dict(path=FILENAME,sha256=digest(target),tag_scope='photograph',population_scope='SOURCE_CATALOG_JOIN_BY_SHA')


def carry_training(destination, source_roots):
    """Preserve the existing scene catalog through crops/splits, without image IO.

    This remains photograph metadata. Dataset samples resolve their source SHA
    through the native provenance/augmentation manifests, never their filename.
    """
    from .photo_reference import digest
    merged=empty([]);found=False;seen=set()
    target=Path(destination)/FILENAME
    for root in source_roots:
        if not root:continue
        root=Path(root)
        for folder in (root,root.parent):
            path=folder/FILENAME
            if not path.is_file() or path.resolve() in seen:continue
            seen.add(path.resolve());data=read(path);found=True
            merged['population_sha256']=sorted(set(merged['population_sha256'])|set(data['population_sha256']))
            for tag in data['tag_catalog']:
                if tag not in merged['tag_catalog']:merged['tag_catalog'].append(tag)
            for sha in data['population_sha256']:
                _merge_origin(merged,data,sha)
                old=merged['classification_by_sha256'].get(sha,UNCLASSIFIED)
                new=data['classification_by_sha256'].get(sha,UNCLASSIFIED)
                tags=data['tags_by_sha256'].get(sha,[])
                if old==REVIEWED and new==REVIEWED and set(merged['tags_by_sha256'][sha])!=set(tags):
                    raise ValueError('Sprzeczne cechy fotografii w łączonych materiałach.')
                if old!=REVIEWED:
                    merged['classification_by_sha256'][sha]=new
                    merged['tags_by_sha256'][sha]=deepcopy(tags)
                group=data.get('groups_by_sha256',{}).get(sha,{})
                prior=merged.setdefault('groups_by_sha256',{}).get(sha,{})
                if any(k in prior and prior[k]!=v for k,v in group.items()):
                    raise ValueError('Sprzeczne grupy fotografii w łączonych materiałach.')
                if group:merged['groups_by_sha256'][sha]={**prior,**group}
            merged['sources'].append(dict(path=str(path.resolve()),sha256=digest(path)))
    if not found:return None
    merged['population_scope']='SOURCE_CATALOG_JOIN_BY_SHA'
    validate(merged);_atomic_write_json(target,merged)
    return dict(path=FILENAME,sha256=digest(target),tag_scope='photograph')


def source_sha(item):
    provenance=item.get('provenance') or item
    value=provenance.get('source_file_sha256') or provenance.get('source_image_sha256') or provenance.get('source_image_id') or ''
    value=str(value).removeprefix('img-sha256-')
    return value if re.fullmatch('[0-9a-f]{64}',value) else None


def _merge_origin(target,source,sha):
    value=source.get('material_origin_by_sha256',{}).get(sha,'unknown')
    prior=target.setdefault('material_origin_by_sha256',{}).get(sha,'unknown')
    if value!='unknown' and prior!='unknown' and value!=prior:
        raise ValueError('Sprzeczne pochodzenie tej samej fotografii.')
    target['material_origin_by_sha256'][sha]=value if value!='unknown' else prior


def bind_source_groups(items, classification):
    """Attach relations to existing sample provenance; do not copy scene tags."""
    if not classification:return items
    data=read(classification) if isinstance(classification,(str,Path)) else validate(classification)
    for item in items:
        group=data.get('groups_by_sha256',{}).get(source_sha(item),{})
        for key,value in group.items():
            if item.get(key) and item[key]!=value:raise ValueError('Sprzeczna grupa próbki i fotografii źródłowej.')
            item[key]=value
    return items


def attach(report, prepared, manifest):
    data = frozen(prepared, manifest)
    report['scene_classification'] = data
    by_id = {e['exposure_id']: e['photo_sha256'] for e in manifest['exposures']}
    for row in report['rows']:
        sha = by_id[row['exposure_id']]
        if row.get('photo_sha256') != sha:
            raise ValueError('Wynik wskazuje inną fotografię niż zamrożony plan.')
        row['scene_tags'] = data['tags_by_sha256'].get(sha, [])
        row['scene_classification_status'] = data['classification_by_sha256'].get(sha, UNCLASSIFIED)
    report['scene_groups'] = groups(report, manifest)
    return report


def groups(report, manifest):
    """Slice already scored native rows; reuse native aggregators unchanged."""
    from .final180_mobile import summarize
    from .final180_display import summarize_display
    data = report['scene_classification']
    specs = [('ALL', 'Wszystkie', (), 'ALL')]
    specs += [('TAG:' + t, t, (t,), 'ALL') for t in data['tag_catalog']]
    specs += [(UNCLASSIFIED, 'Brak klasyfikacji', (), UNCLASSIFIED),
              ('REVIEWED_EMPTY', 'Bez wyróżnionych cech', (), 'REVIEWED_EMPTY')]
    result = []
    for key, name, tags, state in specs:
        rows = [r for r in report['rows'] if matches(data, r['photo_sha256'], tags, state=state)]
        ids = {r['exposure_id'] for r in rows}
        sub = dict(manifest, exposures=[e for e in manifest['exposures'] if e['exposure_id'] in ids])
        frames = [f for f in report['frames'] if f.get('exposure_id') in ids]
        summary = summarize(rows, frames, sub)
        full = summary['system_full_read']
        complete_gt = all(r.get('gt_status', 'GT_COMPLETE') == 'GT_COMPLETE' for r in rows)
        if not complete_gt:
            full.update(denominator=None, uncovered=None, rate=None)
        if not rows or any(r['status'] not in ('MEASURED', 'SYSTEM_FAILURE') for r in rows):
            full['rate'] = None
        if not any(r['status'] in ('MEASURED', 'SYSTEM_FAILURE') for r in rows):
            for k in ('correct', 'wrong', 'missing', 'unknown'):
                full[k] = None
        display_rows = [r for r in report.get('display_evidence', {}).get('rows', []) if r['exposure_id'] in ids]
        display = summarize_display(display_rows, planned_exposures=len(rows))
        if not complete_gt:
            display.update(readable_gt=None, exact_rate=None)
        det = summary['detection']
        result.append(dict(group_id=key, feature=name, scope='PHOTOGRAPH_OVERLAPPING_GROUPS_NOT_OBJECT_LABELS',
            photographs=len({r['photo_sha256'] for r in rows}), exposures=len(rows),
            gt_complete_exposures=sum(r.get('gt_status', 'GT_COMPLETE') == 'GT_COMPLETE' for r in rows),
            unassessable_exposures=sum(r['status'] == 'N/A' for r in rows),
            tp=det['tp'], fp=det['fp'], fn=det['fn'], detection_exposures=det['n_exposures'],
            precision=det['precision'], recall=det['recall'],
            full_read_correct=full['correct'], full_read_gt=full['denominator'], full_read_covered=full['covered_denominator'],
            full_read_rate=full['rate'], wrong_reads=full['wrong'], no_reads=full['missing'], unknown_reads=full['unknown'],
            conditional_mz_correct=summary['conditional_mz']['correct'], conditional_mz_n=summary['conditional_mz']['denominator'],
            display_evaluable=display['measured_exposures'], display_unknown=display['unknown_exposures'],
            display_gt=sum(p['text_state']=='FULL_TEXT' for r in rows for p in r['plates']) if complete_gt else None,
            display_correct=display['correct'], display_wrong=display['wrong'], display_no_read=display['no_read'],
            terminal_time_n=display['terminal_read_latency_ms']['n'], terminal_time_p50_ms=display['terminal_read_latency_ms']['p50'],
            terminal_time_p95_ms=display['terminal_read_latency_ms']['p95'],
            consensus_time_n=display['confirmed_consensus_latency_ms']['n'], consensus_time_p50_ms=display['confirmed_consensus_latency_ms']['p50']))
    return result


def report_lines(rows):
    shown = lambda v: 'N/A' if v is None else str(round(v, 4) if isinstance(v, float) else v)
    lines = ['', 'Cechy fotografii — grupy nakładają się; nie sumować ich liczebności.',
        'Etykiety dotyczą sceny, a nie każdej tablicy. FIRST i scorer pozostają bez zmian.',
        'Czas: rzeczywisty zapis renderu Androida, ms. n obejmuje tylko odczyty z dowodem czasu; brak odczytu nie ma czasu 0.',
        'Pełne mianowniki, braki, TP/FP/FN oraz czasy: scene_groups.csv.', '',
        '| Cecha sceny | Zdjęcia / ekspozycje | Poprawne / pełne GT / pokryte GT | Skuteczność | Brak odczytu / N/A ekspozycji | Czas p50 ms / n |',
        '|---|---|---|---|---|---|']
    for r in rows:
        lines.append('| ' + ' | '.join([r['feature'].replace('|', '/'), f"{r['photographs']} / {r['exposures']}",
            ' / '.join(shown(r[k]) for k in ('full_read_correct', 'full_read_gt', 'full_read_covered')),
            shown(r['full_read_rate']), f"{shown(r['no_reads'])} / {r['unassessable_exposures']}",
            f"{shown(r['terminal_time_p50_ms'])} / {r['terminal_time_n']}"]) + ' |')
    return lines
