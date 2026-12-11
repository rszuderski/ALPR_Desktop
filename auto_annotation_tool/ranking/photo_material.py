"""Versioned photograph materials; native PhotoReference remains the GT store.

Material selection never creates GT or mobile observations. Presentation plans
and imported references are explicit copies, with source identities retained.
"""
from copy import copy, deepcopy
from pathlib import Path
import json
import os
import uuid

from PIL import Image, ImageOps
from . import photo_reference as photo
from . import final180_reference as presentation
from ..gt_pack import _atomic_write_json

SCHEMA = 'alpr.photo_material.v1'
BINDING_SCHEMA = 'alpr.photo_material_binding.v1'
IDENTITY_FIELDS = ('source_file_sha256', 'width', 'height', 'exif_orientation', 'coordinate_space')


def storage_root():
    explicit = os.environ.get('ALPR_MATERIALS_DIR', '').strip()
    from alpr_runtime import user_data_root
    return Path(explicit).expanduser().absolute() if explicit else user_data_root() / 'materials'


class DirectoryMaterial(photo.Material):
    """The existing read-only image adapter over an explicit directory snapshot."""
    readonly = False
    annotation_protocol = photo.PROTOCOL
    predictions_exposed = False

    def __init__(self, directory, *, source=None, progress=None):
        self.directory = Path(directory).resolve(strict=True)
        self.sort_path = self.directory / 'material.json'
        self.tv_path = self.sort_path
        self.data = photo.read_json(self.sort_path)
        if self.data.get('schema') != SCHEMA:
            raise ValueError('Nieobsługiwany manifest materiału.')
        identity = {k: self.data[k] for k in ('schema', 'recursive', 'images', 'order', 'presentation')}
        if self.data.get('material_id') != 'material-' + presentation.fingerprint(identity):
            raise ValueError('Niezgodna suma manifestu materiału.')
        self.material_id = self.data['material_id']
        location = source if source is not None else photo.read_json(self.directory / 'location.json')['source_root']
        self.root = Path(location).resolve(strict=True)
        self.images = deepcopy(self.data['images'])
        self.order = list(self.data['order'])
        if not self.order or len(set(self.order)) != len(self.order) or set(self.order) != set(self.images):
            raise ValueError('Nieprawidłowa lista fotografii materiału.')
        self.independence = dict(status='NOT_VERIFIED', scope='SHA_IDENTIFICATION_NOT_VISUAL_TRAINING_DISJOINTNESS')
        self.proof = {str(self.sort_path): dict(sha256=photo.digest(self.sort_path), stamp=photo.stamp(self.sort_path))}
        self._verified = {}
        for number,key in enumerate(self.order,1):
            row = self.images[key]
            relative = Path(row['relative_path'])
            if relative.is_absolute() or '..' in relative.parts or ':' in str(relative) or '\\' in row['relative_path']:
                raise ValueError('Nieprawidłowa ścieżka fotografii.')
            self.verify(key)
            if progress and (number%10==0 or number==len(self.order)):progress(number,len(self.order))

    @property
    def default_output(self):
        return self.directory / 'reference.json'

    @classmethod
    def select(cls, source, *, recursive=False, store=None, remember_recent=True, paths=None, header_only=False):
        if not str(source).strip():
            raise ValueError('Wybierz katalog fotografii.')
        from . import scene_classification
        linked=scene_classification.material_directory(source)
        if linked is not None and paths is None:
            return cls(linked)
        root = Path(source).resolve(strict=True)
        if not root.is_dir() or root.is_symlink() or root.is_junction():
            raise ValueError('Wybierz zwykły katalog fotografii.')
        store = Path(store or storage_root()).resolve()
        if store.is_relative_to(root):
            raise ValueError('Wybierz katalog zdjęć poza katalogiem danych aplikacji.')
        images = {}
        scene_labels = None
        for path in (presentation.files(root, recursive=recursive) if paths is None else paths):
            path=Path(path).resolve(strict=True)
            if not path.is_relative_to(root):raise ValueError('Fotografia spoza zatwierdzonego katalogu.')
            before = photo.stamp(path)
            sha = photo.digest(path)
            relative = path.relative_to(root).as_posix()
            key = 'img-sha256-' + sha + '-' + presentation.fingerprint(relative)[:12]
            with Image.open(path) as original:
                raw = list(original.size)
                orientation = int(original.getexif().get(274, 1))
                if header_only:
                    width,height=raw[::-1] if orientation in (5,6,7,8) else raw
                else:
                    image = ImageOps.exif_transpose(original)
                    image.load()
                    width, height = image.size
            if photo.stamp(path) != before:
                raise ValueError('Fotografia zmieniła się podczas odczytu: ' + relative)
            images[key] = dict(image_id=key, relative_path=relative, aliases=[relative],
                source_file_sha256=sha, size_bytes=before[0], width=width, height=height,
                raw_size=raw, exif_orientation=orientation, coordinate_space='exif_transposed_source_pixels')
        if not images:
            raise ValueError('Katalog nie zawiera obsługiwanych fotografii. Sprawdź opcję podkatalogów.')
        data = dict(schema=SCHEMA, recursive=bool(recursive), images=images, order=list(images),
            presentation=dict(scale='FIT', orientation='EXIF_TRANSPOSE', coordinates='exif_transposed_source_pixels'))
        if header_only:data['presentation']['raster_validation']='on_preview_classification_only'
        # Reuse the native Sortownia manifest beside its exported photos. This
        # pins presentation geometry, not GT or claims of training independence.
        candidates=[root/'sorting_manifest.json']
        if root.name=='fotografie':candidates.append(root.parent/'sorting_manifest.json')
        for path in candidates:
            if not path.is_file():continue
            raw=path.read_bytes();saved=json.loads(raw.decode('utf-8-sig'))
            if not saved.get('presentation_profile'):continue  # historical material
            from . import presentation_profile
            if saved.get('schema')!='alpr.eval_sorting_manifest.v2' or saved.get('copy_status')!='completed':
                raise ValueError('Zbiór Sortowni nie został zatwierdzony. Dokończ jego zapis w Sortowni.')
            if saved['presentation_profile']!=presentation_profile.descriptor():
                raise ValueError('Nieobsługiwany lub zmieniony profil prezentacji Sortowni.')
            if set(saved.get('selected_image_sha256',[]))!={v['source_file_sha256'] for v in images.values()}:
                raise ValueError('Fotografie nie odpowiadają zatwierdzonemu zbiorowi Sortowni (SHA).')
            if path.read_bytes()!=raw:raise ValueError('Manifest Sortowni zmienił się podczas odczytu.')
            import hashlib
            if saved.get('tag_scope')=='photograph':
                from . import scene_classification
                scene_labels=scene_classification.from_sorter(path,{v['source_file_sha256'] for v in images.values()})
            data['presentation'].update(profile=saved['presentation_profile'],sorter_manifest_sha256=hashlib.sha256(raw).hexdigest())
            if saved.get('station_geometry'):
                from . import station_geometry
                bound=saved['station_geometry'];profile=station_geometry.load(bound['path'])
                if profile['sha256']!=bound['sha256']:raise ValueError('Profil stanowiska zmienił się od zatwierdzenia zbioru.')
                data['presentation']['station_geometry']=deepcopy(bound)
            break
        data['material_id'] = 'material-' + presentation.fingerprint(data)
        directory = store / data['material_id']
        directory.mkdir(parents=True, exist_ok=True)
        manifest = directory / 'material.json'
        if manifest.exists():
            if photo.read_json(manifest) != data:
                raise ValueError('Istniejący manifest materiału jest niezgodny; nie został nadpisany.')
        else:
            _atomic_write_json(manifest, data)
        material = cls(directory, source=root)
        if scene_labels is None:
            from . import scene_classification
            for label_path in (root/scene_classification.FILENAME,root.parent/scene_classification.FILENAME):
                if not label_path.is_file():continue
                incoming=scene_classification.read(label_path)
                hashes=scene_classification.population(material)
                if not hashes<=set(incoming['population_sha256']):
                    raise ValueError('Zapis cech nie obejmuje fotografii materiału (SHA).')
                scene_labels=deepcopy(incoming);scene_labels['population_sha256']=sorted(hashes)
                for field in ('tags_by_sha256','classification_by_sha256'):
                    scene_labels[field]={s:v for s,v in incoming[field].items() if s in hashes}
                break
        if scene_labels is not None:
            from . import scene_classification
            label_store=scene_classification.Store(material)
            if not label_store.path.exists():label_store.save(scene_labels)
        _atomic_write_json(directory / 'location.json', dict(source_root=str(root)))
        if remember_recent:
            _atomic_write_json(store / 'recent.json', dict(material_id=material.material_id, directory=str(directory)))
        return material

    def reference(self, *, create=False):
        material = copy(self)
        if self.default_output.exists():
            data = photo.read_json(self.default_output)
            # Provenance comes from persisted evidence, never a UI label.
            material.annotation_protocol = data['annotation_protocol']
            material.predictions_exposed = data['predictions_exposed']
        elif not create:
            return None
        ref = photo.PhotoReference(material)
        if create and not ref.path.exists():
            changed = deepcopy(ref.data)
            changed['material_binding'] = self.binding()
            ref._save(changed, self.order[0], 'START_REFERENCE_SESSION')
        return ref

    def binding(self):
        return dict(schema=BINDING_SCHEMA, material_id=self.material_id,
            manifest_sha256=photo.digest(self.sort_path), manifest=deepcopy(self.data))

    def annotation_context(self):
        path = self.directory / 'prediction_exposure.json'
        if not path.exists():
            return dict(predictions_exposed=False)
        data = photo.read_json(path)
        if data.get('material_id') != self.material_id or data.get('predictions_exposed') is not True:
            raise ValueError('Niezgodny zapis pochodzenia oznaczeń materiału.')
        return data

    def reference_status(self):
        try:
            for key in self.order:
                self.verify(key)
            ref = self.reference()
            if ref is None:
                return dict(state='none', label='brak', complete=0, total=len(self.order))
            ready = sum(photo.complete(ref.state(key)) for key in self.order)
            return dict(state='complete' if ready == len(self.order) else 'partial',
                label='gotowe' if ready == len(self.order) else 'w opracowaniu', complete=ready,
                total=len(self.order), reference_id=ref.data['reference_id'], revision=ref.data['revision'],
                predictions_exposed=ref.predictions_exposed)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return dict(state='invalid', label='niezgodne', complete=0, total=len(self.order), error=str(exc))


def recent_material(*, store=None):
    root = Path(store or storage_root())
    pointer = root / 'recent.json'
    if not pointer.is_file():
        return None
    data = photo.read_json(pointer)
    directory = root / data['material_id']
    if directory.parent.resolve() != root.resolve():
        raise ValueError('Nieprawidłowy identyfikator zapisanej sesji.')
    return DirectoryMaterial(directory)


def note_predictions_exposed(material, *, result_path):
    """Persist actual viewing of a source-bound model report; never erase it."""
    result_path = Path(result_path).resolve(strict=True)
    artifact = result_path / 'evaluation.json' if result_path.is_dir() else result_path
    _atomic_write_json(material.directory/'prediction_exposure.json', dict(
        schema='alpr.photo_prediction_exposure.v1', material_id=material.material_id,
        predictions_exposed=True, result_path=str(Path(result_path).resolve()),
        result_sha256=photo.digest(artifact), at=presentation.utc()))


def _read_reference(path):
    path = Path(path).resolve(strict=True)
    before = photo.digest(path)
    data = photo.read_json(path)
    if data.get('schema') not in (photo.SCHEMA, photo.SCHEMA_V2, photo.SCHEMA_V3):
        raise ValueError('Wybierz plik danych referencyjnych PhotoReference.')
    if type(data.get('predictions_exposed')) is not bool or not data.get('annotation_protocol'):
        raise ValueError('Referencja nie ma wiarygodnie zapisanego pochodzenia.')
    if data['annotation_protocol'] not in (photo.PROTOCOL, photo.ASSISTED_PROTOCOL, presentation.REFERENCE_PROTOCOL):
        raise ValueError('Nieobsługiwany protokół pochodzenia referencji.')
    # Reuse native validation on the imported document, without fabricating a
    # filesystem source or claiming independent verification of its old manifests.
    from types import SimpleNamespace
    validator = object.__new__(photo.PhotoReference)
    validator.annotation_protocol = data['annotation_protocol']
    validator.predictions_exposed = data['predictions_exposed']
    validator.material = SimpleNamespace(images=data['images'], independence=data['dataset_independence'],
        proof={name:dict(sha256=sha) for name, sha in data['source_manifests'].items()})
    validator._validate(data)
    if photo.digest(path) != before:
        raise ValueError('Referencja zmieniła się podczas odczytu.')
    return data, before


def reference_compatibility(material, path):
    data, sha = _read_reference(path)
    mapping = {}
    differences = []
    source_images = data['images']
    used = set()
    for key in material.order:
        row = material.images[key]
        matches = [old for old, item in source_images.items()
            if item.get('source_file_sha256') == row['source_file_sha256']]
        if len(matches) != 1:
            same_name=any(item.get('source_relative_path',item.get('relative_path'))==row['relative_path'] for item in source_images.values())
            differences.append(dict(kind='IMAGE_IDENTITY_OR_GEOMETRY_CONFLICT' if not matches and same_name else 'NEW_OR_AMBIGUOUS_IMAGE', path=row['relative_path']))
            continue
        old = matches[0]
        fields = [f for f in IDENTITY_FIELDS if source_images[old].get(f) != row.get(f)]
        if fields:
            differences.append(dict(kind='IMAGE_IDENTITY_OR_GEOMETRY_CONFLICT', path=row['relative_path'], fields=fields))
            continue
        material.verify(key)
        mapping[old] = key
        used.add(old)
    for old, row in source_images.items():
        if old not in used:
            differences.append(dict(kind='REFERENCE_IMAGE_NOT_MATCHED', path=row.get('source_relative_path', row['relative_path'])))
    return dict(schema='alpr.photo_reference_compatibility.v1', source_sha256=sha,
        material_id=material.material_id, mapping=mapping, differences=differences,
        compatible=not differences, predictions_exposed=data['predictions_exposed'])


def import_reference(material, path, *, accept_partial=False, expected_sha=None):
    report = reference_compatibility(material, path)
    if expected_sha is not None and report['source_sha256'] != expected_sha:
        raise ValueError('Plik GT zmienił się po porównaniu. Porównaj ponownie.')
    if report['differences'] and not accept_partial:
        raise ValueError('GT niezgodne: najpierw przejrzyj listę różnic i wybierz zgodny podzbiór.')
    if not report['mapping']:
        raise ValueError('Brak fotografii o zgodnej tożsamości i geometrii. Nie podłączono GT.')
    data, sha = _read_reference(path)
    if sha != report['source_sha256']:
        raise ValueError('Plik GT zmienił się po porównaniu.')
    previous = material.reference()
    exposed = bool(data['predictions_exposed'] or (previous is not None and previous.predictions_exposed))
    adapted = copy(material)
    adapted.annotation_protocol = data['annotation_protocol']
    adapted.predictions_exposed = exposed
    ref = object.__new__(photo.PhotoReference)
    ref.material = adapted
    ref.annotation_protocol = adapted.annotation_protocol
    ref.predictions_exposed = exposed
    ref.path = material.default_output
    ref._disk_sha = photo.digest(ref.path) if ref.path.exists() else None
    result = deepcopy(data)
    result.update(reference_id=str(uuid.uuid4()), revision=0, annotation_protocol=adapted.annotation_protocol,
        predictions_exposed=exposed, dataset_independence=adapted.independence,
        source_manifests={Path(p).name:v['sha256'] for p,v in adapted.proof.items()},
        images=deepcopy(adapted.images), reviews={}, events=[], last_image_id=adapted.order[0],
        material_binding=material.binding(), imported_from=dict(reference_id=data['reference_id'],
            revision=data['revision'], sha256=sha, annotation_protocol=data['annotation_protocol'],
            predictions_exposed=data['predictions_exposed'], source_manifests=data['source_manifests']),
        import_comparison=report)
    for old, key in report['mapping'].items():
        if old in data['reviews']:
            result['reviews'][key] = deepcopy(data['reviews'][old])
        if old == data['last_image_id']:
            result['last_image_id'] = key
    ref._validate(result)
    ref.data = deepcopy(result)
    if previous is not None:
        history = material.directory / 'reference_history'
        history.mkdir(exist_ok=True)
        backup = history / (ref._disk_sha + '.json')
        if not backup.exists():
            with backup.open('xb') as stream:
                stream.write(ref.path.read_bytes())
    ref._save(result, result['last_image_id'], 'IMPORT_REFERENCE_COPY')
    return ref, report


def export_reference(material, target):
    ref = material.reference()
    if ref is None:
        raise ValueError('Najpierw rozpocznij oznaczanie fotografii.')
    target = Path(target).resolve()
    if target.is_relative_to(material.root) or target.is_relative_to(material.directory):
        raise ValueError('Eksport zapisz poza materiałem i wewnętrzną sesją GT.')
    payload = ref.path.read_bytes()
    with target.open('xb') as stream:
        stream.write(payload)
    return photo.digest(target)


def reference_for_presentation(material, prepared):
    """Copy verified source GT into the existing frozen-image coordinate contract."""
    source = material.reference()
    if source is None:
        return None
    prepared = Path(prepared).resolve()
    doc, frozen, _ = presentation.load(prepared, strict_reference=False)
    if doc.get('material_binding', {}).get('material_id') != material.material_id:
        raise ValueError('Pokaz nie jest powiązany z tym materiałem.')
    if set(frozen.images) != set(material.images):
        raise ValueError('Zestaw pokazu ma inne fotografie.')
    for key in material.order:
        material.verify(key)
        if any(frozen.images[key].get(f) != material.images[key].get(f) for f in IDENTITY_FIELDS):
            raise ValueError('Geometria fotografii w pokazie nie odpowiada GT.')
    adapted = copy(frozen)
    adapted.predictions_exposed = source.predictions_exposed
    adapted.annotation_protocol = source.annotation_protocol
    data = deepcopy(source.data)
    data.update(images=deepcopy(frozen.images),
        source_manifests={Path(p).name:v['sha256'] for p,v in frozen.proof.items()},
        dataset_independence=frozen.independence,
        presentation_binding=dict(schema=BINDING_SCHEMA, material_id=material.material_id,
            manifest_sha256=photo.digest(prepared/'manifest.json'), source_reference_sha256=photo.digest(source.path),
            source_reference_id=source.data['reference_id'], source_revision=source.data['revision'],
            geometry='IDENTICAL_EXIF_TRANSPOSED_SOURCE_PIXELS_NO_CAMERA_PROJECTION'))
    folder = material.directory / 'presentation_references'
    folder.mkdir(exist_ok=True)
    target = folder / (presentation.fingerprint(data) + '.json')
    validator = object.__new__(photo.PhotoReference)
    validator.material = adapted
    validator.annotation_protocol = adapted.annotation_protocol
    validator.predictions_exposed = adapted.predictions_exposed
    validator._validate(data)
    if target.exists():
        if photo.read_json(target) != data:
            raise ValueError('Zapis powiązania GT został zmieniony.')
    else:
        _atomic_write_json(target, data)
    return target


def prepare_presentation(material, *, screen, dwell_seconds, root=None, layout_version=None,ordinary=False,skip_countdown=False):
    if skip_countdown and not ordinary:raise ValueError('Odliczanie badania pozostaje zgodne z protokołem.')
    from . import scene_classification
    labels=scene_classification.Store(material)
    gt_before=photo.digest(material.default_output) if material.default_output.exists() else None
    study=None if ordinary else material.data.get('presentation',{}).get('study')
    if study=='FINAL500':
        problems=final500_readiness(material)
        if problems:raise ValueError('FINAL500 nie jest gotowy do zamrożenia: '+ '; '.join(problems))
    expected=material.data.get('presentation',{}).get('profile')
    if expected and not ordinary:
        from . import final180_markers as markers, presentation_profile
        actual=presentation_profile.descriptor(markers.versioned_layout(*screen,version=layout_version or markers.F3_LAYOUT))
        if actual!=expected:
            raise ValueError('Wybrany ekran lub układ nie odpowiada podglądowi Sortowni. Wybierz TV 1920 × 1080 i układ F3; nie zmieniono fotografii ani GT.')
    from . import final180_markers as markers
    for key in material.order:
        material.verify(key)
    prepared = presentation.freeze_photographs(material.root, root or material.directory/'presentations',
        screen=screen, dwell_seconds=dwell_seconds, layout_version=layout_version or markers.F3_LAYOUT, source_material=material,
        configuration={'station_geometry':deepcopy(material.data['presentation']['station_geometry'])} if material.data['presentation'].get('station_geometry') else None)
    doc = photo.read_json(prepared/'manifest.json')
    doc['material_binding'] = material.binding()
    _atomic_write_json(prepared/scene_classification.FILENAME,labels.data)
    doc['scene_classification']=dict(path=scene_classification.FILENAME,sha256=photo.digest(prepared/scene_classification.FILENAME),tag_scope='photograph')
    station_binding=material.data['presentation'].get('station_geometry')
    if station_binding and not ordinary:
        from . import station_geometry
        snapshot=station_geometry.load(station_binding['path'])
        if snapshot['sha256']!=station_binding['sha256']:raise ValueError('Stanowisko zmieniło się podczas przygotowania. Nie uruchomiono pokazu.')
        _atomic_write_json(prepared/'station_geometry.json',snapshot)
        doc['station_snapshot']=dict(path='station_geometry.json',sha256=photo.digest(prepared/'station_geometry.json'),
            profile_sha256=snapshot['sha256'],purpose='FORECAST_ONLY_NEVER_SUBSTITUTES_SAME_FRAME_CALIBRATION')
    if ordinary:
        doc['presentation_scope']='ORDINARY_DISPLAY_NOT_RESEARCH_QUALIFIED'
        doc['station_observation']=dict(binding=deepcopy(station_binding),qualification='NOT_CLAIMED')
        if skip_countdown:doc['countdown_seconds']=0
    # FINAL500 binds GT before any experimental exposure. Historical plans keep
    # their native explicit-reference path and are never rewritten.
    if study=='FINAL500':
        source=material.reference()
        frozen_data=photo.read_json(prepared/'material.json')
        frozen_data.update(annotation_protocol=source.annotation_protocol,predictions_exposed=source.predictions_exposed)
        _atomic_write_json(prepared/'material.json',frozen_data)
        frozen=presentation.FrozenMaterial(prepared)
        data=deepcopy(source.data)
        data.update(images=deepcopy(frozen.images),source_manifests={Path(p).name:v['sha256'] for p,v in frozen.proof.items()},dataset_independence=frozen.independence)
        data.pop('presentation_binding',None)
        _atomic_write_json(prepared/'reference.json',data)
        doc.update(material_sha256=photo.digest(prepared/'material.json'),reference_sha256=photo.digest(prepared/'reference.json'),reference_mode='complete')
        doc.pop('reference_binding',None)
        coverage=presentation.bind_reference_metadata(doc,prepared)
        if coverage['mode']!='complete':raise ValueError('FINAL500: GT nie jest kompletne; pokaz nie został zatwierdzony.')
        for e in doc['exposures']:
            e['source_role']='NEGATIVE' if source.state(e['image_id'])['presence']=='NO_PLATES' else 'POSITIVE'
        doc['study_freeze']=dict(schema='alpr.final500.freeze.v1',photographs=len(material.order),
            scene_classification_sha256=doc['scene_classification']['sha256'],reference_sha256=doc['reference_sha256'],
            material_sha256=doc['material_sha256'],station_sha256=doc['station_snapshot']['sha256'])
    if scene_classification.Store(material).data!=labels.data:
        raise ValueError('Cechy zmieniły się podczas przygotowania. Przygotuj pokaz ponownie.')
    if study=='FINAL500' and photo.digest(material.default_output)!=gt_before:
        raise ValueError('GT zmieniło się podczas zamrażania. Przygotuj pokaz ponownie.')
    presentation._write_plan(prepared, doc)
    # A reference is bound explicitly by its immutable snapshot. Frozen runs can
    # later use a new snapshot without changing the original plan or Android data.
    state = material.reference_status()
    bound = None if study=='FINAL500' else reference_for_presentation(material, prepared) if state['state'] != 'invalid' else None
    _atomic_write_json(material.directory/'last_presentation.json', dict(prepared_path=str(prepared),
        manifest_sha256=photo.digest(prepared/'manifest.json'), reference_path=str(bound) if bound else None,
        reference_status=state))
    return prepared, bound


def _cohort_composition(cohorts, composition):
    composition=dict(composition or {})
    if not composition or set(cohorts)!=set(composition) or any(type(n) is not int or n<=0 for n in composition.values()) or sum(composition.values())!=500:
        raise ValueError('Kompozycja FINAL500 musi jawnie określać dodatnie liczebności wszystkich kohort, łącznie 500.')
    return composition


def final500_readiness(material, *, purpose='mobile'):
    from . import scene_classification,station_geometry
    labels=scene_classification.Store(material).data
    hashes=scene_classification.population(material)
    problems=[]
    if len(material.order)!=500 or len(hashes)!=500:problems.append(f'fotografie {len(hashes)}/500')
    saved=material.data['presentation'];cohorts=saved.get('cohorts',{})
    if saved.get('raster_validation')=='on_preview_classification_only':
        problems.append('materiał klasyfikacyjny wymaga pełnej kontroli rastrów przed oceną')
    # Old saved materials keep their original contract; new compositions are data.
    composition=saved.get('cohort_sizes') or dict(existing_gt=132,new=368)
    try:
        _cohort_composition(cohorts,composition)
        seen=set()
        for name,expected in composition.items():
            population=set(cohorts[name])
            if len(cohorts[name])!=expected or len(population)!=expected:problems.append(f'kohorta {name}: {len(population)}/{expected}')
            if seen&population:problems.append('kohorty mają wspólne fotografie SHA')
            seen.update(population)
        if seen!=hashes:problems.append('kohorty nie odpowiadają populacji SHA')
    except ValueError as exc:problems.append(str(exc))
    reviewed=sum(labels['classification_by_sha256'].get(s)==scene_classification.REVIEWED for s in hashes)
    if reviewed!=len(hashes):problems.append(f'klasyfikacja {reviewed}/{len(hashes)}')
    status=material.reference_status()
    if status['state']!='complete':problems.append(f"GT {status['complete']}/{status['total']}")
    if purpose not in ('desktop','mobile'):raise ValueError('Nieznany rodzaj odbioru FINAL500.')
    if purpose=='mobile':
        bound=saved.get('station_geometry')
        try:
            if not bound:raise ValueError('brak profilu stanowiska')
            profile=station_geometry.bound_profile(bound)
            if profile.get('status')!='VERIFIED':raise ValueError('stanowisko nie jest zweryfikowane')
        except (ValueError,OSError,KeyError) as exc:problems.append(str(exc))
    return problems


def sorter_export(path, *, store=None):
    """Read the explicit approved export list; never scan the candidate pool."""
    path=Path(path).resolve(strict=True);data=photo.read_json(path)
    if data.get('schema')!='alpr.eval_sorting_manifest.v2' or data.get('copy_status')!='completed':
        raise ValueError('Najpierw zakończ zapis zbioru w Sortowni.')
    selected=set(data.get('selected_image_sha256',[]));by_sha={}
    root=path.parent/'fotografie'
    for row in data.get('records',[]):
        sha=row.get('candidate_sha256')
        if sha not in selected:continue
        output=Path(row.get('output_path') or '')
        if not output.is_absolute():output=path.parent/output
        if not output.is_file() or not output.resolve().is_relative_to(root.resolve()):
            raise ValueError('Brak zatwierdzonej kopii fotografii: '+str(output))
        if photo.digest(output)!=sha:raise ValueError('SHA wyeksportowanej fotografii jest niezgodny.')
        if sha in by_sha:raise ValueError('Powtórzona fotografia w eksporcie Sortowni.')
        by_sha[sha]=output
    if set(by_sha)!=selected or not selected:raise ValueError('Eksport Sortowni nie jest kompletny.')
    material=DirectoryMaterial.select(root,store=store,remember_recent=False,paths=list(by_sha.values()))
    native=data.get('native_reference')
    if native:
        import_reference(material,native['path'],accept_partial=True,expected_sha=native['sha256'])
    return material


def assemble_material(parts, *, store, catalog, station, existing_shas, study='FINAL500', cohorts=None, composition=None):
    """Copy explicit native material subsets, preserving their exact GT states.

    parts: (native material, native PhotoReference or None, SHA subset).
    No dataset discovery, inference or new GT decisions.
    """
    import shutil
    from . import scene_classification
    rows={};reviews={};qualifications={};source_refs=[]
    labels=scene_classification.empty([],catalog)
    exposed=False;protocols=set();schema=photo.SCHEMA_V3
    for source,ref,subset in parts:
        subset=set(subset)
        by_sha={}
        for key in source.order:
            sha=source.images[key]['source_file_sha256']
            if sha in subset:
                if sha in by_sha:raise ValueError('Niejednoznaczny SHA w części zbioru.')
                by_sha[sha]=key
        if set(by_sha)!=subset:raise ValueError('Brak fotografii z zatwierdzonej listy SHA.')
        if set(rows)&subset:raise ValueError('Części zbioru zawierają wspólne fotografie (SHA).')
        src_labels=scene_classification.Store(source).data if isinstance(source,DirectoryMaterial) else scene_classification.empty(subset,catalog)
        if src_labels['tag_catalog'] and src_labels['tag_catalog']!=list(catalog):
            raise ValueError('Części mają różne katalogi cech; ujednolić je przed połączeniem.')
        coverage={}
        if ref:
            exposed=exposed or ref.predictions_exposed;protocols.add(ref.annotation_protocol)
            source_refs.append(dict(path=str(ref.path),sha256=photo.digest(ref.path)))
            if isinstance(source,presentation.FrozenMaterial):
                pre=presentation.reference_preflight(source.directory)
                coverage={r['photo_sha256']:r for r in pre['coverage']}
            for sha,key in by_sha.items():
                if key in ref.data['reviews']:reviews[sha]=deepcopy(ref.data['reviews'][key])
                if coverage.get(sha,{}).get('status')=='GT_COMPLETE':
                    qualifications[sha]=dict(status='GT_COMPLETE',state_sha256=presentation.fingerprint(ref.state(key)),
                        source_reference_sha256=photo.digest(ref.path),source_manifest_sha256=photo.digest(source.directory/'manifest.json'))
                elif sha in ref.data.get('prior_native_qualification',{}):
                    qualifications[sha]=deepcopy(ref.data['prior_native_qualification'][sha])
        else:
            protocols.add(photo.PROTOCOL)  # future manual GT; never claim it is saved XML
        for sha,key in by_sha.items():
            rows[sha]=(source,key)
            labels['tags_by_sha256'][sha]=src_labels['tags_by_sha256'].get(sha,[])
            labels['classification_by_sha256'][sha]=src_labels['classification_by_sha256'].get(sha,scene_classification.UNCLASSIFIED)
            group=src_labels.get('groups_by_sha256',{}).get(sha)
            if group:labels.setdefault('groups_by_sha256',{})[sha]=deepcopy(group)
            origin=src_labels.get('material_origin_by_sha256',{}).get(sha)
            if origin:labels.setdefault('material_origin_by_sha256',{})[sha]=origin
        labels['sources'].extend(src_labels.get('sources',[]))
    if not rows:raise ValueError('Brak fotografii do połączenia.')
    existing=set(existing_shas)
    if not existing<=set(rows):raise ValueError('Brak części ze wcześniejszym GT.')
    if cohorts is not None:
        cohorts={name:sorted(set(hashes)) for name,hashes in cohorts.items()}
        _cohort_composition(cohorts,composition)
        combined=set();group_owners={}
        for name,hashes in cohorts.items():
            if len(hashes)!=composition[name] or combined&set(hashes):raise ValueError('Nieprawidłowa liczebność lub wspólne SHA kohort.')
            combined.update(hashes)
            for h in hashes:
                for kind,value in labels.get('groups_by_sha256',{}).get(h,{}).items():
                    key=kind+':'+value
                    if group_owners.setdefault(key,name)!=name:raise ValueError('Grupa źródłowa przekracza granice kohort.')
        if combined!=set(rows):raise ValueError('Kohorty nie obejmują całego materiału.')
    store=Path(store);store.mkdir(parents=True,exist_ok=True)
    # Independent bytes in a new workspace; all originals stay untouched.
    root=store/('photos_'+uuid.uuid4().hex);root.mkdir()
    images={}
    for sha,(source,old) in sorted(rows.items()):
        original=source.verify(old);relative=sha+original.suffix.lower();target=root/relative
        shutil.copyfile(original,target)
        if photo.digest(target)!=sha or photo.digest(original)!=sha:raise ValueError('Fotografia zmieniła się podczas kopiowania.')
        key='img-sha256-'+sha+'-'+presentation.fingerprint(relative)[:12]
        row=deepcopy(source.images[old]);row.update(image_id=key,relative_path=relative,aliases=[source.images[old].get('source_relative_path',source.images[old]['relative_path'])])
        row.pop('source_relative_path',None);images[key]=row
    data=dict(schema=SCHEMA,recursive=False,images=images,order=list(images),presentation=dict(
        scale='FIT',orientation='EXIF_TRANSPOSE',coordinates='exif_transposed_source_pixels',study=study,
        profile=__import__(__package__+'.presentation_profile',fromlist=['descriptor']).descriptor(),
        station_geometry=deepcopy(station),cohorts=cohorts or dict(existing_gt=sorted(existing),new=sorted(set(rows)-existing))))
    if composition is not None:data['presentation']['cohort_sizes']=dict(composition)
    data['material_id']='material-'+presentation.fingerprint(data)
    directory=store/data['material_id'];directory.mkdir(exist_ok=False)
    _atomic_write_json(directory/'material.json',data);_atomic_write_json(directory/'location.json',dict(source_root=str(root)))
    material=DirectoryMaterial(directory)
    labels['population_sha256']=sorted(rows);scene_classification.Store(material).save(labels)
    adapted=copy(material);adapted.predictions_exposed=exposed
    adapted.annotation_protocol=next(iter(protocols)) if len(protocols)==1 else photo.ASSISTED_PROTOCOL if exposed else photo.PROTOCOL
    ref=photo.PhotoReference(adapted);result=deepcopy(ref.data);result['schema']=schema
    result.update(material_binding=material.binding(),imported_references=source_refs,prior_native_qualification=qualifications)
    result['reviews']={key:reviews[r['source_file_sha256']] for key,r in images.items() if r['source_file_sha256'] in reviews}
    ref._save(result,material.order[0],'COPY_EXISTING_GT_BY_SOURCE_SHA_NO_NEW_ANNOTATION')
    _atomic_write_json(root/'.alpr_material.json',dict(schema='alpr.photo_material_location.v1',
        material_directory=str(directory.resolve()),material_sha256=photo.digest(material.sort_path)))
    return material


def combine_final500(existing=None, new_manifest=None, *, store=None, cohorts=None, composition=None):
    if cohorts is not None:
        from . import scene_classification
        _cohort_composition(cohorts,composition or {})
        materials={name:(value if isinstance(value,DirectoryMaterial) else sorter_export(value,store=store)) for name,value in cohorts.items()}
        populations={name:scene_classification.population(value) for name,value in materials.items()}
        first=next(iter(materials.values()))
        return assemble_material([(m,m.reference(),populations[name]) for name,m in materials.items()],
            store=store or storage_root(),catalog=scene_classification.Store(first).data['tag_catalog'],
            station=next((m.data['presentation'].get('station_geometry') for m in materials.values() if m.data['presentation'].get('station_geometry')),None),
            existing_shas=set(),cohorts=populations,composition=composition)
    new=sorter_export(new_manifest,store=store)
    from . import scene_classification
    old_sha=scene_classification.population(existing);new_sha=scene_classification.population(new)
    if len(old_sha)!=132 or len(new_sha)!=368:raise ValueError(f'Wymagane 132 + 368 fotografii; wybrano {len(old_sha)} + {len(new_sha)}.')
    if old_sha&new_sha:raise ValueError('Części nie są rozłączne (wspólne SHA).')
    return assemble_material([(existing,existing.reference(),old_sha),(new,new.reference(),new_sha)],
        store=store or storage_root(),catalog=scene_classification.Store(existing).data['tag_catalog'],
        station=new.data['presentation'].get('station_geometry'),existing_shas=old_sha)


def material_for_presentation(prepared, *, store=None):
    doc = photo.read_json(Path(prepared)/'manifest.json')
    binding = doc.get('material_binding') or {}
    identifier = binding.get('material_id', '')
    if not identifier:
        return None
    root = Path(store or storage_root()).resolve()
    directory = root / identifier
    if directory.parent != root:
        raise ValueError('Nieprawidłowe powiązanie materiału z pokazem.')
    if not directory.is_dir():
        return None
    material = DirectoryMaterial(directory)
    if photo.digest(material.sort_path) != binding.get('manifest_sha256'):
        raise ValueError('Pokaz wskazuje inną wersję materiału.')
    return material
