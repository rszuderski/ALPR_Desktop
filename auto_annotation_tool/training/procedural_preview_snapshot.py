"""Short-lived, sealed Sample handoff to the existing modal worker.

No renderer/context and no serialized image copies. Read-only ndarray views
pin the existing buffers; hashes detect mutations through their original owner.
Closing the modal removes the registry reference. An in-flight lease retains
only its current sample and checks it again before publishing the result.
"""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import copy
import hashlib
import json
import tempfile
import threading
import uuid
import numpy as np

_lock=threading.RLock()
_entries={}


def procedural_preview_seed(sample, profile):
    """One deterministic seed for the generator and its modal preview.

    Keep the sample seed for the default layout. A deliberate effect-layout
    reroll (profile.seed) is a stable preview-only salt. Batch generation
    retains its existing per-variant seed contract.
    """
    base_seed = int(sample.reference['seed'])
    layout_seed = int(getattr(profile, 'seed', 42) or 42)
    if layout_seed == 42:
        return base_seed
    key = f'{base_seed}:{layout_seed}'.encode('ascii')
    return int.from_bytes(hashlib.sha256(key).digest()[:4], 'big') & 0x7fffffff


@contextmanager
def editor_input(base, policy):
    """Make one private, sealed source for the editor or the picker comparison."""
    from ..synthetic_plates.batch import _write_preview_sample
    with tempfile.TemporaryDirectory(prefix="alpr-procedural-preview-") as temp:
        root = Path(temp)
        row = _write_preview_sample(root, base, policy=policy)
        names = json.dumps(list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
        (root / "data.yaml").write_text("names: " + names + "\n", "utf-8")
        with sample_snapshot(base, root, row) as preview:
            item = dict(row, plate_layout_gt=base.reference['plate_layout_gt'], procedural_preview=preview)
            (root / "metadata_manifest.json").write_text(json.dumps(dict(items=[item])), "utf-8")
            yield root / row["image_path"], preview


def _json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')).hexdigest()


def _array_hash(value):
    return hashlib.sha256(memoryview(value)).hexdigest()


def _readonly(value):
    if value is None:return None
    if value.dtype!=np.uint8 or not value.flags.c_contiguous:
        raise ValueError('Próbka generatora wymaga ciągłych buforów uint8.')
    view=value.view();view.flags.writeable=False
    return view


def _signature(sample):
    arrays=[sample.image,*sample.masks]
    if sample.working_image is not None:arrays.append(sample.working_image)
    arrays.extend(sample.working_masks or [])
    return dict(reference=_json_hash(sample.reference),arrays=[dict(shape=list(a.shape),dtype=str(a.dtype),sha256=_array_hash(a)) for a in arrays])


@contextmanager
def sample_snapshot(sample,root,row):
    """Yield the metadata descriptor; keep the exact sample alive for this modal."""
    from ..synthetic_plates.render import render_quality
    ref=copy.deepcopy(sample.reference);quality=render_quality(ref.get('rasterization',{'supersampling':1}))
    if ref.get('origin')!='SYNTH_GENERATED':raise ValueError('Edytor wymaga czystej bazy generatora, nie obrazu po efektach.')
    if len(sample.masks)!=len(ref['glyphs']):raise ValueError('Brak masek znaków aktualnej próbki.')
    for mask,glyph in zip(sample.masks,ref['glyphs']):
        if mask.shape!=sample.image.shape[:2] or _array_hash(mask)!=glyph['mask_sha256']:
            raise ValueError('Maska znaku nie odpowiada referencjom aktualnej próbki.')
    if quality['supersampling']>1:
        shape=tuple(v*quality['supersampling'] for v in sample.image.shape[:2])
        if sample.working_image is None or sample.working_image.shape[:2]!=shape or len(sample.working_masks or [])!=len(sample.masks):
            raise ValueError('Brak kompletnego rastra roboczego próbki. Poczekaj na przygotowanie bazy.')
        if any(m.shape!=shape for m in sample.working_masks):raise ValueError('Maski robocze mają niewłaściwy rozmiar.')
    frozen=replace(sample,image=_readonly(sample.image),masks=[_readonly(m) for m in sample.masks],
        working_image=_readonly(sample.working_image),working_masks=[_readonly(m) for m in sample.working_masks] if sample.working_masks is not None else None,
        reference=ref,raw_image=None,debug=None)
    signature=_signature(frozen);token=uuid.uuid4().hex;root=Path(root).resolve()
    recipe=dict(text=ref['text'],category=ref['category'],seed=ref['seed'],quality=quality,
        geometry=ref.get('geometry_id','car_single'),eu_symbol_version=ref.get('eu_symbol',{}).get('version','legacy_p1_v1'),
        backend=copy.deepcopy(ref.get('backend',{'kind':'cpu','version':ref['renderer_version']})))
    descriptor=dict(recipe,source_snapshot=dict(id=token,sha256=_json_hash(dict(recipe=recipe,signature=signature,row=row))))
    manifest=dict(items=[dict(row,plate_layout_gt=ref['plate_layout_gt'],procedural_preview=descriptor)])
    paths={key:(root/row[key]).resolve() for key in ('image_path','label_path')}
    for path in paths.values():path.relative_to(root)
    entry=dict(sample=frozen,signature=signature,descriptor=copy.deepcopy(descriptor),root=root,paths=paths,row=copy.deepcopy(row),manifest_hash=_json_hash(manifest))
    with _lock:
        if len(_entries)>=4:raise ValueError('Zamknij poprzedni edytor efektów przed otwarciem kolejnej próbki.')
        _entries[token]=entry
    try:yield descriptor
    finally:
        with _lock:_entries.pop(token,None)


def _validate(entry,descriptor,image,image_path):
    if descriptor!=entry['descriptor']:raise ValueError('Zmieniono recepturę próbki edytora. Otwórz edytor ponownie z generatora.')
    if Path(image_path).resolve()!=entry['paths']['image_path']:raise ValueError('Podgląd wskazuje inny plik niż próbka generatora.')
    if _signature(entry['sample'])!=entry['signature']:raise ValueError('Zmieniono bufor lub referencje próbki generatora. Podgląd odrzucony.')
    for key,hash_key in [('image_path','image_sha256'),('label_path','label_sha256')]:
        if hashlib.sha256(entry['paths'][key].read_bytes()).hexdigest()!=entry['row'][hash_key]:
            raise ValueError('Zmieniono obraz lub anotacje przekazane do edytora. Podgląd odrzucony.')
    manifest=json.loads((entry['root']/'metadata_manifest.json').read_text('utf-8'))
    if _json_hash(manifest)!=entry['manifest_hash']:raise ValueError('Zmieniono manifest próbki edytora. Podgląd odrzucony.')
    base=entry['sample'].image
    if image.dtype!=base.dtype or image.shape!=base.shape or not np.array_equal(image,base):
        raise ValueError('Odczytany raster nie odpowiada przekazanej próbce generatora.')


def require_registered_descriptor(image_path,descriptor):
    """Removing the descriptor must not route a live snapshot as an ordinary crop."""
    path=Path(image_path).resolve()
    with _lock:entries=[e for e in _entries.values() if e['paths']['image_path']==path]
    if entries and (not descriptor or descriptor!=entries[0]['descriptor']):
        raise ValueError('Usunięto lub zmieniono recepturę przekazanej próbki generatora.')


@contextmanager
def checked_snapshot(descriptor,image,image_path):
    token=descriptor.get('source_snapshot',{}).get('id')
    with _lock:entry=_entries.get(token)
    if entry is None:raise ValueError('Próbka edytora wygasła. Otwórz edytor ponownie z generatora.')
    _validate(entry,descriptor,image,image_path)
    yield entry['sample']
    with _lock:
        if _entries.get(token) is not entry:
            raise ValueError('Próbka edytora wygasła podczas renderowania.')
    _validate(entry,descriptor,image,image_path)
