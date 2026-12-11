"""User-local picker preferences, independent of reports and scientific data."""
from pathlib import Path
import os

from ..config import SESSION, logger
from .. import config

_INITIAL_SESSION = SESSION
WORKFLOW = 'photo_workflow'


def session():
    # Keep the existing injectable preference store used by import hosts/tests.
    return config.SESSION if SESSION is _INITIAL_SESSION else SESSION

SECTION = 'mobile_report_import'
ENABLED = 'remember_folder'
FOLDER = 'last_successful_folder'


def remember_enabled():
    store = session()
    return store is None or store.get(SECTION, ENABLED, True) is not False


def set_remember_enabled(enabled):
    """Persist the switch immediately, even if the picker is later cancelled."""
    store = session()
    if store is None:
        return
    try:
        store.set(SECTION, ENABLED, bool(enabled))
        if not enabled:
            store.data[SECTION].pop(FOLDER, None)
            store.data.pop(WORKFLOW, None)
            store.set(SECTION,'ignore_legacy_material',True)
            store.data.get('final_presentation', {}).pop('prepared_path', None)
        store.save_session()
    except Exception:
        logger.exception('Nie udało się zapisać preferencji folderu importu')


def readable_directory(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return None
    try:
        folder = Path(value).expanduser().resolve()
        # Opening the iterator checks directory access, including empty folders.
        with os.scandir(folder):
            pass
        return folder
    except (OSError, ValueError, RuntimeError):
        return None


def initial_directory(default=None, *, kind='import'):
    """A stale preference is never an import error and is not overwritten."""
    store = session()
    if store is not None and remember_enabled():
        value = store.get(SECTION, FOLDER, '') if kind == 'import' else get_context(kind, '')
        remembered = readable_directory(value)
        if remembered is not None:
            return remembered
    return readable_directory(default) or Path.home()


def unavailable_directory(*, kind='import'):
    store=session()
    if store is None or not remember_enabled():return ''
    value=store.get(SECTION,FOLDER,'') if kind=='import' else get_context(kind,'')
    return str(value) if value and readable_directory(value) is None else ''


def remember_successful_import(paths, *, folder=None):
    """Call only after the report store commits a non-cancelled import.

    A picker batch normally has one parent. If called with several parents,
    the last successfully imported source in the existing order wins.
    """
    store = session()
    if store is None or not paths or not remember_enabled():
        return
    try:
        folder = Path(folder).expanduser().resolve() if folder is not None else Path(paths[-1]).expanduser().resolve().parent
        store.set(SECTION, ENABLED, True)
        store.set(SECTION, FOLDER, str(folder))
        store.save_session()
    except Exception:
        # A preference failure must not relabel a successful report import.
        logger.exception('Nie udało się zapamiętać folderu udanego importu')


def get_context(key, default=None):
    store = session()
    return store.get(WORKFLOW, key, default) if store is not None and remember_enabled() else default


def remember_context(**values):
    """Only local UI preferences; never a manifest, GT edit, or run event."""
    store = session()
    if store is None or not remember_enabled():
        return
    try:
        for key, value in values.items():
            store.set(WORKFLOW, key, value)
        store.save_session()
    except Exception:
        logger.exception('Nie udało się zapamiętać ustawień fotografii')


def remember_material(material):
    remember_context(material=dict(directory=str(material.directory), source=str(material.root),
        material_id=material.material_id), material_folder=str(material.root), active='material')


def last_material():
    from ..ranking.photo_material import DirectoryMaterial, recent_material
    saved = get_context('material')
    if not saved:
        return recent_material() if has_material_context() else None
    material = DirectoryMaterial(saved['directory'], source=saved['source'])
    if material.material_id != saved['material_id']:
        raise ValueError('Zmieniono tożsamość ostatniego materiału. Wybierz katalog ponownie.')
    return material


def has_material_context():
    if not remember_enabled():return False
    if get_context('material'):return True
    store=session()
    if store and store.get(SECTION,'ignore_legacy_material',False):return False
    from ..ranking.photo_material import storage_root
    return (storage_root()/'recent.json').is_file()


def remember_reference(material):
    if not material.default_output.is_file():
        return
    references = dict(get_context('references', {}))
    references[material.material_id] = str(material.default_output)
    remember_context(references=references, gt_folder=str(material.default_output.parent))


def saved_presentation():
    if not remember_enabled():
        return ''
    active = get_context('active')
    if active == 'material' or active is None and has_material_context():
        return ''
    value = get_context('prepared', '')
    store = session()
    # Migrate the previous preference, never the author's historical pointer.
    return value or (store.get('final_presentation', 'prepared_path', '') if store and active is None else '')
