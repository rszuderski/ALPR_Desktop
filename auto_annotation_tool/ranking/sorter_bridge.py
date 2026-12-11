"""Open the independent Sortownia process; receive its approved native material.

Only metadata is inspected until the explicit import of approved copies. The
candidate directory and SortingSession.scan are never entered by this adapter.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

from . import station_geometry as station, photo_material, photo_reference as photo

_running_process=None
_closing=False
_close_sent_to=None
_environment_factory=None


def _owned_process_ids(process):
    """Include a Windows venv redirector's children, never unrelated processes."""
    import psutil
    owned={process.pid}
    if process.poll() is not None:return owned
    try:
        owned.update(child.pid for child in psutil.Process(process.pid).children(recursive=True))
    except (psutil.NoSuchProcess,psutil.AccessDenied):
        pass
    return owned


def set_preview_owner(factory):
    """Set by the native Desktop owner; create credentials only for a new child."""
    global _environment_factory
    _environment_factory=factory


def _post_window_close(process):
    """Ask our child's main Tk window to run its normal save-and-close handler."""
    if os.name!='nt':
        raise OSError('Bezpieczne zamykanie Sortowni jest dostępne w tej integracji Windows.')
    import ctypes
    from ctypes import wintypes
    user32=ctypes.WinDLL('user32',use_last_error=True)
    callback_type=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
    user32.EnumWindows.argtypes=[callback_type,wintypes.LPARAM]
    user32.GetWindowThreadProcessId.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowTextLengthW.argtypes=[wintypes.HWND]
    user32.GetWindowTextW.argtypes=[wintypes.HWND,wintypes.LPWSTR,ctypes.c_int]
    user32.PostMessageW.argtypes=[wintypes.HWND,wintypes.UINT,wintypes.WPARAM,wintypes.LPARAM]
    user32.PostMessageW.restype=wintypes.BOOL
    windows=[];owned=_owned_process_ids(process)
    def find(hwnd,_):
        pid=wintypes.DWORD();user32.GetWindowThreadProcessId(hwnd,ctypes.byref(pid))
        if pid.value in owned:
            title=ctypes.create_unicode_buffer(user32.GetWindowTextLengthW(hwnd)+1)
            user32.GetWindowTextW(hwnd,title,len(title))
            # The native root title gains the project name after restoration.
            # Secondary dialogs have their own titles and must not be closed
            # instead of the root that owns the project/draft save handler.
            if title.value=='Sortownia zbioru ewaluacyjnego' or title.value.startswith('Sortownia — '):windows.append(hwnd)
        return True
    user32.EnumWindows(callback_type(find),0)
    if not windows:return False  # The existing application may still be starting.
    if process.poll() is not None:return True
    if not user32.PostMessageW(windows[0],0x0010,0,0):raise ctypes.WinError(ctypes.get_last_error())
    return True


def request_close():
    """Nonblocking: true only after our Sortownia process has actually exited.

    WM_CLOSE invokes SorterApp.close(), including its worker cancellation and
    durable project/draft flush. Never terminate/kill or address other PIDs.
    """
    global _running_process,_closing,_close_sent_to
    _closing=True
    process=_running_process
    if process is None or process.poll() is not None:
        _running_process=None;_close_sent_to=None
        return True
    if _close_sent_to is not process and _post_window_close(process):_close_sent_to=process
    return False


def cancel_shutdown():
    global _closing,_close_sent_to
    _closing=False;_close_sent_to=None


def _show_running_window(process):
    """Restore the existing Sortownia window after a repeated menu click."""
    if os.name!='nt':return
    import ctypes
    from ctypes import wintypes
    user32=ctypes.WinDLL('user32',use_last_error=True)
    callback_type=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
    user32.GetWindowThreadProcessId.argtypes=[wintypes.HWND,ctypes.POINTER(wintypes.DWORD)]
    user32.IsWindowVisible.argtypes=[wintypes.HWND]
    user32.ShowWindow.argtypes=[wintypes.HWND,ctypes.c_int]
    user32.SetForegroundWindow.argtypes=[wintypes.HWND]
    user32.EnumWindows.argtypes=[callback_type,wintypes.LPARAM]
    owned=_owned_process_ids(process)
    def show(hwnd,_):
        pid=wintypes.DWORD();user32.GetWindowThreadProcessId(hwnd,ctypes.byref(pid))
        if pid.value in owned and user32.IsWindowVisible(hwnd):
            user32.ShowWindow(hwnd,9);user32.SetForegroundWindow(hwnd)
            return False
        return True
    user32.EnumWindows(callback_type(show),0)


def latest_project():
    home=Path(os.environ.get('ALPR_SORTER_PROJECT_HOME') or str(Path(os.environ.get('LOCALAPPDATA',Path.home()))/'ALPR_Sortownia'))
    path=home/'last_project.json'
    return Path(json.loads(path.read_bytes())['path']) if path.is_file() else None


def project_station(project_path=None):
    """Only the small project configuration; no photographs or scan records."""
    path=project_path or latest_project()
    if path is None:return None
    project=json.loads(Path(path).read_bytes())
    if project.get('schema')!='alpr.sorter_project.v1':raise station.StationNotReady('Nieprawidłowy zapis projektu Sortowni.')
    return project.get('setup',{}).get('station_geometry')


def inspect_project(path):
    path=Path(path).resolve(strict=True);raw=path.read_bytes();project=json.loads(raw)
    if project.get('schema')!='alpr.sorter_project.v1':raise ValueError('Wybierz istniejący projekt *.sortownia.json.')
    binding=project.get('session');result=dict(project_path=str(path),project_id=project['project_id'],
        project_sha256=hashlib.sha256(raw).hexdigest(),prepared=bool(binding),selected=0,target=None)
    if not binding:return result
    output=Path(binding['output_dir']);scan_raw=(output/'sorting_session.json').read_bytes()
    if hashlib.sha256(scan_raw).hexdigest()!=binding['session_sha256']:raise ValueError('Projekt wskazuje inną wersję skanu.')
    state=json.loads(scan_raw);draft=json.loads((output/'sorting_draft.json').read_bytes())
    if state['session_id']!=binding['session_id'] or draft['session_id']!=state['session_id'] or draft['session_sha256']!=binding['session_sha256']:
        raise ValueError('Szkic nie odpowiada przygotowanej sesji.')
    result.update(output=str(output),state=state,draft=draft,selected=len(draft['labels']),
        target=draft.get('selection_target'),copy_status=draft.get('copy_status','never'))
    return result


def default_checkout():return Path(__file__).resolve().parents[3]/'menadzer_obrazow'


def training_material_for_z2(manifest_path):
    """Explicit import of the approved copies only, joined by SHA, not names."""
    from .scene_classification import from_sorter
    path=Path(manifest_path).resolve(strict=True);raw=path.read_bytes();data=json.loads(raw)
    if data.get('material_purpose')!='training' or data.get('copy_status')!='completed' or data.get('pending_copy'):
        raise ValueError('Najpierw zapisz gotowy materiał treningowy w Sortowni.')
    state_raw=(path.parent/'sorting_session.json').read_bytes()
    draft_raw=(path.parent/'sorting_draft.json').read_bytes()
    state,draft=json.loads(state_raw),json.loads(draft_raw)
    if (draft.get('session_sha256')!=hashlib.sha256(state_raw).hexdigest()
            or not state.get('session_id')==draft.get('session_id')==data.get('session_id')):
        raise ValueError('Manifest, skan i szkic nie należą do tej samej sesji Sortowni.')
    if draft.get('copy_status')!='completed' or set(draft['labels'])!=set(draft['exports']):
        raise ValueError('Wybór zmienił się po eksporcie. Zapisz zbiór ponownie w Sortowni.')
    selected=set(data.get('selected_image_sha256',[]));images={}
    expected={}
    for key,label in draft['labels'].items():
        row=state['records'][int(key)];sha=row['candidate_sha256'];export=draft['exports'][key]
        tags=draft.get('tags',{}).get(key,[])
        status='REVIEWED' if tags or draft.get('classification_reviewed',{}).get(key) else 'UNCLASSIFIED'
        if (export['bucket']!=label or set(tags)!=set(data.get('tags_by_sha256',{}).get(sha,[]))
                or status!=data.get('classification_by_sha256',{}).get(sha,'UNCLASSIFIED')
                or draft.get('groups',{}).get(key,{})!=data.get('groups_by_sha256',{}).get(sha,{})):
            raise ValueError('Cechy lub grupy fotografii zmieniły się po eksporcie. Zapisz zbiór ponownie.')
        expected[sha]=(path.parent/export['relative']).resolve()
    if selected!=set(expected):raise ValueError('Manifest nie zawiera aktualnego wyboru fotografii.')
    if not selected or (path.parent/'.sorter-copy.json').exists():raise ValueError('Zapis fotografii nie został zakończony.')
    for row in data.get('records',[]):
        sha=row.get('candidate_sha256')
        if sha not in selected or not row.get('output_path'):continue
        image=Path(row['output_path']).resolve(strict=True)
        if image!=expected[sha]:raise ValueError('Ścieżka fotografii nie odpowiada zatwierdzonej kopii.')
        if not image.is_relative_to(path.parent) or image.is_symlink():raise ValueError('Fotografia leży poza zapisanym zbiorem.')
        if hashlib.sha256(image.read_bytes()).hexdigest()!=sha:raise ValueError('Zapisana fotografia zmieniła się: '+image.name)
        if sha in images:raise ValueError('Powtórzona fotografia w zapisanym zbiorze.')
        images[sha]=image
    if set(images)!=selected:raise ValueError('W zapisanym zbiorze brakuje wybranych fotografii.')
    from ..registry.source_purpose import require_records_allowed
    require_records_allowed([dict(source_image_sha256=h) for h in images])
    directories={p.parent for p in images.values()}
    if len(directories)!=1:raise ValueError('Przekazanie do Z2 wymaga jednego katalogu fotografii.')
    classification=from_sorter(path,selected)
    if path.read_bytes()!=raw:raise ValueError('Zapis Sortowni zmienił się podczas przekazywania.')
    if (path.parent/'sorting_draft.json').read_bytes()!=draft_raw or (path.parent/'sorting_session.json').read_bytes()!=state_raw:
        raise ValueError('Wybór Sortowni zmienił się podczas przekazywania. Ponów po zakończeniu zapisu.')
    return dict(manifest_path=str(path),manifest_sha256=hashlib.sha256(raw).hexdigest(),
                images_dir=str(next(iter(directories))),images={s:str(p) for s,p in images.items()},
                classification=classification)


def launch(project_path=None,station_path=None,*,checkout=None):
    global _running_process
    if _closing:raise ValueError('Desktop kończy pracę. Poczekaj na zapis i zamknięcie Sortowni.')
    if _running_process is not None and _running_process.poll() is None:
        _show_running_window(_running_process)
        return _running_process
    if station_path is not None:
        if project_path is None:raise ValueError('Profil stanowiska wymaga wskazanego projektu.')
        meta=inspect_project(project_path);profile=station.load(station_path)
        if profile['project_id']!=meta['project_id']:raise ValueError('Profil stanowiska należy do innego projektu.')
    repo=Path(checkout or default_checkout()).resolve(strict=True);entry=repo/'run_eval_sorter.py'
    if not entry.is_file():raise ValueError('Nie znaleziono istniejącej Sortowni: '+str(entry))
    interpreter=Path(sys.executable).with_name('pythonw.exe') if os.name=='nt' else Path(sys.executable)
    if not interpreter.is_file():interpreter=Path(sys.executable)
    # Without overrides the native Sortownia restores its last project, including
    # the station binding. No second launcher or scan is needed for the menu.
    arguments=[]
    if project_path is not None:arguments.extend(['--project',str(project_path)])
    if station_path is not None:arguments.extend(['--station',str(station_path)])
    options=dict(cwd=repo,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    if _environment_factory:options['env']={**os.environ,**_environment_factory()}
    _running_process=subprocess.Popen([str(interpreter),str(entry),*arguments],**options)
    return _running_process


def approved_material(project_path,station_path,*,store=None):
    meta=inspect_project(project_path)
    if not meta['prepared']:raise ValueError('Projekt nie ma przygotowanej sesji wyboru.')
    draft=meta['draft'];exports=draft['exports'];labels=draft['labels'];output=Path(meta['output'])
    if draft.get('copy_status')!='completed' or not labels or set(labels)!=set(exports) or (output/'.sorter-copy.json').exists():
        raise ValueError('Zbiór nie został zatwierdzony. Dokończ „Zapisz gotowy zbiór” w Sortowni; wybór jest zachowany.')
    for key,label in labels.items():
        if exports[key]['bucket']!=label or (meta['state'].get('selection_mode')=='multilabel' and exports[key].get('tags',[])!=draft.get('tags',{}).get(key,[])):
            raise ValueError('Wybór lub etykiety zmieniły się po eksporcie. Zapisz zbiór ponownie w Sortowni.')
        if meta['state'].get('selection_mode')=='multilabel':
            reviewed=bool(draft.get('tags',{}).get(key) or draft.get('classification_reviewed',{}).get(key))
            recorded=exports[key].get('classification_status','REVIEWED' if exports[key].get('tags') else 'UNCLASSIFIED')=='REVIEWED'
            if reviewed!=recorded:raise ValueError('Klasyfikacja zmieniła się po eksporcie. Zapisz zbiór ponownie w Sortowni.')
    current=station.binding(station_path)
    if draft.get('station_geometry')!=current:raise ValueError('Zapisany zbiór nie jest powiązany z bieżącym profilem stanowiska.')
    manifest_path=output/'sorting_manifest.json';raw=manifest_path.read_bytes();manifest=json.loads(raw)
    if meta['state'].get('material_purpose','evaluation')=='evaluation' and ('evaluation_approval' in draft or 'evaluation_approval' in manifest):
        decision=manifest.get('evaluation_approval') or {}
        if (not decision or decision!=draft.get('evaluation_approval')
                or decision.get('session_id')!=meta['state']['session_id']
                or decision.get('exported_at')!=(draft.get('last_export') or {}).get('timestamp')
                or decision.get('photographs')!=len(labels)):
            raise ValueError('Po eksporcie wybierz „Zatwierdź zbiór ewaluacyjny” w Sortowni.')
    if manifest.get('station_geometry')!=current or manifest.get('copy_status')!='completed':
        raise ValueError('Manifest nie potwierdza eksportu z bieżącym profilem stanowiska.')
    if set(manifest.get('selected_image_sha256',[]))!={meta['state']['records'][int(k)]['candidate_sha256'] for k in labels}:
        raise ValueError('Manifest nie odpowiada aktualnemu wyborowi fotografii.')
    for key in labels:
        sha=meta['state']['records'][int(key)]['candidate_sha256']
        current_tags=draft.get('tags',{}).get(key,[])
        current_state='REVIEWED' if current_tags or draft.get('classification_reviewed',{}).get(key) else 'UNCLASSIFIED'
        recorded_tags=manifest.get('tags_by_sha256',{}).get(sha,[])
        recorded_state=manifest.get('classification_by_sha256',{}).get(sha,'REVIEWED' if recorded_tags else 'UNCLASSIFIED')
        if set(recorded_tags)!=set(current_tags) or recorded_state!=current_state:
            raise ValueError('Manifest nie zawiera aktualnej klasyfikacji. Zapisz zbiór ponownie w Sortowni.')
    # Existing reader preserves EXIF, source SHA and the native GT store.
    material=photo_material.sorter_export(manifest_path,store=store)
    if manifest_path.read_bytes()!=raw:raise ValueError('Eksport Sortowni zmienił się podczas importu.')
    return material


def station_directory(project_id):
    if not project_id or any(c not in '0123456789abcdef-' for c in project_id.lower()):raise ValueError('Nieprawidłowa tożsamość projektu.')
    base=Path(os.environ.get('ALPR_STATIONS_DIR') or str(Path(os.environ.get('LOCALAPPDATA',Path.home()))/'ALPR_Desktop/stations'))
    return base/project_id


def write_gt_preview(material,station_path):
    """Read-only derived sizes, not another GT store or editor."""
    from . import final180_markers as markers
    from ..gt_pack import _atomic_write_json
    profile=station.load(station_path);reference=material.reference()
    if reference is None:return None
    path=material.default_output;before=photo.digest(path);sizes={}
    for key in material.order:
        metadata=material.images[key]
        sizes[metadata['source_file_sha256']]=markers.plate_pixel_sizes(reference.state(key),metadata,
            markers.layout_f3(1920,1080),station=profile)
    if photo.digest(path)!=before:raise ValueError('GT zmienił się podczas przeliczania rozmiarów.')
    value=station.seal(dict(schema='alpr.station_gt_size_preview.v1',station_sha256=profile['sha256'],
        reference_path=str(path),reference_sha256=before,material_id=material.material_id,
        purpose='READ_ONLY_NUMERIC_GT_DESCRIPTION_NO_PREDICTIONS_NO_SCORING',sizes_by_image_sha256=sizes))
    output=Path(station_path).parent/'gt_size_preview.json';_atomic_write_json(output,value);return output
