"""Resolve once per operation/batch. Failures never silently switch a recipe."""
from __future__ import annotations

import platform
import threading

_shared_lock = threading.Lock()
_shared_worker = None
_shared_backend = None
_shared_choice = None


def shared_pass(method, *args):
    """Borrow the existing MZ renderer on one retained GL owner thread.

    Called by background render workers, never by Tk. Device changes rebuild
    this bounded context; no GL object crosses the owning thread boundary.
    """
    from ..desktop_device import preference, selection
    choice = preference()
    if selection(choice) == 'cpu':
        return None, dict(kind='cpu',reason='CPU selected')
    def execute():
        global _shared_backend, _shared_choice
        if _shared_backend is not None and _shared_choice != choice:
            _shared_backend.close()
            _shared_backend = None
        if _shared_backend is None:
            try:
                _shared_backend = create_backend('auto')
            except Exception as exc:
                _shared_backend = CPUBackend(str(exc))
            _shared_choice = choice
        if _shared_backend.kind != 'gpu':
            return None, dict(_shared_backend.description,reason=_shared_backend.reason)
        try:
            result = getattr(_shared_backend,method)(*args)
            return result, dict(_shared_backend.description)
        except Exception as exc:
            # Retain the reason, not a broken GL object. The next operation can
            # retry after the caller closes this session or changes devices.
            _shared_backend.close()
            _shared_backend = CPUBackend(str(exc))
            return None, dict(_shared_backend.description,reason=str(exc))
    global _shared_worker
    with _shared_lock:
        if _shared_worker is None:
            from concurrent.futures import ThreadPoolExecutor
            _shared_worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix='plate-shared-gl')
        future = _shared_worker.submit(execute)
    return future.result()


def close_shared_backend():
    """Queue release on its GL owner; closing an editor never waits in Tk."""
    def release():
        global _shared_backend, _shared_choice
        if _shared_backend is not None:
            _shared_backend.close()
        _shared_backend = _shared_choice = None
    with _shared_lock:
        if _shared_worker is not None:
            _shared_worker.submit(release)


class CPUBackend:
    kind='cpu'
    def __init__(self,reason=''):
        self.reason=reason
        self.description=dict(kind='cpu',version='pl_procedural_ss_v2',name=platform.processor() or 'CPU',
            effects='CPU/OpenCV/NumPy')
    def close(self):pass


def create_backend(selection='auto',*,training_active=False):
    if selection not in ('auto','gpu','cpu'):raise ValueError('Wybierz Automatycznie, GPU lub CPU.')
    from ..desktop_device import selection as preference, check_adapter
    requested = preference()
    if selection == "auto":
        selection = requested
    elif selection == "gpu" and requested == "cpu":
        raise RuntimeError("Partia wymaga zapisanego urządzenia i wersji renderera. Nie zmieniono backendu ani istniejących obrazów.")
    if selection=='cpu':return CPUBackend()
    if training_active:
        if selection=='gpu':raise RuntimeError('Trwa trening. Zakończ go lub wybierz CPU generatora.')
        return CPUBackend('Trwa trening — generator używa CPU.')
    try:
        from .gpu import OpenGLRenderer
        backend = OpenGLRenderer()
        try:
            check_adapter(backend.description)
        except Exception:
            backend.close()
            raise
        return backend
    except Exception as exc:
        if selection=='gpu':raise RuntimeError(f'Nie można uruchomić sprzętowego OpenGL: {exc} Wybierz CPU lub Automatycznie.') from exc
        return CPUBackend(f'GPU niedostępne — używam CPU: {exc}')
