"""Local lifecycle used by the EXE, tray and Desktop; never remote shell control."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import atomic_bytes, atomic_json, file_lock, local_root, read_json

REPO = Path(__file__).resolve().parents[1]


def alive(root=None, filename='daemon.json'):
    import psutil
    root=Path(root or local_root());p=read_json(root/filename,{})
    try:
        proc=psutil.Process(int(p['pid']))
        return abs(proc.create_time()-p['created'])<.1 and str(REPO/'worker.py').lower() in ' '.join(proc.cmdline()).lower()
    except (KeyError,ValueError,psutil.Error):return False


def status(root=None):
    root=Path(root or local_root());active=alive(root)
    value=read_json(root/'operator_status.json',{})
    if not active:return dict(daemon=False,discovery=False,connected=0,jobs=[])
    if value.get('pid')!=read_json(root/'daemon.json',{}).get('pid'):
        return dict(daemon=True,starting=True,discovery=False,connected=0,jobs=[])
    if time.time()-value.get('at',0)>12:return dict(daemon=True,discovery=False,error='Worker nie potwierdził jeszcze stanu. Poczekaj chwilę.')
    return value


def start(root=None, *, lan=False):
    root=Path(root or local_root());root.mkdir(parents=True,exist_ok=True)
    with file_lock(root/'start.lock'):
        from .security import initialize
        if not (root/'config.json').exists():initialize(root)
        config=read_json(root/'config.json')
        if lan:
            config['discovery_enabled']=True
            if not alive(root):config['listen_lan']=True
            atomic_json(root/'config.json',config)
        if alive(root):return read_json(root/'daemon.json')
        with (root/'daemon.log').open('ab') as log:
            p=subprocess.Popen([sys.executable,str(REPO/'worker.py'),'--root',str(root),'serve'],
                cwd=str(REPO),stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for _ in range(60):
            if alive(root):return read_json(root/'daemon.json')
            if p.poll() is not None:break
            time.sleep(.1)
        raise RuntimeError('Worker nie uruchomił nasłuchu. Sprawdź dziennik Workera; port może być zajęty.')


def stop(root=None):
    root=Path(root or local_root());atomic_bytes(root/'stop.request',b'stop')


def stop_and_wait(root=None, *, timeout=20):
    """Stop only this daemon and verify its exit. Never kill a training child."""
    import psutil
    root=Path(root or local_root());deadline=time.monotonic()+timeout
    with file_lock(root/'start.lock',timeout=timeout):
        if not alive(root):return
        info=read_json(root/'daemon.json',{})
        try:
            process=psutil.Process(info['pid'])
            if abs(process.create_time()-info['created'])>=.1:
                raise RuntimeError('Proces Workera zmienił się. Sprawdź jego stan przed zamknięciem.')
        except psutil.NoSuchProcess:return
        stop(root)
        try:process.wait(timeout=max(0,deadline-time.monotonic()))
        except psutil.TimeoutExpired:
            raise RuntimeError('Worker nie potwierdził zamknięcia. Sprawdź jego zadania i dziennik; nie wymuszono zakończenia procesu.') from None
        if alive(root):
            raise RuntimeError('Worker został ponownie uruchomiony. Ikona pozostaje dostępna; sprawdź stan nasłuchu.')


def open_operator(view='status', *, enable=False, root=None):
    root=Path(root or local_root());root.mkdir(parents=True,exist_ok=True)
    with file_lock(root/'operator-start.lock'):
        atomic_json(root/'operator_command.json',dict(view=view,enable=enable,at=time.time()))
        if alive(root,'operator.json'):return
        with (root/'operator.log').open('ab') as log:
            process=subprocess.Popen([sys.executable,str(REPO/'worker.py'),'--root',str(root),'ui'],cwd=str(REPO),
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for _ in range(70):
            if alive(root,'operator.json'):return
            if process.poll() is not None:break
            time.sleep(.1)
        raise RuntimeError('Nie uruchomiono obsługi Workera. Sprawdź operator.log w lokalnym katalogu ALPR_Worker.')


def desktop_available():
    if os.name!='nt':return True
    import ctypes
    from ctypes import wintypes
    u=ctypes.WinDLL('user32',use_last_error=True)
    u.OpenInputDesktop.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];u.OpenInputDesktop.restype=wintypes.HANDLE
    u.GetUserObjectInformationW.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
    u.CloseDesktop.argtypes=[wintypes.HANDLE]
    handle=u.OpenInputDesktop(0,False,1)
    if not handle:return False
    try:
        name=ctypes.create_unicode_buffer(256);needed=wintypes.DWORD()
        return bool(u.GetUserObjectInformationW(handle,2,name,ctypes.sizeof(name),ctypes.byref(needed))) and name.value.lower()=='default'
    finally:u.CloseDesktop(handle)
