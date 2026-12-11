"""Lightweight interpreter probe for the native Windows launcher."""
import importlib
import importlib.metadata
import json
import struct
import sys
from pathlib import Path


def check():
    missing=[]
    for name in ('cryptography','zeroconf','pystray','psutil','PIL','tkinter'):
        try:importlib.import_module(name)
        except (ImportError,OSError) as exc:missing.append(name+': '+str(exc))
    for name in ('torch','ultralytics'):
        try:importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:missing.append(name)
    try:
        from pystray import Icon,Menu,MenuItem
        assert all((Icon,Menu,MenuItem))
    except (ImportError,AttributeError) as exc:missing.append('pystray API: '+str(exc))
    assets=Path(__file__).resolve().parents[1]/'auto_annotation_tool/assets/lucide/icons'
    for name in ('network','server','link','cpu','triangle-alert','shield-check'):
        if not (assets/(name+'-32.png')).is_file():missing.append('Ikona: '+name)
    if struct.calcsize('P')!=8:missing.append('Wymagany Python 64-bit')
    print(json.dumps(dict(python=sys.executable,version=sys.version.split()[0],missing=missing),ensure_ascii=True))
    return 1 if missing else 0
