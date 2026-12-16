"""Borrow the selected training device between epochs, without a second lock."""
from __future__ import annotations


def generator_backend(choice,device):
    from ..synthetic_plates.backend import create_backend,CPUBackend
    value=str(device).lower()
    if value=='cpu':
        if choice=='gpu':raise ValueError('Generator GPU wymaga treningu na wybranym GPU. Wybierz CPU lub Automatycznie w recepturze.')
        return create_backend('cpu')
    if choice=='cpu':return create_backend('cpu')
    try:
        import torch
        from ..desktop_device import check_adapter
        index=int(value.removeprefix('cuda:')) if value!='auto' else 0
        name=torch.cuda.get_device_name(index)
        if sum(torch.cuda.get_device_name(i).casefold()==name.casefold() for i in range(torch.cuda.device_count()))!=1:
            raise RuntimeError('Nie można jednoznacznie przypisać OpenGL do wybranej karty.')
        backend=create_backend('gpu')
        try:check_adapter(backend.description,requested=f'cuda:{index} ({name})')
        except Exception:backend.close();raise
        return backend
    except Exception as exc:
        if choice=='gpu':raise
        return CPUBackend('Automatyczny wybór przed startem: '+str(exc))
