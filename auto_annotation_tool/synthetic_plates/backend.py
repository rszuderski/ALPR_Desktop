"""Resolve once per operation/batch. Failures never silently switch a recipe."""
from __future__ import annotations

import platform


class CPUBackend:
    kind='cpu'
    def __init__(self,reason=''):
        self.reason=reason
        self.description=dict(kind='cpu',version='pl_procedural_ss_v2',name=platform.processor() or 'CPU',
            effects='CPU/OpenCV/NumPy')
    def close(self):pass


def create_backend(selection='auto',*,training_active=False):
    if selection not in ('auto','gpu','cpu'):raise ValueError('Wybierz Automatycznie, GPU lub CPU.')
    if selection=='cpu':return CPUBackend()
    if training_active:
        if selection=='gpu':raise RuntimeError('Trwa trening. Zakończ go lub wybierz CPU generatora.')
        return CPUBackend('Trwa trening — generator używa CPU.')
    try:
        from .gpu import OpenGLRenderer
        return OpenGLRenderer()
    except Exception as exc:
        if selection=='gpu':raise RuntimeError(f'Nie można uruchomić sprzętowego OpenGL: {exc} Wybierz CPU lub Automatycznie.') from exc
        return CPUBackend(f'GPU niedostępne — używam CPU: {exc}')
