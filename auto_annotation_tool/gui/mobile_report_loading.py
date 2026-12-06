"""Read-only loading states for the report browser, separate from GT decisions."""
from dataclasses import dataclass
from pathlib import Path

from .mobile_compare_review_gate import imported_verification
from .mobile_report_source_recovery import stored_source
from .z4_mobile_report_browser_ux import report_identity


@dataclass(frozen=True)
class SourceView:
    title: str
    detail: str
    action: str = 'Szczegóły'
    enabled: bool = True
    review_ready: bool = False


def source_view(state):
    return {
        'empty': SourceView('Wybierz raport', 'Stan archiwum pojawi się po wybraniu sesji.', enabled=False),
        'loading': SourceView('Sprawdzanie archiwum…',
            'Zapisane wyniki są dostępne. Trwa przygotowanie zdjęć do oceny.', enabled=False),
        'verified': SourceView('Archiwum gotowe',
            'Zdjęcia i szczegóły tej sesji są dostępne.', review_ready=True),
        'missing': SourceView('Nie znaleziono pliku archiwum',
            'Zapisane wyniki są dostępne. Wskaż oryginalny plik, aby otworzyć zdjęcia.', 'Wskaż plik…'),
        'invalid': SourceView('Archiwum nie przeszło kontroli',
            'Do oceny potrzebny jest poprawny eksport tej sesji. Sprawdź szczegóły błędu.'),
        'mismatch': SourceView('Plik nie pasuje do raportu',
            'Wskazane archiwum ma inną tożsamość. Wybierz oryginalny plik tej sesji.', 'Wskaż plik…'),
        'no_fingerprint': SourceView('Niepotwierdzona tożsamość archiwum',
            'Raport nie zawiera danych wymaganych do bezpiecznego powiązania zdjęć.'),
    }.get(state, SourceView('Nie można odczytać archiwum', 'Sprawdź szczegóły źródła.'))


def inspect_report_status(report, bundle, review_root):
    """Disk work belongs to a worker; the table receives only this projection."""
    info = report_identity(report, bundle)
    sha = str(getattr(report, 'source_archive_sha256', '') or '').lower()
    source = str(getattr(bundle, 'path', '') or stored_source(report) or '')
    path = Path(source)
    results = None
    for ancestor in path.parents:
        if ancestor.name.lower() == '02_sesje':
            candidate = ancestor.parent / '03_wyniki'
            if candidate.is_dir():
                results = candidate
            break
    diagnostic = dict(source_locator=source, report_id=str(report.report_id))
    status = imported_verification(info['session_id'], sha, results, review_root, diagnostics=diagnostic)
    try:
        available = bool(source) and path.is_file()
    except OSError:
        available = False
    return status, available, diagnostic
