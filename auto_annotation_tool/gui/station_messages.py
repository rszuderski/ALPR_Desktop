"""Operator wording only. Machine statuses and evidence remain unchanged."""
import re
import tkinter as tk
from collections import Counter


REASONS = {
    'F6_ACTUAL_MT_INPUT_NOT_RECORDED': 'W sesji telefonu nie zapisano obrazu przekazanego do wykrywania tablic. Po naprawie zapisu wykonaj nową próbę techniczną.',
    'ARUCO_MISSING_OR_DUPLICATED': 'Nie rozpoznano jednoznacznie czterech znaczników planszy. Zamknij menu TV, sprawdź widoczność narożników i odśwież klatkę.',
    'MARKER_RESOLUTION_TOO_LOW': 'Znaczniki zajmują za mało pikseli w klatce kamery. Sprawdź ostrość i kadr w widoku „Geometria”.',
    'HOMOGRAPHY_UNAVAILABLE': 'Nie obliczono położenia planszy z jej znaczników. Sprawdź kadr i odśwież klatkę.',
    'MIRRORED_OR_INVERTED_HOMOGRAPHY': 'Orientacja znaczników wskazuje odwrócony obraz planszy. Sprawdź obrót kamery i TV w widoku „Geometria”.',
    'ILL_CONDITIONED_HOMOGRAPHY': 'Układ znaczników nie pozwala wiarygodnie wyznaczyć położenia planszy. Sprawdź kadr w widoku „Geometria”.',
    'REPROJECTION_ERROR': 'Położenia znaczników nie zgadzają się z obliczoną geometrią. Sprawdź kadr i wykonaj nowy pomiar w widoku „Geometria”.',
    'PHOTO_VISIBILITY_INSUFFICIENT': 'Pole fotografii nie mieści się poprawnie w klatce kamery. Sprawdź kadr i marginesy w widoku „Geometria”.',
    'CURRENT_TECHNICAL_CHART_QR_NOT_CONFIRMED': 'Nie odczytano obu kodów QR bieżącej planszy. Zamknij menu TV, sprawdź widoczność planszy i odśwież klatkę.',
    'EXPOSURE_CODE_UNREADABLE': 'Nie odczytano kodów QR planszy. Zamknij menu TV i odśwież klatkę.',
    'CHART_OBSCURED_OR_CONTENT_UNPROVEN': 'Pola pomiarowe planszy są zasłonięte lub nie zostały rozpoznane. Zamknij menu TV i wykonaj nowe pomiary.',
    'CAMERA_CONFIGURATION_NOT_READY': 'Telefon nie potwierdził jeszcze bieżących ustawień kamery. Poczekaj na stabilny obraz i odśwież klatkę.',
    'NO_FRESH_CAMERA_FRAME': 'Telefon nie przekazał jeszcze świeżej klatki kamery. Odśwież podgląd i ponów pomiar po odebraniu obrazu.',
    'CAMERA_NOT_READY': 'Kamera telefonu nie potwierdziła bieżących ustawień. Odśwież podgląd i poczekaj na klatkę przed pomiarem.',
    'CAMERA_UNAVAILABLE': 'Aplikacja telefonu nie udostępnia kamery. Sprawdź podgląd ALPR na odblokowanym telefonie, potem kliknij „Odśwież”.',
    'H/ROI mismatch': 'Położenie pola fotografii lub obszar analizy obrazu różni się od kalibracji. W widoku „Geometria” wykonaj ponowny pomiar.',
    'Android nie potwierdza aktywnego ROI': 'Telefon nie potwierdził włączenia obszaru analizy obrazu. Sprawdź jego ustawienie w kalibracji telefonu, potem ponów pomiar.',
    'brak aktualnego zapisu ROI Androida': 'Telefon nie przekazał aktualnego obszaru analizy obrazu. Odśwież podgląd i ponów pomiar.',
    'ROI telefonu różni się': 'Obszar analizy w telefonie różni się od zapisanego profilu. Wykonaj ponowny pomiar w widoku „Geometria”.',
    'ROI należy do innego rastra': 'Obszar analizy zapisano dla innej rozdzielczości kamery. W widoku „Geometria” wykonaj nowy pomiar dla bieżącej rozdzielczości.',
    'Pole fotografii wychodzi poza ROI': 'Część fotografii wypada poza obszar analizy w telefonie. Dopasuj ten obszar do całego pola fotografii i ponów pomiar.',
    'Znaczniki wchodzą do ROI': 'Znaczniki planszy znajdują się wewnątrz obszaru analizy. Popraw jego granice w telefonie, aby obejmował fotografię bez znaczników, i ponów pomiar.',
}


def operator_text(value):
    """Display adapter only; source exceptions, statuses and logs keep their codes."""
    text=str(value)
    phrases={
        'Uruchamiam krótką próbę MT.':'Uruchamiam krótką próbę wykrywania tablic.',
        'sprawdzam SHA archiwum':'sprawdzam integralność archiwum',
        'Obliczam H z zapisanych klatek i sprawdzam rzeczywiste wejścia MT oraz ROI…':
            'Wyznaczam odwzorowanie ekranu z zapisanych klatek i sprawdzam obszar analizy obrazu…',
        'Wykonaj natywną kalibrację H i ROI':'Wykonaj ponowny pomiar w widoku „Geometria”',
        'ROI':'obszar analizy obrazu',
    }
    for old,new in phrases.items():text=text.replace(old,new)
    words={'CameraX':'obraz kamery telefonu','MT':'wykrywanie tablic','MZ':'rozpoznawanie znaków',
        'CaptureResult':'nastawy aparatu dla klatki','AF':'ostrość','AWB':'balans bieli','AE':'ekspozycja',
        'SHA':'suma kontrolna','GT':'oznaczenia referencyjne','N/A':'brak danych do oceny',
        'TEST_ONLY':'próba techniczna','STALE':'wymaga ponownego sprawdzenia','VERIFIED':'zweryfikowana',
        'NO_GO':'nie można rozpocząć eksperymentu','PARTIAL':'nie zapisano wszystkich wymaganych danych',
        'COMPLETED':'zakończono'}
    for word,label in words.items():text=re.sub(r'(?<![\w-])'+re.escape(word)+r'(?![\w-])',label,text)
    return text


class OperatorText(tk.StringVar):
    """Only GUI status text; never changes stored data or protocol identifiers."""
    def set(self,value):super().set(operator_text(value))


def television_note(photometry):
    values=photometry.get('tv_settings') or {}
    if not values:return photometry.get('tv_operator_note','')
    labels={'picture_mode':'Tryb','backlight':'Podświetlenie','contrast':'Kontrast','brightness':'Jasność',
        'sharpness':'Ostrość','color':'Kolor','tint':'Odcień','color_temperature':'Temperatura barw',
        'black_level':'Poziom czerni','gamma':'Gamma','aspect':'Format','dynamic_contrast':'Kontrast dynamiczny',
        'dynamic_color':'Kolor dynamiczny','clear_white':'Korekta bieli','noise_reduction':'Redukcja szumu',
        'digital_noise_reduction':'Cyfrowa redukcja szumu','eye_protection':'Ochrona wzroku','windows_signal_refresh_hz':'Sygnał [Hz]'}
    shown={'KINO_USER':'Kino (użytkownika)','HIGH':'Wysoki','LOW':'Niski','MEDIUM':'Średnia','OFF':'Wył.','ON':'Wł.','1:1_PIXEL':'1:1'}
    return '; '.join(label+': '+str(shown.get(str(values[key]),values[key])) for key,label in labels.items() if key in values)


def problem(value):
    """Translate known causes; never expose a bare protocol status as advice."""
    text=str(value).strip()
    statuses={
        'VERIFIED':'Kalibracja zweryfikowana.',
        'STALE':'Kalibracja wymaga ponownego sprawdzenia. W widoku „Geometria” wykonaj pomiar.',
        'TEST_ONLY':'Próba techniczna.',
        'H/ROI PASS':'Ekran i obszar analizy ustawione poprawnie.',
        'N/A':'Brak danych do oceny. Otwórz szczegóły pomiaru, aby sprawdzić, których danych brakuje.',
        'NO_GO':'Nie można rozpocząć eksperymentu. Nie przekazano przyczyny blokady; sprawdź wynik ostatniej próby zapisu w widoku „Geometria”.',
    }
    if text in statuses:return statuses[text]
    text=text.removeprefix('N/A: ').removeprefix('NO_GO: ')
    for key,explanation in REASONS.items():
        if key in text:return explanation
    if 'SHA mismatch' in text or ('SHA' in text and any(k in text.lower() for k in ('niezgod','mismatch'))):
        return 'Suma kontrolna obrazu nie zgadza się z zapisem telefonu. Nie użyto tej klatki. Odśwież ją; jeśli problem wróci, otwórz dowody pomiaru.'
    if 'integralność' in text.lower() or 'integralności' in text.lower():
        return text+' Nie używaj tego pliku do zatwierdzenia; pobierz ponownie klatkę lub oryginalną sesję telefonu.'
    if 'Najpierw zakończ natywną weryfikację geometrii' in text:
        return 'Kalibracja geometryczna nie została zatwierdzona. W widoku „Geometria” wykonaj pomiar i sprawdź obszar analizy obrazu. Podgląd i regulacja obrazu są dostępne.'
    if 'Pomiar jest niekompletny albo pochodzi z innej rewizji' in text:
        return 'Pomiar nie ma rozpoznanej planszy lub wskazuje inną rewizję profilu. Odśwież planszę i wykonaj trzy nowe pomiary dla otwartego profilu.'
    if 'Brak zgodnych dowodów F3' in text:
        return 'Nie potwierdzono zgodności obu kodów QR i czterech znaczników z bieżącą planszą. Odsłoń całą planszę i ponów pomiar; szczegóły znajdziesz w dowodach pomiaru.'
    if 'Utracono kanał' in text or 'Telefon jest rozłączony' in text or 'nie jest podłączony' in text:
        return 'Nie można odebrać klatki z telefonu. Sprawdź przewód USB i zgodę na połączenie na telefonie, potem kliknij „Odśwież”.'
    if re.search(r'\b[A-Z][A-Z0-9]+_[A-Z0-9_]+\b',text):
        return 'Aplikacja nie potwierdziła wykonania żądania. Szczegółowa odpowiedź jest w katalogu dowodów pomiaru. Otwórz „Ustawienia → Pomiary i dowody” i ponów operację.'
    return operator_text(text.removeprefix('N/A: ').removeprefix('NO_GO: ')) or 'Nie otrzymano odpowiedzi. Sprawdź połączenie z telefonem i odśwież klatkę.'


def calibration(doc,measurement=None):
    prefix='Kalibracja: '
    if measurement is not None:
        if not measurement.get('qr',{}).get('pair_verified'):
            return prefix+problem(measurement.get('reason','CURRENT_TECHNICAL_CHART_QR_NOT_CONFIRMED'))+' Zatwierdzenie jest wstrzymane.'
        if measurement.get('camera_matches_frozen_profile') is False:
            return prefix+'kamera, rozdzielczość, obrót, kadrowanie lub powiększenie różni się od zapisanego pomiaru. Wykonaj ponowny pomiar w widoku „Geometria”.'
        residual=measurement.get('profile_residual_max_px')
        if measurement.get('profile_geometry_verified') is False and residual is not None:
            return prefix+f'znaczniki odbiegają od zapisanego położenia maksymalnie o {residual:.1f} px. W widoku „Geometria” wykonaj nowy pomiar ekranu i obszaru analizy. Zatwierdzenie wstrzymane.'
        if measurement.get('chart_content',{}).get('status')=='N/A':
            return prefix+problem('CHART_OBSCURED_OR_CONTENT_UNPROVEN')
    if doc.get('status')=='STALE':
        return prefix+'zapisane ustawienie wymaga ponownego sprawdzenia. W widoku „Geometria” wykonaj pomiar ekranu i obszaru analizy. Podgląd kamery pozostaje dostępny.'
    if not doc.get('actual_measurement'):
        return prefix+'brak pomiaru ekranu i obszaru analizy. W widoku „Geometria” kliknij „Wykonaj pomiar geometrii”. Podgląd kamery pozostaje dostępny.'
    if doc.get('status')!='VERIFIED':
        return prefix+'nowy pomiar nie został zatwierdzony. W widoku „Geometria” sprawdź bieżący obraz i kliknij „Zatwierdź geometrię”. Podgląd kamery pozostaje dostępny.'
    if measurement and measurement.get('profile_geometry_verified') is True:
        return prefix+'położenie znaczników zgadza się z profilem. Możesz zatwierdzić bieżący etap; program sprawdzi trzy nowe klatki.'
    return prefix+'profil jest zapisany; nie porównano go jeszcze z bieżącą klatką. Otwórz „Obraz i optyka” i odśwież podgląd.'


def calibration_summary(doc,measurement=None):
    """Current operator decision; counts and residuals remain in calibration()."""
    if not measurement:return 'Czekam na bieżący obraz, aby sprawdzić zapisaną kalibrację.'
    if not measurement.get('qr',{}).get('pair_verified'):
        return 'Nie rozpoznano bieżącej planszy. Odsłoń ekran TV i odśwież obraz.'
    if measurement.get('camera_matches_frozen_profile') is False:
        return 'Ustawienia kadru różnią się od zapisu. Wykonaj pomiar geometrii.'
    if measurement.get('profile_geometry_verified') is False:
        return 'Położenie ekranu nie zgadza się z kalibracją. Wykonaj pomiar geometrii.'
    if measurement.get('chart_content',{}).get('status')!='PASS':
        return 'Plansza jest zasłonięta lub nierozpoznana. Zamknij menu TV i odśwież obraz.'
    if doc.get('status')!='VERIFIED':return 'Nowy pomiar oczekuje zatwierdzenia. Sprawdź obraz i zatwierdź geometrię.'
    return 'Bieżący obraz jest zgodny z zapisaną geometrią.'


def recording_summary(doc):
    selected=next((c for c in doc.get('captures',[]) if c.get('capture_id')==doc.get('selected_capture')), {})
    r=doc.get('recording_readiness') or selected.get('recording_readiness') or {}
    if r.get('status')=='NO_GO':
        if r.get('mt_stopped_before_final_result_count'):
            return 'Nie można rozpocząć eksperymentu: w ostatniej próbie zabrakło końcowego wyniku analizy. Po poprawce kończenia sesji potrzebna jest próba techniczna.'
        if r.get('mt_final_result_missing_count'):
            return 'Nie można rozpocząć eksperymentu: w sesji telefonu brakuje końcowych wyników wykrywania tablic. Sprawdź zapis próby w szczegółach.'
        if r.get('dropped_sample_count') or r.get('display_pixels_missing'):
            return 'Nie można rozpocząć eksperymentu: telefon nie zapisał wszystkich wymaganych obrazów. Sprawdź zapis próby w szczegółach.'
        return 'Nie można rozpocząć eksperymentu: zapis próby telefonu nie został potwierdzony. Sprawdź sesję w szczegółach.'
    if r.get('status')=='NO_LOSSES_RECORDED':return ''
    return 'Nie sprawdzono jeszcze zapisu sesji telefonu. Przed eksperymentem potrzebna jest próba techniczna.'


def recording(doc,*,details=False):
    selected=next((c for c in doc.get('captures',[]) if c.get('capture_id')==doc.get('selected_capture')), {})
    r=doc.get('recording_readiness') or selected.get('recording_readiness') or {};sid=r.get('session_id')
    capture=next((c for c in doc.get('captures',[]) if sid and c.get('session_id')==sid),{})
    prefix='Zapis eksperymentu na telefonie: '
    if r.get('status')=='NO_GO':
        facts=[]
        stopped=r.get('mt_stopped_before_final_result_count')
        unfinished=r.get('mt_final_result_missing_count')
        if stopped:facts.append(f"zatrzymanie analizy przerwało końcowy etap {stopped} z {r['mt_invocation_count']} prób wykrywania tablic")
        elif unfinished:facts.append(f"brak końcowego wyniku {unfinished} z {r['mt_invocation_count']} prób wykrywania tablic")
        missing=sum(f.get('reason')=='F6_ACTUAL_MT_INPUT_NOT_RECORDED' for f in capture.get('frames',[]))
        if missing:facts.append(f"brak obrazu użytego do wykrywania tablic w {missing} z {capture.get('examined_frames',len(capture['frames']))} sprawdzonych zapisów")
        for key,label in [('dropped_sample_count','licznik utraconych próbek'),('dropped_telemetry_count','licznik utraconych zdarzeń')]:
            n=r.get(key)
            if isinstance(n,(int,float)) and not isinstance(n,bool) and n>0:facts.append(f'{label}: {n}')
        if not facts:facts.append('brak potwierdzenia zapisu; profil nie podaje liczby ani rodzaju braków')
        next_step='Potrzebna poprawka kończenia sesji w Androidzie, potem nowa próba.' if stopped else 'Po naprawie zapisu wczytaj nową próbę techniczną.'
        text=prefix+'; '.join(facts)+'. Nie można rozpocząć eksperymentu. '+next_step
    elif r.get('status')=='NO_LOSSES_RECORDED':
        text=prefix+'powiązana próba techniczna nie zgłosiła strat. To nie zastępuje odbioru całego eksperymentu.'
    else:text=prefix+'brak wyniku próby zapisu. W widoku „Geometria” wykonaj pomiar lub wczytaj sesję techniczną. Podgląd nie potwierdza zapisu badania.'
    if details:
        text+='\nŹródło: '+(str(sid) if sid else 'nie zapisano identyfikatora próby')
        if capture.get('archive_path'):text+='\n'+capture['archive_path']
        text+='\nLiczniki strat nie oznaczają liczby różnych fotografii.'
    return text


def capture_label(value):
    return 'geometria zmierzona' if value=='PASS' else 'pomiar wymaga uzupełnienia'


def capture_problems(capture):
    counts=Counter(f['reason'] for f in capture.get('frames',[]) if f.get('reason'))
    return '\n'.join(f'{n} zapisów: {problem(reason)}' for reason,n in counts.items())
