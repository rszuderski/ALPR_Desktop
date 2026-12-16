"""Polish interface text shared by PZ1, the generator and contextual help."""
from ..training.effect_names import PLATE_LIGHT,HEADLIGHT

# Stable editor IDs. These labels never enter preset keys or sampling records.
EFFECTS = {
    'plate_light_name': PLATE_LIGHT,
    'headlight_name': HEADLIGHT,
    'rust_age': 'Wiek korozji [%]',
    'rust_change': ('Rdzawy osad zastąpi szary nalot. Zasięg na brzegach i wiek śladów '
                    'możesz teraz regulować oddzielnie.'),
    'rust_range': ('Każdy wiek będzie losowany osobno z dotychczasową odchyłką.'),
    'rust_gate': ('Prawdopodobieństwo dotyczy teraz tylko brzegów. Wiek pozostałych śladów '
                  'zależy od ustawień danego uszkodzenia.'),
    'dent_change': ('Głębokość pozostanie taka sama. Miejsce wgniecenia zależy teraz od próbki.'),
    'scene_view': 'Widok 3D',
    'model_view': 'Widok wejścia modelu',
    'model_view_help': 'Gotowy obraz próbki przed dalszym przetwarzaniem podczas treningu. Powiększenie i oznaczenia podglądu nie zmieniają obrazu.',
    'scene_view_help': 'Widok roboczy z efektami. Obrót, przesuwanie i powiększenie nie zmieniają obrazu dla modelu. Kadrowanie i wynik zapisu sprawdzisz w widoku wejścia modelu.',
    'camera_optics': 'Optyka kamery',
    'plate_lamps': 'Podświetlenie',
    'lamp_housing': 'Oprawa lampki',
    'lamp_characteristic': 'Charakterystyka podświetlenia',
    'lamp_map': 'Rozsył [%]',
    'lamp_sections': 'Przekroje [%]',
    'lamp_sections_legend': 'Poziomo: linia ciągła · pionowo: przerywana. Kąty względem osi lampki.',
    'light_scene': 'Scena',
    'light_plate': 'Tablica',
    'light_sources': 'Reflektory',
    'base_temperature': 'Temperatura światła bazowego',
    'cool': 'Chłodne',
    'warm': 'Ciepłe',
    'on': 'Wł.',
    'off': 'Wył.',
    'temperature_help': ('Barwa dotyczy światła bazowego. Wartość 0 daje światło chłodne, 0,5 neutralne, a 1 ciepłe. '
                         'Przy zerowym świetle bazowym regulacja jest nieaktywna. Kolor reflektorów i lampek ustawia się osobno.'),
    'lamp_layout': 'Układ oświetlenia',
    'double_layout': 'Samochodowa dwurzędowa',
    'air': 'Powietrze między kamerą a tablicą',
    'motion': 'Ruch tablicy',
    'surface_dirt': 'Zabrudzenia',
    'height_migration': 'Wartość określi wysokość wytłoczenia w milimetrach. Zmienią się kształt i cienie znaków.',
    'full_rain': 'Deszcz dotyczy pełnego kadru. Krople na szybie ustawia się osobno.',
    'old_flare': 'Flara obiektywu zależy od jasnych punktów w kadrze. Ustaw natężenie w sekcji Kamera.',
    'contour_view': 'Pokaż kontury i profil',
    'image': 'Inny obraz',
    'layout': 'Losuj układ efektów — zmienia ziarno profilu',
    'reset': 'Wyzeruj ustawienia efektów',
    'exit_full': 'Zakończ pełny ekran',
    'size_help': '1:1 — niedostępne w projekcji 3D',
    'updating': 'Trwa obliczanie · poprzedni obraz',
    'rejection_plan': 'Odrzucone obrazy nie zostaną zapisane.',
    'pixels': 'Piksele',
    'smooth': 'Wygładzanie',
    'fullscreen': 'Pełny ekran',
    'fit': 'Dopasuj',
    'render': 'Render {size} px',
    'output': 'Obraz {size} px',
    'qualified': 'Spełnia kryteria',
    'geometry_ok': 'Geometria poprawna',
    'geometry_policy': 'Geometria i oznaczenia',
    'advisory': 'Informacyjnie',
    'rejected': 'Tylko podgląd',
    'missing_quality': 'Brak pomiaru',
    'quality_title': 'Pomiary jakości MZ',
    'seed': 'Ziarno {n}',
    'refraction': 'Piksele objęte załamaniem',
    'visibility': 'Widoczne piksele',
    'transmission': 'Transmisja',
    'uncorrected': 'Podgląd efektów. Wszystkie tablice zostaną zapisane bez efektów.',
    'ties': 'Mocowanie i uszkodzenia',
    'E09': 'Dobór wartości w grupie',
    'E01': 'Efekty obrazu',
    'E02': 'Parametry efektu',
    'E03': 'Zmienność efektów',
    'E03.open': 'Zmienność efektów…',
    'E04': 'Profil zmienności',
    'E05': 'Efekty w datasecie',
    'all_plates': 'Wszystkie tablice',
    'some_plates': 'Część tablic',
    'plain_plates': 'Bez efektów',
    'share': 'Tablice z efektami [%]',
    'apply_effects': 'Zastosuj do datasetu',
    'keep_plain': 'Zachowaj bez efektów',
    'before_quality': 'Z efektami przed kontrolą jakości',
    'no_images': 'Wpisz liczbę obrazów w PZ1.',
    'no_variants': 'Przy tym udziale żadna tablica nie otrzyma efektów. Zwiększ udział.',
    'bad_variants': 'Liczba wariantów nie pasuje do liczby obrazów.',
    'one_variant': 'Ustaw 1 wariant',
    'range_error': 'Dla części tablic podaj udział od 1 do 99% i od 1 do 20 wariantów.',
    'choose_effects': 'Wczytaj utworzone efekty…',
    'create_effects': 'Utwórz efekty…',
    'select_presets': 'Wybierz presety efektów dla datasetu…',
    'save_preset': 'Zapisz preset…',
    'plate_numbers': 'Numery tablic',
    'share_percent': 'Udział [%]',
    'categories': 'Kategorie',
    'variants': 'Warianty',
    'in_category': 'W kategorii [%]',
    'in_plan': 'W całości [%]',
    'share_scroll': 'Kliknij miniaturę i zmień udział rolką. Kliknij poza nią, aby zatwierdzić. Prawy przycisk otwiera warianty kategorii.',
    'variant_scroll': 'Kliknij miniaturę i zmień udział rolką. Kliknij poza nią, aby zatwierdzić. Esc wraca do kategorii.',
    'share_adjust': 'Rolka zmienia udział. Shift zwiększa dokładność. Esc cofa zmianę.',
    'preview_effects': 'Efekty',
    'current_crop': 'Bieżący profil',
    'crop_pool': 'Augmentacje wycinków',
    'crop_source': 'Wycinki TRAIN',
    'crop_ready': 'Podgląd gotowy',
    'mt_depth': 'Głębia sceny',
    'mt_glass_shape': 'Kształt szyby',
    'mt_glass_enabled': 'Szyba',
    'mt_glass_geometry_help': 'Pochylenie od pionu i krzywizna wpływają na spływanie wody, załamanie obrazu i odbicia. Pionowa płaska używa zerowego pochylenia i krzywizny.',
    'mt_light': 'Źródło światła',
    'share_edit': 'Dwuklik pozwala zmienić udział lub wyróżniki. Udział 0% wyłącza grupę.',
    'share_last': 'Najpierw włącz inną grupę. Jedyna aktywna grupa zajmuje 100%.',
    'render_quality': 'Jakość renderowania',
    'select': 'Wybierz',
    'effect_preview': 'Podgląd',
    'draw_plate': 'Losuj tablicę',
    'effect_name': 'Profil efektów',
    'sample_quality': 'Kontrola jakości próbki',
    'browse_effects': 'Wybierz pliki…',
    'edit_effects': 'Edytuj efekty…',
    'picker_intro': 'Zaznacz presety i ustal liczbę obrazów. Jeden obraz otrzyma jeden preset.',
    'all_presets': 'Zaznacz wszystkie',
    'parameter': 'Parametr',
    'search': 'Szukaj parametru',
    'plate_seal_search': 'naklejka homologacyjna nalepka legalizacyjna hologram',
    'base_value': 'Wartość bazowa',
    'deviation': 'Odchyłka ±',
    'probability': 'Prawdopodobieństwo [%]',
    'probability_hint': 'Rolka zmienia szansę wystąpienia efektu. Każdy obraz jest losowany osobno.',
    'straps': 'Opaski mocujące',
    'limits': 'Zakres',
    'adjust_hint': 'Wybierz parametr. Rolka rozsuwa i zsuwa uchwyty. Esc kończy regulację.',
    'no_parameters': 'Brak aktywnych parametrów w tym presecie.',
    'preset_name': 'Nazwa presetu',
    'preset_total': 'Razem',
    'preset_limit': 'Każdy preset wymaga co najmniej jednego obrazu.',
    'preset_invalid': 'Wpisz poprawne liczby obrazów.',
    'preset_repeat': 'Nadaj zaznaczonym presetom różne nazwy.',
    'preset_missing': 'Wpisz nazwę każdego zaznaczonego presetu.',
    'preset_loading': 'Trwa przygotowanie wybranych podglądów.',
    'preset_over': 'Przekroczono limit. Zmniejsz liczby lub otwórz kłódkę.',
    'preset_open': 'Zwiększaj plan',
    'preset_locked': 'Stały limit',
    'preset_summary': 'Presety efektów',
    'preset_growth': '{role} {old} → {new}',
    'preset_bad_file': 'Nie udało się przygotować podglądu.',
    'empty_presets': 'Wybierz pliki z efektami lub zapisz profil w edytorze.',
    'preview_wait': 'Przygotowywanie podglądu…',
    'review': 'Sprawdź ustawienia',
    'file_error': 'Nie można wczytać efektów z tego pliku.',
    'file_changed': 'Plik zmienił się. Wczytaj efekty ponownie.',
    'current_effects': 'Bieżące ustawienia',
    'return_editor': 'Wróć do edytora',
    'E06': 'Warianty z efektami na tablicę',
    'E07.load': 'Wczytaj profil…',
    'E07.save': 'Zapisz profil…',
    'E08': 'Pokaż oznaczenia',
    'E09.range': 'Zakres losowania…',
    'E09.toggle': 'Losuj wartość',
    'E09.fixed': 'Stałe wartości w grupie',
    'E09.draw': 'Włącz losowanie w grupie',
    'E10': 'Pokaż inne próbki',
    'E11': 'Podgląd próbek',
    'E12': 'Przy obecnych ustawieniach deszcz nie wystąpi.',
    'E12.draw': 'Gęstość deszczu: 0. Ustawiony zakres losowania pozwala jednak uzyskać obrazy z deszczem.',
    'E13': 'Podgląd gotowy · {size} px',
    'E14': 'RAM systemu ≥ 88% · dostępne {n:.0f} MiB. Zwolnij RAM.',
    'ram_recovery': 'RAM systemu {percent:.0f}% · dostępne {n:.0f} MiB',
    'E15': 'Doinstaluj…',
    'E16.show': 'Pokaż parametry',
    'E16.more': 'Pokaż dodatkowe parametry',
    'E16.area': 'Obszar obrazu po przekształceniu',
    'E16.margin': 'Dodatkowy margines [px]',
}
EFFECT_MODES = {
    'fixed': 'Stałe wartości parametrów', 'soft': 'Mała zmienność', 'realistic': 'Umiarkowana zmienność',
    'wide': 'Duża zmienność', 'manual': 'Własne zakresy',
}
EFFECT_HELP = {
    'E09': ('Obie akcje obejmują również ukryte pola grupy. Stałe wartości przywracają wielkości bazowe, '
            'bazowy stan przełączników i pojedynczy wariant. Losowanie włącza zakresy, ustawia szansę '
            'przełączników na 50% i udostępnia wszystkie warianty. Osobna szansa efektu jest zachowana. '
            'Przy stałych wartościach układ kropli i szumu może zależeć od ziarna.'),
    'E16.area': ('Oryginalny zachowuje wymiary i granice źródła. Automatyczny dodaje margines wokół '
                 'obwiedni. Własny pozwala wpisać szerokość i wysokość wyniku w pikselach.'),
    'E01': ('Zmień wygląd obrazu, np. oświetlenie, ostrość lub zabrudzenia. '
            'Porównaj obraz bez efektów z widokiem wejścia modelu. Zapisane ustawienia posłużą do przygotowania nowych obrazów. '
            'Przy dodawaniu obrazów do TRAIN zapisane VAL i TEST nie zmieniają się.'),
    'E03': ('Określ, czy program ma używać tej samej wartości parametru we wszystkich nowych obrazach, '
            'czy dobierać różne wartości w ustalonym zakresie. Próbki pokazują przykładowe wyniki. '
            'Zmiana zmienności nie jest zmianą liczby obrazów.'),
    'E05': ('Wybierz, które nowe tablice otrzymają efekty. „Część tablic” określa procent tablic z efektami. '
            'Program zaokrągla liczbę tablic osobno dla każdego rodzaju. „Bez efektów” zachowuje ustawienia do podglądu. '
            'Zastosowanie zmienia recepturę. Obrazy powstaną po uruchomieniu generowania w PZ1.'),
    'E06': 'Określ, ile wersji z efektami ma powstać z każdej tablicy przeznaczonej do efektów.',
    'E11': ('Podgląd pokazuje wybraną próbkę, a nie cały dataset. Pokazanie innych próbek '
            'nie zmienia ustawień losowania podczas tworzenia datasetu.'),
}
EFFECT_EXAMPLE = ('Przykład przed kontrolą jakości. Dla 10 obrazów TRAIN, 5 VAL i 5 TEST wybór „Wszystkie tablice” '
                  'i 1 wariantu daje 10/10, 5/5 i 5/5 obrazów z efektami. Odrzucone obrazy nie zostaną zapisane.\n\n'
                  'Przykład dla stałej liczby 100 baz i przyjęcia wszystkich obrazów. '
                  '98 baz bez efektów i 2 bazy z efektami.\n'
                  '1 wariant na tablicę     98 + 2 = 100 obrazów\n'
                  '3 warianty na tablicę   98 + 6 = 104 obrazy\n'
                  'W PZ1 liczba baz zależy od żądanej liczby obrazów.')

LABELS = {'real_mixed': 'Oryginały z opcjonalnymi dodatkami',
 'synthetic_train_real_evaluation': 'Wyłącznie syntetyczny TRAIN',
 'synthetic_experiment': 'Całkowicie proceduralny dataset',
 'split': 'Podział danych',
 'saved_split': 'Zapisany podział',
 'saved_evaluation': 'Zapisane ustawienia VAL i TEST',
 'generator': 'Generator tablic',
 'augment': 'Augmentacja wycinków',
 'procedural': 'Tablice proceduralne',
 'plain': 'Tablice bez efektów',
 'clean_percent': EFFECTS['E05'],
 'effects': 'Efekty obrazu',
 'quality': 'Kontrola jakości',
 'balance': 'Histogram klas',
 'before': 'Przed',
 'new': 'Do dodania',
 'maximum': 'Maks.',
 'actual': 'Zapisano',
 'min_width': 'Min. szerokość znaku [px]',
 'min_height': 'Min. wysokość znaku [px]',
 'min_core_pixels': 'Min. piksele wnętrza znaku',
 'min_ring_pixels': 'Min. piksele tła wokół znaku',
 'min_median_contrast': 'Min. typowy kontrast [0–255]',
 'pixel_contrast': 'Min. kontrast pojedynczego piksela [0–255]',
 'min_contrasting_fraction': 'Min. udział wyraźnych pikseli [%]'}

def _histogram_help(crops):
    method = 'dobiera wycinki do augmentacji lub tworzy' if crops else 'tworzy'
    return ('Wykres pokazuje, ile razy poszczególne znaki występują w zbiorze TRAIN. '
            'Przy równoważeniu klas podaj liczbę dodatkowych wystąpień wybranych znaków. '
            f'Program {method} nowe tablice zawierające potrzebne znaki. '
            'Zapisane obrazy i ich oznaczenia pozostają bez zmian.')


HELP = {'real_mixed': 'TRAIN zawiera wycinki z fotografii. Możesz dodać ich zmienione wersje oraz tablice wygenerowane przez '
               'program. VAL i TEST zawierają rzeczywiste obrazy bez dodatkowych efektów.',
 'synthetic_train_real_evaluation': 'TRAIN zawiera zmienione wersje wycinków lub tablice wygenerowane przez program, bez '
                                    'rzeczywistych oryginałów. VAL i TEST zawierają rzeczywiste obrazy.',
 'synthetic_experiment': 'Program tworzy tablice dla TRAIN, VAL i TEST osobno. Domyślnie używa tych samych ustawień wyglądu '
                         'i jakości.',
 'split': 'Wszystkie wycinki tej samej fotografii oraz ich rozpoznane pochodne pozostają w jednym zbiorze. '
          'Dodatkowe obrazy TRAIN powstają wyłącznie z materiału dopuszczonego do TRAIN lub z generatora tablic. '
          'VAL i TEST pozostają bez zmian.',
 'saved_split': 'Dataset ma już ustalony podział danych. Przy rozszerzaniu TRAIN zbiory VAL i TEST pozostają bez zmian.',
 'saved_evaluation': 'Aby zobaczyć ustawienia użyte do utworzenia VAL i TEST, wybierz „Ustawienia zaawansowane…”. '
                     'Przy dodawaniu obrazów do TRAIN zapisane VAL i TEST nie zmieniają się.',
 'generator': 'Program tworzy tablice proceduralne i zapisuje położenie znaków. Tablice mogą być bez efektów lub z efektami.',
 'augment': 'Tworzy nowe wersje wycinków z fotografii, np. rozmyte lub ciemniejsze. Nie zmienia numeru rejestracyjnego.',
 'procedural': 'Program rysuje nowe tablice i zapisuje położenie znaków. Mogą być bez efektów lub z efektami.',
 'plain': 'Tablice wygenerowane przez program, bez dodatkowych zmian wyglądu. Nadal są syntetyczne.',
 'clean_percent': EFFECT_HELP['E05'],
 'effects': 'Zmieniają wygląd nowych obrazów, np. jasność, ostrość lub zabrudzenia.',
 'balance': _histogram_help(True),
 'balance_procedural': _histogram_help(False),
 'before': 'liczba obrazów pozostających w zbiorze przed dodaniem nowych.',
 'new': 'żądana liczba nowych obrazów. Część prób może zostać odrzucona.',
 'maximum': 'największa możliwa liczba obrazów po przygotowaniu.',
 'actual': 'rzeczywista łączna liczba obrazów w zapisanym zbiorze.',
 'min_width': 'Jak szeroka musi być ramka znaku na gotowym obrazie.',
 'min_height': 'Jak wysoka musi być ramka znaku na gotowym obrazie.',
 'min_core_pixels': 'Ile pikseli pewnie należących do kreski znaku potrzeba do pomiaru jego jasności.',
 'min_ring_pixels': 'Ile pobliskich pikseli tła potrzeba do porównania jasności ze znakiem.',
 'min_median_contrast': 'Jak duża musi być typowa różnica jasności między ciemnym znakiem a jego tłem.',
 'pixel_contrast': 'Od jakiej różnicy jasności pojedynczy piksel znaku uznajemy za dostatecznie kontrastowy.',
 'min_contrasting_fraction': 'Jaka część pikseli wnętrza znaku musi spełniać wymaganie kontrastu pojedynczego piksela.'}

ROLES = (('TRAIN','treningowy — uczy model'),
         ('VAL','walidacyjny — sprawdza model podczas uczenia'),
         ('TEST','testowy — służy do końcowej oceny'))
SECTIONS = ('1. Materiał źródłowy','2. Przygotowanie obrazów','3. Skład datasetu')
COLUMNS = ('Zbiór',LABELS['before'],LABELS['new'],LABELS['maximum'],LABELS['actual'])
MT_DESCRIPTION = ('YOLO Pose. Wybierz plik XML i odpowiadający mu katalog obrazów albo zapisany dataset. '
                  'Po wyborze XML program spróbuje znaleźć katalog obrazów.')
MZ_DESCRIPTION = ('YOLO Detect. Przygotowanie zbioru znaków z wycinków fotografii, '
                  'tablic wygenerowanych przez program lub obu źródeł.')
PREPARATION = {'prepare':'Konfiguracja datasetu', 'ready':'Aktualny dataset',
               'extend':'Aktualny dataset i nowe obrazy'}
BALANCE_TITLE = {'prepare':'Przewidywany skład datasetu', 'ready':'Bilans ostatniej operacji',
                 'extend':'Przewidywany skład po rozszerzeniu'}
BALANCE_NOTE_BY_PHASE = {
    'prepare':'To prognoza. Po kontroli jakości liczba nowych obrazów może być mniejsza.',
    'ready':'Tabela pokazuje ostatnie przygotowanie datasetu. Aktualne liczebności są w kolumnie „Zapisano”.',
    'extend':'VAL i TEST pozostają bez zmian.',
}
SHARE_CAPTION = ('Przewidywany skład','Zapisany skład')
PIXEL_ROWS = ('Próg kontrastu piksela','Piksele spełniające próg','Udział wyraźnych pikseli','Wymagany udział')
PIXEL_RULE = 'Próg do zliczania pikseli'
SHARE_OK = 'Wymagany udział osiągnięty'
SHARE_LOW = 'Wymagany udział nie został osiągnięty'
SHARE_ROUNDING = 'Przed zaokrągleniem udział był niższy od wymaganego.'
SHARE_MISSING = 'Nie można obliczyć udziału wyraźnych pikseli.'
PIXEL_EXPLANATION = ('Ten próg określa, które piksele znaku są wystarczająco wyraźne. '
                     'O przyjęciu znaku decyduje również ich wymagany udział oraz pozostałe kryteria.')
QUALITY_TITLE = 'Kryteria przyjęcia obrazu'
QUALITY_INTRO = 'Progi nie zmieniają wyglądu obrazu. Określają, czy gotowy obraz zostanie przyjęty do datasetu.'
QUALITY_FIELDS = ('min_width','min_height','min_core_pixels','min_ring_pixels','min_median_contrast',
                  'pixel_contrast','min_contrasting_fraction')
QUALITY_EXPLANATION = ('Maska wskazuje, gdzie generator narysował znak. Wnętrze (rdzeń) to piksele o dużym pokryciu kreską. '
    'Poszerzenie maski (dylatacja) pozwala znaleźć sąsiednie tło.')
QUALITY_PARTS = ('Wymagania dla znaków','Sprawdzenie próbki')
QUALITY_ACTIONS = ('Domyślne','Zastosuj progi','Anuluj')
STATUS = ('Spełnia wymaganie','Nie spełnia wymagania','Brak pomiaru')
LABELS.update(origin='Pochodzenie obrazów',composition='Skład datasetu',
              preparation='Przygotowanie obrazów',source='Materiał źródłowy',
              parents='Wycinki do augmentacji',method='Szczegóły metody pomiaru')
LABELS.update(mt_split=LABELS['source'], mt_prep=LABELS['preparation'], mt_effects=LABELS['effects'],
              mt_quality=LABELS['quality'], balance_procedural=LABELS['balance'])
MT_XML_MODE = 'XML + obrazy'
MT_IMAGES = 'Katalog obrazów'
MT_SOURCE_TERMS = (
    ('Klasyfikacja scen',
     'informuje, dla ilu obrazów ujętych w klasyfikacji zakończono ocenę cech sceny.'),
    ('Grupy obrazów',
     'wskazują obrazy powiązane ze sobą, które podczas podziału danych powinny trafić do tego samego zbioru. '
     'Zapobiega to wykorzystaniu powiązanych obrazów zarówno do treningu, jak i do oceny modelu.'),
)
MT_COMPOSITION = 'Skład TRAIN'
MT_OPTIONS = (('Zachowaj obrazy źródłowe', 'mixed'), ('Tylko obrazy z augmentacji', 'synthetic_only'))
MT_QUALITY_NOTE = 'Odczyt danych i poprawność obrysu tablicy.'
MT_NO_EXTRA = 'Nie zostaną utworzone dodatkowe obrazy.'
MT_EFFECTS_DISABLED = ('Aby ustawić efekty, wpisz w polu „Nowe obrazy” liczbę większą od zera. '
                       'Przy wartości 0 program nie tworzy dodatkowych obrazów.')
MT_INCOMPLETE = 'Wybierz gotowy dataset z obrazami w każdym ze zbiorów TRAIN, VAL i TEST.'
MT_OUTLINE_LIMIT = ('Ta kontrola nie potwierdza, że punkty wskazują rzeczywiste narożniki tablicy. '
                    'Nie jest to rozpoznawanie tablic ani odczytywanie numerów.')
MT_FRAME_CAPTIONS = ('Obraz źródłowy', 'Po zmianie jasności')
MT_OUTLINE_CAPTIONS = ('Poprawny obrys', 'Przecinające się boki')
MT_CONTROL = 'Przykład kontrolny · oznaczenia narożników'
HISTOGRAM_EXAMPLE = 'Przykład · wystąpienia znaków w TRAIN'
QC_CROPS = ('Augmentacje wycinków: przy zapisie program porównuje liczby obrazów i plików oznaczeń '
            'z ustalonym składem każdego zbioru.')
QC_VISIBILITY = ('Tablice proceduralne: program sprawdza oznaczenia oraz mierzy rozmiary i kontrast znaków. '
             'Obrazy niespełniające ustawionych kryteriów widoczności nie trafiają do datasetu.')
QC_PLATES = ('Program sprawdza, czy tablica i znaki mieszczą się w obrazie oraz czy oznaczenia są poprawne. '
             'Kontrast, oświetlenie i zasłonięcia nie blokują zapisu.')
QC_SCOPE = ('Pomiary widoczności są informacyjne. Także całkowicie zasłonięty znak zachowuje oznaczenie. '
            'Wznowienie wcześniejszej operacji zachowuje jej zapisane kryteria.')
HELP.update(
    source='Sprawdź, skąd pochodzą obrazy w TRAIN, VAL i TEST.',
    composition='Porównaj liczby obrazów przed przygotowaniem, po planowanych dodatkach i po zapisie.',
    mt_split='Wskaż plik XML z oznaczeniami tablic i katalog odpowiadających mu obrazów albo wybierz zapisany dataset. '
             'Obrazy rozpoznane jako pochodzące z tego samego źródła trafiają do jednego zbioru. '
             'Dzięki temu ich dodatkowe wersje nie są rozdzielane między TRAIN, VAL i TEST. '
             'Bez zapisanych grup program nadal przypisuje identyczne pliki do tego samego zbioru. '
             'Zapisany dataset zachowuje dotychczasowy podział.',
    mt_prep='Ustal, ile dodatkowych wersji obrazów źródłowych chcesz utworzyć dla TRAIN. '
            'Wybierz, czy zachować w TRAIN również obrazy źródłowe. Użyj bieżącego profilu lub wybierz presety efektów dla datasetu.',
    mt_effects='Efekty zmieniają wygląd dodatkowych wersji obrazów, np. ich jasność lub ostrość. '
               'Nowe wersje trafiają wyłącznie do TRAIN. VAL i TEST pozostają bez zmian. '
               'Obrazy bez przypisanego presetu korzystają z bieżącego profilu.',
    mt_quality='Program sprawdza, czy obraz i oznaczenia można odczytać. Sprawdza też, czy cztery oznaczone '
               'narożniki mieszczą się w obrazie i tworzą obrys tablicy o prawidłowej kolejności punktów, '
               'bez przecinających się boków i bez zerowej powierzchni.',
    quality=QC_PLATES+' '+QC_SCOPE,
    preparation='Ustaw liczbę obrazów, dobór materiału, efekty i kryteria jakości.',
    parents='Liczba obrazów w TRAIN może być większa od liczby wycinków dopuszczonych do augmentacji.',
    origin='Pochodzenie obrazu i zastosowanie efektów to dwie różne informacje.')
MATERIAL = ('Wycinek z fotografii','Augmentacja tego wycinka','Tablica proceduralna bez efektów','Tablica proceduralna z efektami')
DOMAINS = {
    'real_mixed':'TRAIN zawiera oryginały i wybrane dodatki. VAL i TEST zawierają rzeczywiste obrazy bez dodatkowych efektów.',
    'synthetic_train_real_evaluation':'TRAIN zawiera augmentacje wycinków lub tablice proceduralne. VAL i TEST zawierają rzeczywiste obrazy.',
    'synthetic_experiment':'Program tworzy tablice dla TRAIN, VAL i TEST osobno.'}
Q_NOTE='Aktualne reguły polskich numerów nie generują Q. Można wykorzystać dopuszczone wycinki z tym znakiem.'
SPLIT_NOTE='Jeśli zdjęcie przydzielono do TEST, jego wycinków ani ich zmienionych wersji nie używamy w TRAIN.'
BALANCE_NOTE=('Jeżeli znak N występuje 20 razy, a podasz +10, oczekujesz co najmniej 30 wystąpień po dodaniu obrazów. '
              'Liczba nowych obrazów i kontrola jakości mogą ograniczyć wynik; mogą też powstać dodatkowe wystąpienia innych znaków.')


def mt_source_status(resolved):
    """Describe the XML resolver's counts, independently of the final split assignment."""
    from .app_project_history import _plural_pl

    def count(value, singular, few, many):
        if value is None:
            return f'— {many}'
        return f'{value} {_plural_pl(value, singular, few, many)}'

    images = count(resolved.get('matched'), 'obraz', 'obrazy', 'obrazów')
    # The resolver includes all boxes and polygons, regardless of their labels.
    objects = count(resolved.get('object_count'), 'oznaczony obiekt', 'oznaczone obiekty', 'oznaczonych obiektów')
    source = f'Materiał źródłowy: {images} · {objects}.'
    data = resolved.get('scene_classification')
    classification = '—'
    groups = 'Zapisane grupy obrazów: —.'
    if data == {}:
        # A resolved XML without a classification file returns an empty mapping.
        classification = 'nie zapisano'
    elif data:
        population = data.get('population_sha256')
        states = data.get('classification_by_sha256', {})
        if population is not None and states is not None:
            reviewed = sum(state == 'REVIEWED' for state in states.values())
            classification = f'{reviewed}/{len(population)}'
    if data is not None:
        if 'groups_by_sha256' not in data:
            groups = 'Nie zapisano grup obrazów.'
        elif data['groups_by_sha256'] is not None:
            # Preserve the existing count of distinct nonempty sets of group references.
            saved = {tuple(sorted(v.items())) for v in data['groups_by_sha256'].values() if v}
            groups = f'Zapisane grupy obrazów: {len(saved)}.'
    return f'{source} Klasyfikacja scen: {classification}. {groups}'

# Translate diagnostics at the UI boundary only. The validation messages in logs stay intact.
DIAGNOSTICS = (
    ('Wybierz protokół C.', 'Wybierz „'+LABELS['synthetic_experiment']+'”.'),
    ('Eksperyment C zawiera materiał bez korzenia proceduralnego.',
     'Nie potwierdzono pochodzenia części tablic proceduralnych.'),
    ('Eksperyment C', LABELS['synthetic_experiment']),
    ('Nieznany protokół eksperymentu.', 'Nieznany rodzaj datasetu.'),
    ('Nieznany kontrakt protokołu PZ1.', 'Nieznany format danych PZ1.'),
    ('podpisany manifest protokołu PZ1', 'zapisane dane PZ1'),
    ('nie należy do protokołu kampanii', 'jest niedostępna w kampanii'),
    ('Powtórzony rodowód pochodnej', 'Powtórzony zapis pochodzenia obrazu'),
    ('Niepełny rodowód proceduralnych pochodnych', 'Niepełne dane o pochodzeniu tablic proceduralnych'),
    ('Niepotwierdzony rodowód pochodnej', 'Nie potwierdzono pochodzenia obrazu'),
    ('Nieznany rodowód pochodnej', 'Nieznane pochodzenie obrazu'),
    ('Plan realnych wycinków przekracza budżet.', 'Liczba wycinków przekracza ustalony limit.'),
)

_RUST_GUIDE = ('Przy 0% uszkodzenie pozostaje świeże. Z czasem rudopomarańczowy osad rozrasta się, '
               'ciemnieje i pojawiają się wżery. Skala opisuje wygląd śladu. Nie odpowiada liczbie lat.')

SCENE_GUIDE = {
    'dent_peeling': ('Silna krzywizna wgniecenia może zrywać lakier i nadruk. Głębsze wgniecenia '
                     'powodują większe ubytki w najbardziej zagiętych miejscach. Wiek korozji wgniecenia '
                     'wpływa na wygląd odsłoniętej powierzchni.'),
    'plate_seal': ('Holograficzna nalepka zajmuje wolne miejsce w numerze. Jej metalizowana folia '
                   'zmienia odblask i barwę zależnie od kierunku światła oraz obserwacji. '
                   'Zawiera znaki RP, mikrotekst i pionową numerację NL według wzorca nalepki legalizacyjnej.'),
    'lamp_housing': ('Kształt oprawy i klosza zmienia rozkład światła. Żarówka daje łagodną, nierówną wiązkę, '
                     'a LED rozkład z wyraźniejszymi strefami. Dotychczasowa zachowuje poprzedni model. '
                     'Są to charakterystyki proceduralne, nie pomiar konkretnej lampki.'),
    'lamp_dirt': ('Osad na kloszu miejscowo osłabia światło. Plamy pozostają związane z lampką przy zmianie '
                  'jej mocy lub widoku. Wpływ jest widoczny także w rozpraszaniu w powietrzu.'),
    'lamp_damage': ('Uszkodzenie osłabia część wiązki, a przy 100% wygasza lampkę. '
                    'Druga lampka zachowuje niezależne ustawienia. Układ defektu wynika z ziarna próbki.'),
    'gloss': 'Gładsza blacha daje mocniejszy, węższy refleks. Przesuń źródło lub obróć widok, aby zobaczyć zmianę odbicia. Lakier znaków i opaski mają osobne ustawienia.',
    'ink_gloss': 'Połysk dotyczy lakieru znaków, również na zboczach wytłoczenia. Przy ustawieniu pod właściwym kątem jasny refleks może zasłonić część ciemnego znaku.',
    'strap_gloss': 'Połysk tworzy kierunkowe odbicie na pasku, głowicy i końcówce opaski. Zmiana połysku nie zmienia przezroczystości materiału.',
    'motion': ('Prędkość dotyczy ruchu względem kamery w płaszczyźnie tablicy. Kierunek 0° oznacza ruch '
               'w prawo, a 90° w dół. Dłuższy czas ekspozycji wydłuża ślad, który obejmują ramki znaków. '
               'Przy 36 km/h i 1 ms tablica przesuwa się o 10 mm. Przy 0 km/h pozostaje nieruchoma. '
               'Czas ekspozycji zmienia również długość smug deszczu i śniegu przy nieruchomej tablicy. '
               'Osady na szybie pozostają w kadrze. Symulacja zakłada stałą prędkość i jednoczesną ekspozycję całego obrazu.'),
    'air_rain': ('Krople spadają między tablicą a kamerą. Oświetlone krople odbijają barwę wiązki. '
                 'Wiatr odchyla ich tor. Dłuższy czas ekspozycji w sekcji Kamera wydłuża smugi, także podczas postoju. '
                 'Wodę na szybie ustawia się osobno.'),
    'camera_snow': ('Płatki opadają na różnych głębokościach. Te blisko kamery są mniej ostre. '
                    'Kierunek wiatru zmienia ich tor. Czas ekspozycji w sekcji Kamera wpływa na długość śladów. '
                    'Śnieg osiadły na tablicy ustawia się osobno.'),
    'layout': ('Tryb automatyczny dobiera oświetlenie osobno dla każdej tablicy. Samochodowa jednorzędowa ma dwie lampki. '
               'Dwurzędowa ma jedną lampkę LED lub ramkę z diodami wzdłuż górnej krawędzi. Zmniejszona ma jedną lampkę LED. '
               'Motocykl i motorower korzystają z dolnego białego okienka lampy tylnej. '
               'Wybór ręczny dotyczy wszystkich formatów w recepturze. Śruby LED M6 to dwa małe źródła przy górnych mocowaniach.'),
    'lamp': ('Włącz Podświetlenie 1, aby oświetlić tablicę. Przy dwóch lampkach lub śrubach LED druga ma osobny włącznik Podświetlenie 2. '
             'Położenie i cel w poziomie liczymy od lewej krawędzi, a cel w pionie od góry. Pojedyncza lampka jest pośrodku. '
             'Podświetlenie 1 steruje wszystkimi diodami w ramce lub jednej obudowie. Wysunięcie określa odległość od blachy. '
             'Kąt opisuje pełną szerokość wiązki. Kolor źródła tworzą składowe RGB.'),
    'raised': 'Wysokość wytłoczenia nad blachą zmienia rzeczywistą siatkę znaku. Przy świetle z boku widać jasne ścianki i cień po przeciwnej stronie. Wartość 0 mm pozostawia płaski nadruk.',
    'water_spots': 'Pojedyncze plamy wody przylegają do tablicy i znaków. Odkształcają obraz miejscowo i tworzą połyski zależne od kierunku światła.',
    'plate_soil': ('Kurz osiada nierówno, zwłaszcza przy rancie. Drobiny i ślady owadów pokrywają też wytłoczenia. '
                   'Ślady mają różne rozmiary, niektóre pozostawiają brunatnoczerwone plamki. Osad obraca się razem z tablicą.'),
    'air': ('Mgła, kurz i dym tworzą przestrzenne kłęby. Obróć Widok 3D, aby zobaczyć ich głębokość. '
            'Mgła tworzy jaśniejsze pasma i prześwity. Kurz ma cieplejszą barwę, a dym mocniej tłumi światło. '
            'Kłęby mogą zasłaniać tylko część tablicy, także po zatrzymaniu pojazdu. '
            'Kurz w powietrzu ustawia się niezależnie od osadu na tablicy i na szybie.'),
    'air_tint': ('Przesuń suwak w lewo, aby lekko ochłodzić barwę kurzu w powietrzu, albo w prawo, aby ją ocieplić. '
                 'Ustawienie działa przy wartości kurzu powyżej zera. Nie zmienia jego gęstości.'),
    'air_motion': ('Rozwój kłębu określa fazę zjawiska na zdjęciu. Po zatrzymaniu pojazdu kłąb może nadal zasłaniać tablicę. '
                   'Kierunek unoszenia określa początkowy ruch. Przycisk Wiatr pozwala odchylić kłąb i zmienić zawirowania. '
                   'Przeciągnij od środka tarczy w stronę, w którą wieje wiatr. 0° oznacza ruch w prawo, 90° w górę. '
                   'Przy sile 0 pozostaje samo unoszenie. Silniejszy wiatr wydłuża smugi i tworzy drobniejsze wiry.'),
    'air_scatter': ('Włącz reflektor lub oświetlenie tablicy i dodaj mgłę, kurz w powietrzu, dym albo opady. '
                    'Obróć Widok 3D, aby zobaczyć wiązkę z boku. Jej jasność zależy od gęstości kłębu i kąta obserwacji. '
                    'Przy 0% kłąb nadal tłumi światło w drodze do tablicy i do kamery. '
                    'Symulacja przybliża pojedyncze rozproszenie światła.'),
    'glass_soil': ('Zabrudzenia na szybie pozostają w kadrze przy przesuwaniu tablicy. Kurz osłabia kontrast. '
                   'Rozmyte ślady owadów i drobne brunatnoczerwone plamki mogą miejscowo przesłaniać znaki.'),
    'lens_flare': 'Jasny punkt powoduje poświatę i wtórne odbicia w obiektywie. Ich położenie zależy od kierunku światła względem środka kadru.',
    'prism': 'Światło o różnych długościach fali załamuje się pod różnymi kątami. Przy krawędziach kadru widać barwne obwódki. Oznaczenia zachowują położenie znaków przed załamaniem światła.',
    'interference': 'Światło odbite od obu granic cienkiej powłoki wzmacnia lub wygasza wybrane barwy. Przykład pokazuje przybliżenie dla trzech długości fali i jednej powłoki.',
    'bokeh': 'Jasne punkty poza ostrością przyjmują kształt otworu przysłony. Przykład zakłada sześć listków i umowną nieostrość źródła.',
    'starburst': 'Dyfrakcja na krawędziach przysłony tworzy ramiona wokół jasnego punktu. W przykładzie obliczono wzór dla przysłony sześciolistkowej.',
    'crepuscular': 'Widoczne pasma światła powstają przy rozpraszaniu w ośrodku i częściowym przesłonięciu źródła. Widoczność oszacowano z obrazu, bez pomiaru głębi atmosfery.',
    'optic_note': 'Natężenie jest względne. Symulacja przybliża zachowanie optyki. Nie odwzorowuje parametrów konkretnego obiektywu.',
    'drops': ('Krople zlewają się na szybie w nieregularne plamy. Przy większej ilości wody wspólna soczewka może '
              'objąć kilka znaków. Światło załamuje się zależnie od nachylenia powierzchni wody. '
              'Przy przesuwaniu tablicy plamy pozostają w tym samym miejscu kadru.'),
    'bend': ('Wygięcie zmienia położenie znaków, rantu i mocowań razem. Dodatnia wartość wysuwa środek '
             'ku kamerze, ujemna odsuwa go od kamery. Asymetria przenosi większe ugięcie na jedną stronę.'),
    'rim': 'Rant unosi krawędź tablicy. Kierunek światła zmienia cień i położenie refleksów na brzegu.',
    'strap': ('Położenie liczymy od lewej krawędzi. Druga opaska znajduje się po przeciwnej stronie. '
              'Kąt odchyla pasek od pionu. Czarny pasek zasłania znak. Jasny przepuszcza część światła '
              'i osłabia kontrast. Głowica i końcówka odstają od powierzchni.'),
    'damage': ('Zagięcie unosi lub opuszcza narożnik, wgniecenie obniża powierzchnię, a falowanie zmienia '
               'jej profil. Ślady na powłoce podążają za kształtem blachy.'),
    'scratches': ('Suwak zwiększa liczbę i głębokość przytarć. Ślad zmienia szerokość i głębokość wzdłuż łuku. '
                  'Płytka rysa odsłania jasny podkład na znaku. Głębsza dochodzi do metalu, który może błysnąć '
                  'pod reflektorem. Na jasnym tle rowek zwykle wygląda ciemniej.'),
    'wear': ('Powłoka stopniowo matowieje i ściera się nierównomiernie. Najszybciej widać to na wystających '
             'krawędziach znaków i przy rancie. Wartość określa stopień zużycia.'),
    'sand_impacts': ('Uderzenia ziaren zostawiają skupiska drobnych wżerów i większe odpryski. Suwak określa '
                     'nasilenie śladów po uderzeniach. Pozostają widoczne również po zatrzymaniu pojazdu.'),
    'corrosion': ('Suwak określa, jak duża część brzegów jest narażona na korozję. Przy 0% brzegi '
                  'pozostają bez tego efektu. Wiek osadu na brzegach ustawiasz osobno.'),
    'dents': ('Wybierz liczbę wgnieceń i ich wspólną głębokość w milimetrach. Zero w dowolnym polu '
              'wyłącza wgniecenia. Zwiększenie liczby zachowuje dotychczasowe miejsca na tej samej próbce. '
              'Światło padające z boku uwydatnia kształt wgłębień.'),
    'scratch_age': 'Ślad rozwija się wzdłuż rys i przytarć. '+_RUST_GUIDE,
    'wear_age': 'Osad powstaje tam, gdzie powłoka jest najbardziej wytarta. '+_RUST_GUIDE,
    'sand_age': 'Ślad rozrasta się wokół odprysków po uderzeniach piasku. '+_RUST_GUIDE,
    'dent_age': 'Korozja obejmuje miejsca uderzeń i krawędzie wgnieceń. '+_RUST_GUIDE,
    'fold_age': 'Ślad podąża za zagięciem narożnika w obie strony. '+_RUST_GUIDE,
    'rim_age': 'Osad pojawia się tylko na uszkodzonym odcinku rantu. '+_RUST_GUIDE,
    'edge_age': 'To ustawienie dotyczy wyłącznie odsłoniętych brzegów tablicy. '+_RUST_GUIDE,
    'mud': ('Pokrycie reguluje obszar zabrudzeń. Większa grubość tworzy grudki rzucające cień. '
            'Wilgotność zwiększa połysk. Zabrudzenie pozostaje na tablicy przy jej przesunięciu.'),
    'wet': 'Woda wygładza drobne nierówności i przyciemnia rozproszone odbicie. Połysk zależy od kierunków światła i obserwacji. Krople na szybie ustawia się osobno.',
    'snow': 'Suchy śnieg rozprasza światło. Mokry śnieg jest ciemniejszy i odbija więcej światła kierunkowego.',
    'frost': 'Szron tworzy ziarnisty nalot, który miejscowo osłabia kontrast i ostrość.',
    'ice': 'Lód miejscowo przesuwa obraz i zmienia odbicia. Oznaczenia nadal opisują fizyczne położenie znaków.',
    'camera': ('Warstwa znajduje się przed kamerą. Przy zmianie położenia tablicy pozostaje w miejscu. '
               'Krople załamują światło, śnieg przesłania obraz, szron rozprasza światło, a lód zniekształca obraz.'),
    'lens': ('Załamanie zmienia kierunek próbkowania światła w kropli, odbicia i połyski. '
             'Gęstość deszczu decyduje o liczbie kropel. Widoczność kropli reguluje ich krycie.'),
    'tyndall': ('Efekt uwidacznia smugę światła w deszczu. Potrzebne jest źródło światła. '
                'Zwiększenie rozbryzgu nie zwiększa zamglenia sceny.'),
}

GPU_IN_USE = "GPU jest obecnie używane. Zmiana urządzenia będzie możliwa po zakończeniu bieżącej operacji."
MT_BROWSER = {
    'title': 'Materiał źródłowy MT',
    'xml': 'XML + obrazy', 'ready': 'Zapisane datasety',
    'filter': 'Szukaj:', 'external': 'Wskaż poza listą…',
    'columns': ('Nazwa', 'Obrazy', 'Podział'),
    'split': {'saved': 'Zapisany', 'none': 'Brak', 'partial': 'Niepełny', 'unknown': 'Nie ustalono'},
    'choose_xml': 'Wybierz XML + obrazy', 'choose_ready': 'Wybierz dataset',
    'cancel': 'Anuluj', 'close': 'Zamknij',
    'scanning': 'Odczytywanie paczek…', 'loading': 'Odczytywanie paczki…',
    'checking': 'Sprawdzanie wybranej paczki…',
    'empty': 'Brak paczek w tej lokalizacji. Użyj „Wskaż poza listą…”.',
    'no_match': 'Brak paczek pasujących do wyszukiwania.',
    'select': 'Wybierz paczkę z listy.',
    'preview': 'Podgląd obrazu', 'annotations': 'Oznaczenia',
    'fit': 'Dopasuj', 'previous': 'Poprzedni', 'next': 'Następny',
    'location': 'Lokalizacja', 'images': 'Katalog obrazów',
    'repair': 'Wskaż katalog obrazów…',
    'gesture': 'Rolka: powiększenie · przeciągnięcie: przesunięcie',
    'no_preview': 'Brak dostępnych obrazów do podglądu.',
    'unavailable': 'Pokaż niedostępne',
    'review': 'Sprawdź oznaczenia',
    'review_next': 'Następne oznaczenie',
    'review_image': 'Obraz wymagający sprawdzenia',
}
MIGRATION = {
    "title": "Starszy profil efektów",
    "intro": ("Profil zawiera ustawienia, które nie są już obsługiwane lub zostały zastąpione innymi ustawieniami. "
              "Sprawdź poniższą listę zmian przed utworzeniem nowej wersji profilu. Oryginalny profil pozostanie bez zmian."),
    "columns": ("Dotychczasowe ustawienie", "Nowe ustawienie", "Skutek zmiany"),
    "accept": "Utwórz nową wersję",
}
MIGRATION_FIELDS = {
    "plate_reflect_gradient_strength": (None, "Kierunkowe cieniowanie zastępuje oświetlenie powierzchni."),
    "contour_detection_sensitivity": (None, "Kontury pochodzą z masek znaków."),
    "plate_reflect_curve_strength": ("bend_mm", "Brak przelicznika na mm. Ustaw wygięcie w geometrii."),
    "plate_reflect_glare_strength": ("gloss", "Dawny odblask nie zostanie dodany do połysku."),
    "water_film_strength": ("wet_plate", "Grubość filmu nie określa stopnia zwilżenia."),
    "water_film_lens_strength": ("wet_plate", "Film nie uruchomi dodatkowego załamania światła."),
    "wet_reflection_strength": ("wet_plate", "Zostaną tylko odbicia mokrej powierzchni."),
    "wet_mud_gloss_strength": ("mud_water", "Połysk będzie zależał od wilgotności osadu."),
    "dirt_streak_strength": ("mud_cover", "Nie zostaną dodane osobne smugi."),
    "dirt_flow_strength": ("mud_mm", "Siła strumienia nie określa grubości zabrudzenia."),
    "dirt_flow_points": ("mud_cover", "Liczba grudek nie wyznacza procentu pokrycia."),
    "vehicle_speed": (None, "Siła uderzenia nie wyznacza grubości osadu."),
    "water_film_contour_response": ("wet_plate", "Kontur nie będzie sterował grubością filmu."),
    "water_film_gloss_strength": ("wet_plate", "Połysk wynika z materiału i zwilżenia."),
    "water_film_unevenness": ("wet_plate", "Zwilżenie nie odtwarza nierówności filmu."),
    "dirt_flow_humidity": ("mud_water", "Wilgotność strumienia nie określa wilgotności osadu."),
    "translate_limit": (None, "Ustaw przesunięcie poziome i pionowe w kamerze."),
    "scale_limit": (None, "Ustaw skalę i zakres losowania w kamerze."),
}
