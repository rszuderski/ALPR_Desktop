# Generator tablic — P0/P1

Wejście: **Z4 → PZ1 → Dataset znaków → Generator tablic…**.
W tabeli ustaw liczby baz dla poszczególnych geometrii i rodzajów tablic,
seed oraz sposób doboru. Dwuklik w „Baz” lub „Wyróżniki” edytuje komórkę.
Puste wyróżniki oznaczają podstawowe serie z katalogu.
Cele klas, np. B:20 I:20, dotyczą całego numeru. Tryb zrównoważony czyta tylko
etykiety TRAIN wskazanego rzeczywistego wariantu. Q jest jawnie nieosiągalne.

1. Obejrzyj po kilka numerów każdego typu. Ręczne pole podglądu przechodzi tę
   samą walidację co losowanie i eksport.
2. „Edytuj istniejące efekty…” otwiera używany już edytor MZ. Można wczytać
   jego preset. Parametry losowości są próbkowane przez ten sam mechanizm.
3. „Czyste tablice” określa udział baz eksportowanych bez efektów. Pozostałe
   bazy otrzymują wybraną liczbę wariantów. Liczby kategorii nie zmieniają się
   po cichu w celu uzupełnienia deficytu znaków.
4. „Generuj / wznów” zapisuje partię poza pulą fotografii projektu. Anulowanie
   zachowuje dziennik i kompletne pary; ta sama nazwa/receptura wznawia pracę.
   Opcjonalna publikacja częściowa udostępnia tylko poprawnie zapisane pary.
   Gotowa identyczna partia jest ponownie wykorzystywana.
5. „Dołącz do rzeczywistego TRAIN…” wybiera **gotowy natywny wariant MZ**
   z podziałem. Powstaje nowy wariant; obrazy i etykiety źródłowe oraz VAL/TEST
   zachowują SHA. Wynik otwiera istniejące podsumowanie, przeglądarkę i PZ2.
   Nie jest wykonywany trening.

Podgląd: Tab = baza/efekt, AT = narożniki, AZ = maskowe obwiednie znaków,
GT = tekst. Kółko powiększa, przeciąganie przesuwa, 1:1 pokazuje piksele rastra
MZ. Domyślny podgląd jest wygładzony; „Pikselowy” pokazuje piksele bez
interpolacji. Zoom zawsze korzysta z oryginalnego rastra, nie z poprzedniego
powiększenia. Przełączanie podglądu nie zmienia zapisanych PNG ani receptury.

## Jakość rasteryzacji

Renderer `pl_procedural_ss_v2` domyślnie rysuje wektory w **4×**: 1024×256 px
roboczo → 256×64 px MZ. Dostępne są też 2× i 8×; **1×** zachowuje poprzednią
rasteryzację jako diagnostykę. Ustawienie dotyczy obu wymiarów liniowych.
Rozmiar tensora modelu nadal wynika z kontraktu modelu. Istniejący obszar
roboczy efektów może powiększyć wynik; nie jest zmieniany przez supersampling.

Glify, gwiazdy, PL, symbol zabytku i obramowanie są rysowane z konturów przez
tę samą macierz rektyfikacji MZ. Raster 2080×456 służy wyłącznie dokumentacji
etapu źródłowego; dla 2×/4×/8× nie powiększamy wcześniejszego obrazu 256×64.
Parametry jakości są w recepturze, manifeście i identyfikatorze źródła.

Materiał, relief, światło i pogoda korzystają z istniejącego silnika PZ1.
Silnik przelicza kolejne fazy subpikselowe w jednostkach natywnego rastra MZ,
z tym samym seedem: promienie, ziarno szumu i zasięg rozmycia nie rosną razem
z supersamplingiem. Potem wykonywana jest wspólna geometria obrazu i masek
w wysokiej rozdzielczości, końcowa redukcja oraz zadana degradacja szczegółów.
Fazy i próbki są przetwarzane kolejno; 8× wymaga 64 ocen materiału i jest
wyraźnie wolniejsze od 4×. Kontrola RAM może odmówić zbyt dużego rastra.

Końcowy filtr **INTER_AREA** wybrano po porównaniu rzeczywistych PNG:
zachowuje częściowe pokrycie cienkich kresek, bez obwódek i nieregularności
wprowadzanych przez bezpośrednią redukcję INTER_LANCZOS4. Lanczos pozostaje
wariantem porównawczym API/receptury. Nie dodano wyostrzania ani globalnego
rozmycia. Maski każdego znaku są redukowane osobno przez INTER_AREA; obwiednia
obejmuje piksele o pokryciu co najmniej 1/255. ID klas nie są interpolowane.

Zmiana dotyczy nowych partii. Historyczne obrazy i glify pozostają zachowane;
nowe kontury nie są deklarowane jako dokładniejsze od istniejących źródeł.
Odbiór wizualny operatora pozostaje wymagany przed właściwym treningiem.

Symbol EU/PL ma niezależną wersję `pl_eu_fig8_v2` i SHA zasobu w recepturze.
Wspólny komponent rysuje 12 regularnych, jednakowo zorientowanych gwiazd
oraz PL według rysunku 8. Dokładne pokrycie pikseli dotyczy dekoracji;
glify i maski numeru nie zmieniają się. W rastrze 256×64 gwiazda ma około
2,5×2,6 px, więc część ramion naturalnie zanika. Nie powiększa się symbolu
ani nie wyostrza go niezależnie od obrazu. Do odtworzenia poprzedniego
symbolu służy parametr API `eu_symbol_version="legacy_p1_v1"`; pozostałe
parametry i wersje zasobów muszą odpowiadać historycznej recepturze.

## Kontrakt

* 36 niezmienionych ID klas; 35 generowanych symboli polskiego profilu.
* 14 rodzin zwyczajnych, 5 zabytkowych, 12 indywidualnych.
* Nowe korzenie alpr.procedural_plate_root.v1 mają recepturę, SHA, wersje
  profilu/glifów/renderera i seed. Nie otrzymują SHA fotografii.
* SYNTH_GENERATED i AUG_SYNTH pozostają rozróżnialne. Warianty współdzielą
  base_id/grupę. Nie są ręcznie zatwierdzonym GOLD.
* metadata_manifest.json, augmentation_manifest.json, YOLO i data.yaml
  są natywnymi plikami. procedural_manifest.json dokumentuje recepturę i wynik;
  nie jest drugim rejestrem projektu.
* Efekty MZ działają na wyprostowanej tablicy, przed wspólną geometrią.
  Homografia i krzywizna przekształcają maski znaków oraz raster tym samym
  polem próbkowania. Boxy wynikają z masek, nie z przekształcenia starych AABB.
* Maski opisują powierzchnię znaków. Odblaski, szum, rozmycie, krople i
  refrakcja są efektami wyglądu; nie nadają nowego GT odbiciom znaków.
  Ocena widoczności opiera się na zachowaniu geometrii oraz konserwatywnym
  lokalnym kontraście, nie na niezależnym dowodzie czytelności OCR.
* Przy zbyt małym rozmiarze/kontraście, obcięciu lub braku znaku odrzucana
  jest cała próbka. Pełna referencja jest zachowana; nie usuwa się klasy znaku,
  żeby stał się tłem. Progi i wyniki są zapisane w referencji.
* Native source inventory rozróżnia zdjęcia i korzenie proceduralne.
  Natywne przygotowanie pakietu Workera zachowuje typ źródła i ochronę
  rezerwacji; generator nie uruchamia zdalnych operacji.

API: grammar.plan_numbers przyjmuje histogram TRAIN, cele klasowe,
budżety kategorii i opcjonalnie target_scope="suffix". Wariant ukierunkowany
ma skończony budżet kandydatów; zwraca cele nieosiągalne i niedobory.
batch.generate_batch i batch.compose_train są tymi samymi
funkcjami, których używa GUI.

## Geometrie P1

| geometry | Wymiary [mm] | Rzędy | Rodzaje |
| --- | --- | --- | --- |
| car_single | 520×114 | 1 | ordinary, historic, individual |
| car_double | 305×214 | 2 | ordinary, historic, individual |
| car_reduced | 305×114 | 1 | ordinary, historic |
| motorcycle | 190×150 | 2 | ordinary, historic, individual |
| moped | 140×114 | 2 | ordinary, historic |

Geometria, gramatyka numeru i paleta/dekoracje są osobnymi elementami profilu.
`geometries_pl_p1.json` zapisuje niezależne pozycje i odstępy dla rodzin numerów
z rysunków 10–20 załącznika 12. Wzorzec samochodowy nie jest pomniejszany jako
bitmapa. Litery motocyklowe mają 45 mm wysokości i główny ślad 7 mm,
motorowerowe 30 mm i 5 mm; mają własne szerokości i kontury. Warianty 3/5/8
korzystają z osobnych rysunków. Symbol motocykla pochodzi z rysunku 4.

Zmniejszone zwyczajne i zabytkowe mają jedną literę województwa oraz trzy
znaki pojazdu. Motocyklowe i motorowerowe zwyczajne mają inne rodziny niż
samochodowe. Niedopuszczalne pary są blokowane zarówno w GUI, jak i API.
Nie zmienia to walidatora rzeczywistych, w tym zagranicznych, numerów.

Każdy znak ma indeks pełnego tekstu, `row_index`/`row_position` (od 0) oraz
`reading_row`/`reading_col`/`reading_index` (od 1). Geometria efektów nie zmienia
GT ani tej kolejności. Gwiazdy, PL, ramka i pojazdy nie otrzymują klas MZ.

Przygotowanie rastra pozostaje wspólne z rzeczywistymi wycinkami:
`PlateRectifier.mz_geometry`, profil `mz_rectified_v2`: 256×64 dla jednego
rzędu i 256×128 dla dwóch. To **jawna normalizacja proporcji**, nie odwzorowanie
fizycznego kształtu tablicy. Wymiary fizyczne, raster diagnostyczny, wynik MZ,
obszar efektów i tensor modelu są zapisane oddzielnie. Zachowanie proporcji
fizycznych również w wejściu MZ wymagałoby spójnej zmiany przygotowania realnych
wycinków i Androida; P1 nie wprowadza takiej zmiany do istniejących kontraktów.
Rozmiar tensora oraz letterbox pozostają właściwością wybranego modelu.

Przykład API bez GUI:

```python
from auto_annotation_tool.synthetic_plates.render import render_clean
from auto_annotation_tool.synthetic_plates.batch import generate_batch

sample = render_clean("WI1234", "ordinary", geometry="motorcycle",
                      quality={"supersampling": 4, "downsample": "area"})
result = generate_batch(destination, "P1", {
    "seed": 20261210,
    "entries": [
        {"geometry": "car_double", "category": "ordinary", "count": 2},
        {"geometry": "moped", "category": "historic", "count": 2},
    ],
    "mode": "targeted", "targets": {"C": 4, "Q": 1},
    "clean_percent": 50, "variants": 1,
    "effects": {}, "render_quality": {"supersampling": 4, "downsample": "area"},
})
```

`Q` zostanie wykazane jako nieosiągalne. Wiersze receptury zachowują ustalone
limity, nawet jeśli celu nie da się osiągnąć. Dawne `counts={"ordinary": ...}`
pozostaje zgodnym API dla P0. `profiles.combinations()` zwraca 13 dozwolonych par.
Otwarcie zapisanej partii przywraca proporcje, wyróżniki, seed, efekty i jakość;
wznowienie dodatkowo sprawdza kontekst i identyczność środowiska.

## Opcjonalny renderer i podgląd GPU

`python -m pip install -r requirements-renderer.txt` dodaje tylko ModernGL,
glcontext i triangulację mapbox-earcut. Nie zmienia PyTorch ani OpenCV.
Bez tych bibliotek pozostaje pełna ścieżka CPU.

W istniejącym generatorze wybór urządzenia to Automatycznie / GPU / CPU.
Nazwa rzeczywistego urządzenia OpenGL jest widoczna przy obrazie. W Windows
to sterownik wybiera kartę dla procesu Pythona; samo istnienie CUDA nie oznacza,
że OpenGL używa tej samej karty. Renderery programowe są odrzucane.

Tryb **Wzorzec wektorowy** rasteruje oryginalne kontury w rozdzielczości widoku,
z pokryciem MSAA do 4 próbek. Pokazuje proporcje fizyczne przed normalizacją MZ.
**Render HQ** używa istniejącego bufora roboczego, również po efektach,
przed redukcją i końcową degradacją MZ. Ma geometrię normalizowaną MZ,
nie fizyczne proporcje. Dla świadomej receptury 1×/2× podgląd HQ ma osobny
przebieg 4× z tym samym numerem, seedem i parametrami; jakość zapisu się nie
zmienia. HQ nie powstaje przez powiększenie PNG. Bufory bieżącej receptury
są pamiętane; zoom i zmiana widoku nie obliczają efektów ponownie.
**MZ wygładzony** i **MZ pikselowy** pokazują rzeczywisty raster treningowy.
1:1 zachowuje jego piksele także przy nieparzystym rozmiarze panelu.
Menu przy 1:1 udostępnia 100/200/400/800% oraz przywrócenie zalecanego widoku
bez zmiany receptury. Tab przełącza czysty wzorzec i HQ po efektach, jeżeli
startuje od wektorów. W trybach MZ nadal przełącza rzeczywiste obrazy MZ.
Tk kopiuje gotowy bufor i rysuje adnotacje we właściwej przestrzeni.

Nowe okno: Automatycznie, 4×/AREA, czysty wzorzec wektorowy, Dopasuj.
Otwarcie istniejącej partii zachowuje jej jakość, również 1×; brak pola
jakości w starszej recepturze nadal oznacza dawny tryb 1×. Nie ma globalnej
migracji zapisanych receptur. Prezentacja i widoczność efektu nie są częścią
receptury generowania ani udziału czystych baz w partii.

Automatycznie: wektory/generator wykorzystują sprzętowy OpenGL, natomiast
skalowanie małego MZ wykonuje CPU, ponieważ pomiary wykazały niższy koszt
niż transfer gotowego viewportu z GPU. Jawne GPU wymusza również ten podgląd.
Konteksty są utrzymywane na własnych wątkach i zwalniane przy zamknięciu okna
lub Desktopu. Kolejka podglądu zachowuje tylko ostatnie żądanie. Limit tekstur
i buforów obrazu wynosi 96 MiB na kontekst, bez rezerwowania całej VRAM.

Raster GPU ma własny identyfikator `pl_opengl_v1`, zapisuje urządzenie,
sterownik OpenGL i wersje zależności. Wersja zasobu UE/PL pozostaje niezależna.
Partia ustala backend raz; błąd lub niezgodność przy wznowieniu nie przełącza
jej po cichu na CPU. Anulowanie i istniejący dziennik wznowienia pozostają
aktywne. Backend można wybrać bez GUI przez `config['backend']='gpu'`
(lub `auto` / `cpu`) w `generate_batch`. Brak wyboru w dotychczasowym API
zachowuje CPU. Do wielu pojedynczych próbek użyj jednego `create_backend`
z `synthetic_plates.backend`, przekazuj go do `render_clean` / `with_effects`
i wywołaj `close()` w `finally`, na tym samym wątku.

GPU wykonuje rasteryzację konturów i masek oraz redukcję czystych baz. Dla
efektów przyspiesza wspólną krzywiznę i homografię; materiał, relief, światło,
pogoda, szum i degradacja nadal używają istniejącego silnika CPU w natywnych
jednostkach MZ. Dla samej homografii bez krzywizny pozostaje szybkie OpenCV.
Nie powstał drugi silnik efektów. Modalny edytor efektów zachowuje renderer
referencyjny CPU; podgląd wybranego presetu w generatorze i zapis partii używają
wybranego backendu. Nie deklaruje się zgodności bajtowej CPU/GPU: kryterium
porównania to zgodna geometria źródłowa i najwyżej 1 piksel różnicy ramki oraz
jednopikselowy pas różnic konturu MZ. Maski znaków są oddzielne; ID klas nie
są interpolowane.

## Zakres materiału

Realistyczne sceny MT nie są udostępnione. Nie wprowadzono opcjonalnej zielonej
palety ani odmian tymczasowych, dyplomatycznych i profesjonalnych.
Profil jest modelem wyglądu, nie produkcją
tablic drogowych; kontury wymagają oceny operatora, a wpływ syntetyków na
generalizację wymaga osobnego eksperymentu na realnym VAL. Warunki prawne,
źródła i ograniczenia glifów opisuje assets/NOTICE.md.

Nie modyfikuje to gramatyki realnego GT ani OCR. Zbiory chronione i modele
pozostają bez zmian. Partia mająca tylko TRAIN wymaga rzeczywistego VAL do
treningu/oceny. Wznowienie wymaga tych samych bibliotek i receptury; nie
deklaruje się identycznej rasteryzacji między różnymi backendami.
