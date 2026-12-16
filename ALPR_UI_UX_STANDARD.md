# ALPR Desktop — globalny standard UI/UX

**Wersja 1.2 — 13.12.2026**
**Zmiana względem 1.1:** obowiązkowa, płynna i kontekstowa obsługa przewijania (§4.2), wraz z kryteriami odbioru. Zachowano wszystkie wymagania wersji 1.1, w tym obowiązkową siatkę sekcji (§4.1).\
**Uzupełnienie v1.2 — 15.12.2026:** na polecenie operatora doprecyzowano priorytet proporcji, wyrównania okien, sekcji i przycisków, pełnej czytelności tekstów oraz oszczędnego copy (§4.3).\
**Przeznaczenie:** dokument nadrzędny do umieszczenia w repozytorium i stosowania przez wszystkich agentów rozwijających ALPR Desktop.\
**Zakres:** cała aplikacja desktopowa, Z1–Z5, menu, paski narzędzi, konfiguratory, dialogi, podglądy, raporty ekranowe, komunikaty, pomoc oraz nowe funkcjonalności. Standard nie nakazuje jednorazowej migracji istniejących widoków. Nie obejmuje automatycznie aplikacji Android.

## 1. Zasady nadrzędne

1. ALPR Desktop jest jednym produktem. Moduły zachowują wspólny język, stylistykę, hierarchię i sposób obsługi.
2. Jedno pojęcie — jedna nazwa — jedno spójne objaśnienie. Nie stosować synonimów dla tego samego elementu funkcjonalnego tylko w celu urozmaicenia tekstu.
3. Operator powinien rozumieć działanie programu bez znajomości jego kodu, kontraktów, identyfikatorów wewnętrznych lub algorytmów pomocniczych.
4. Interfejs prezentuje rzeczywisty proces pracy. Nie jest listą dostępnych funkcji ani odwzorowaniem struktury kodu.
5. Każde pole, przycisk i status mają określoną odpowiedzialność. Nie powielać tych samych ustawień bez jednoznacznego współdzielenia ich stanu.
6. Poprawność funkcjonalna, zrozumiałość języka i profesjonalny wygląd są równorzędnymi warunkami odbioru.
7. Agent implementuje zatwierdzony projekt. Nie jest uprawniony do samodzielnej zmiany zatwierdzonych tekstów, layoutu, ikon, kolorów lub mechaniki. Brakujący tekst lub istotną decyzję projektową zgłasza jako propozycję do akceptacji. Nie przedstawia propozycji jako zatwierdzonej.
8. Zachowywać dobrze działające elementy. Harmonizacja nie jest pretekstem do przebudowy całego ekranu, zmiany workflow lub osłabienia zabezpieczeń.

## 2. Słownik i reguły języka

Poniższe reguły są wspólne dla programu. Szczegółowe, już zatwierdzone copy PZ1 zachować, chyba że operator zatwierdzi jego konkretną zmianę. Dla pozostałych modułów należy najpierw ustalić rzeczywiste znaczenie lokalnych pojęć. Nie wykonywać globalnego wyszukiwania i zastępowania słów w ciemno.

| Pojęcie | Preferowane określenie w UI | Rozróżnienie / czego unikać |
|---|---|---|
| Ogólna jednostka materiału wizualnego | Obraz | Nie zastępować zamiennie przez zdjęcie, fotografię, raster |
| Obraz rzeczywiście pochodzący z aparatu | Obraz z fotografii; fotografia, gdy mowa o pochodzeniu | Fotografia nie jest nazwą każdego obrazu |
| Materiał, z którego powstaje nowy obraz | Obraz źródłowy | Nie nazywać bez wyjaśnienia bazą, rodzicem, wsadem |
| Tworzenie dodatkowych wersji obrazów | Augmentacja | Nie używać zamiennie przeróbki, degradacji, generacji tablic |
| Zmiana wyglądu obrazu | Efekty obrazu | Odróżnić od oceny jakości |
| Tablice wygenerowane przez program | Tablice proceduralne | Przy pierwszym użyciu objaśnić znaczenie; nie mieszać z rzeczywistymi wycinkami |
| Materiał proceduralny bez dodatkowych efektów | Tablice bez efektów | Nie nazywać oryginałami ani „czystymi tablicami” |
| Materiał proceduralny z efektami | Tablice z efektami | Nadal materiał proceduralny |
| Dodatkowe wersje rzeczywistych wycinków | Augmentacje wycinków | Nie przedstawiać jako nowych numerów wygenerowanych proceduralnie |
| Kompletny zestaw danych do treningu i oceny | Dataset | Istniejąca nazwa produktu i etykieta „Skład datasetu”; „zbiór TRAIN/VAL/TEST” dla części datasetu; nie używać „populacji” w zwykłym UI |
| Rozdzielenie danych według roli | Podział danych | Doprecyzować, czy chodzi o źródło, prognozę czy zapisany skład |
| Weryfikacja poprawności i kryteriów przyjęcia | Kontrola jakości | Nie używać skrótu QC ani nie utożsamiać kontroli z efektami |
| Oznaczenia czterech narożników tablicy | Oznaczenia narożników | Nie używać „keypointów” w podstawowej pomocy |
| Liczebność obrazów | Liczba obrazów; Do dodania | Nie używać budżetu, N, limitu bez podania czego dotyczy |
| Liczebność znaków | Wystąpienia znaków | Nie mylić z liczbą obrazów |
| Zwiększanie liczby przykładów wskazanych klas | Równoważenie klas | Wyjaśnić czy zadawany jest przyrost czy wartość docelowa; nie sugerować zmian znaków w istniejących obrazach |

Skróty właściwe dla dziedziny (MT, MZ, YOLO Pose, YOLO Detect, TRAIN, VAL, TEST, GT, IoU, CER) mogą zostać, gdy są potrzebne i mają spójne objaśnienie. Nie tłumaczyć identyfikatorów modelu ani formatu danych na przypadkowe synonimy. Znaczenie innych terminów domenowych Z1–Z5 wymaga zatwierdzenia po inwentaryzacji.

**Copy:** krótkie zdania, konkretne czasowniki, konsekwentna bezosobowa lub neutralna forma. Etykieta nazywa obiekt lub ustawienie, przycisk czynność. Komunikat podaje, co się stało, dlaczego i co można zrobić. Nie pisać „Sprawdzamy obraz”, jeżeli nie wskazano zakresu sprawdzenia. Nie deklarować wykrywania, OCR, kontroli czytelności lub poprawności anotacji ponad to, co potwierdza kod. Szczegóły algorytmiczne trafiają do rozwijanej części technicznej, a nie do podstawowego objaśnienia.

## 3. Globalny katalog tekstów i pomocy

Jedno logiczne źródło zatwierdzonych tekstów, z możliwością wydzielenia katalogów modułów w ramach wspólnego mechanizmu. Wykorzystać istniejące `z4_pz1_copy.py`, katalog pomocy i komponenty projektu; nie tworzyć równoległego systemu tylko po to, aby spełnić nazwę architektury. Ścieżki docelowe ustalić po przeglądzie repozytorium. Katalog PZ1 może pozostać lokalny do czasu kontrolowanej migracji.

Rekord pomocy powinien łączyć stabilny identyfikator, kontekst i tekst etykiety, tytuł pomocy, krótką podpowiedź, właściwe objaśnienie, identyfikator ilustracji i znaczenie ikony. Teksty dynamiczne mają nazwane parametry, jawne jednostki i warianty stanów (brak danych, zero, plan, wynik, błąd). Nie składać przypadkowych zdań z urywków komunikatów technicznych. Katalog ma rozróżniać treści zaakceptowane od propozycji; nie zamieniać tych drugich na działające copy bez zgody.

### 3.1. Tytuły pomocy

- **Tytuł pomocy musi być identyczny z etykietą, której dotyczy.** Tytuł paska okna i wewnętrzny nagłówek korzystają z tej samej wartości. Nie redagować ich oddzielnie.
- Jeżeli pomoc dotyczy sekcji, wykorzystać nazwę sekcji bez numeracji porządkowej. Jeżeli dotyczy konkretnego pola, wykorzystać etykietę pola. Dopuszczalne rozróżnienie kontekstu w treści pod tytułem, nie zmiana nazwy pojęcia.
- Akcje pokazujące konkretne dane, np. „Szczegóły datasetu…”, nie są ogólną pomocą. Zachowują właściwy typ kontrolki.

| Etykieta | Tytuł pomocy |
|---|---|
| Materiał źródłowy | Materiał źródłowy |
| Podział danych | Podział danych |
| Przygotowanie obrazów | Przygotowanie obrazów |
| Efekty obrazu | Efekty obrazu |
| Dobór materiału | Dobór materiału |
| Równoważenie klas | Równoważenie klas |
| Kontrola jakości | Kontrola jakości |
| Skład datasetu | Skład datasetu |

To wzorce. Jeśli aktualna zatwierdzona etykieta ma inną postać, najpierw ujednolicić decyzję w katalogu, a nie zmieniać tylko tytułu dialogu.

### 3.2. Zawartość pomocy

Pomoc odpowiada na pytania: co robi funkcja, po co się jej używa, jaki wynik lub zmianę można zobaczyć. Jeżeli pojęcia nie można wyjaśnić samym krótkim zdaniem, użyć rzeczywistego przykładu graficznego z programu. Dla trudnych parametrów pomiarowych i operacji wizualnych ilustracja jest obowiązkowa. Dla prostego wskazania ścieżki lub stanu nie dodawać grafiki dla dekoracji.

Wzorzec karty: tytuł → krótkie objaśnienie → przykład z podpisami → znaczenie wyniku → opcjonalne „Szczegóły metody pomiaru”. Ta ostatnia sekcja jest rozwijanym wierszem z oficjalną ikoną chevron, nie przyciskiem wyglądającym jak akcja przetwarzania. Ikona zamknięcia w spójnym miejscu; obsługa Escape i klawiatury; przewijana treść przy niedostatecznej wysokości, zamknięcie zawsze dostępne. Nie tworzyć zbędnych wielopoziomowych modalnych okien.

Przykłady: obraz przed i po efekcie, rzeczywiste maski znaku, oznaczenia przed i po przekształceniu, faktyczna tabela liczebności. Grafika edukacyjna musi być podpisana jako przykład. Dane diagnostyczne muszą pochodzić z rzeczywistego silnika. Zmiana progu jakości nie może zmieniać obrazu; pokazuje zmianę oceny tej samej próbki. Pomoc nie może generować produkcyjnych danych ani modyfikować ustawień. Zasoby lokalne, z udokumentowanym pochodzeniem i prawem użycia, nie włączać ich do danych treningowych.

## 4. Standard wizualny i interakcji

Zachować natywną stylistykę ALPR Desktop, aktualne motywy, font i istniejące dobre układy. Nie wprowadzać nowej palety, gradientów, cieni, dekoracji, przypadkowych ramek lub niestandardowych rysowanych ikon. Wartości poniżej są referencyjne przy 100% skali; rzeczywiste natywne metryki mogą się nieznacznie różnić. Skalować dokładnie raz.

| Element | Standard |
|---|---|
| Siatka | 4 px; wnętrze sekcji i odstęp między sekcjami ok. 12 px; między kontrolkami ok. 8 px; ikona–tekst ok. 6 px |
| Przyciski | W grupie wspólna wysokość 32–36 px, równa szerokość dostosowana do najdłuższej etykiety; nie ściskać tekstu |
| Pola | Wspólne osie i geometria; pola liczebności referencyjnie 92 px, z miejscem na rzeczywisty zakres; liczby do prawej |
| Tabele | Równe wiersze, czytelne nagłówki, wartości liczbowe do prawej, przewidywalna kolejność kolumn, rozróżnienie zera i braku informacji |
| Sekcje | Konsekwentne nagłówki, marginesy, ramki; proporcjonalne wykorzystanie przestrzeni bez sztucznego rozciągania kontrolek |
| Typografia | Istniejący font; czytelna hierarchia tytułu, nagłówka, etykiety i opisu; nie zmniejszać fontu, aby ukryć problem układu |
| Status | Ikona + tekst, nie sam kolor; stan nie jest akcją; nie pokazywać sukcesu, gdy wynik jest nieznany |
| Główna akcja | Przewidywalna lokalizacja, wyraźnie odróżniona od konfiguracji i pomocy; widoczna przy przewijaniu, gdy pozwala na to układ modułu |
| Dialogi | Spójna kompozycja nagłówka, zawartości i akcji; mieszczą się na ekranie, obsługują klawiaturę, fokus i anulowanie |
| Motywy i DPI | Jasny/ciemny, stany aktywny/nieaktywny/fokus; brak ucinania, nakładania i zbędnych pustych obszarów; sensowny fallback dla małych okien |

PZ1: lewy selektor MT/MZ pozostaje wzorcem zachowanego dobrego elementu. Materiał źródłowy u góry, przygotowanie i skład obok siebie (referencyjnie ok. 58/42), układ pionowy przy wąskiej przestrzeni, status i główna akcja poza przewijaną treścią. Nie narzucać proporcji PZ1 innym modułom o odmiennym zadaniu. Przed zmianą dowolnego istniejącego layoutu pokazać operatorowi wzorzec oraz ograniczony zakres różnic.

### 4.1. Spójna siatka sekcji — warunek odbioru całej aplikacji

Reguła dotyczy Z1–Z5, menu i pasków narzędzi w zakresie ich grup, wszystkich formularzy, konfiguratorów, okien pomocy, tabel, podglądów i dialogów. Jest obowiązkowa dla nowego UI oraz zmienianych widoków. Nie ogranicza się do PZ1.

**Każda sekcja ma świadomie zaprojektowaną siatkę. Jeżeli nagłówki sugerują kolumny, odpowiadające im dane i kontrolki muszą rzeczywiście zajmować te kolumny.** Wspólne osie mają wynikać z kompozycji, a nie z przypadkowej szerokości etykiet, osobnych ramek, liczby znaków lub ręcznych przesunięć.

- Grupować elementy według funkcji. Ustalić wspólny lewy margines, szerokość kolumn etykiet, osi pól, ikon informacji i akcji. Nagłówki wyrównać do właściwych kolumn; liczby i odpowiadające im nagłówki wyrównywać konsekwentnie. Pole i przycisk dotyczące tej samej funkcji pozostają obok siebie.
- Powtarzalne wiersze mają jedną geometrię: wspólne osie, jednakową wysokość kontrolek w grupie, regularny odstęp pionowy i poziomy. Rozmiary akcji w grupie dobrać do najdłuższej zatwierdzonej etykiety, z uwzględnieniem ikony, motywu i DPI. Nie rozciągać pojedynczych przycisków tylko dlatego, że wolne miejsce jest dostępne.
- Dalsze wiersze formularza nie mogą tracić wyrównania po zakończeniu części tabelarycznej. Radiobuttony, statusy i objaśnienia umieszczać w przypisanych wierszach siatki lub w wyraźnie oddzielonej podsekcji. Opisy odnoszące się do całej grupy mogą celowo zajmować kilka kolumn (`columnspan`) ze wspólnymi marginesami; nie należy na siłę upychać całej pomocy w komórkach tabeli. Dopuszczalne są logiczne siatki zagnieżdżone, jeśli zachowują czytelną hierarchię i wspólne osie. Nie narzucać identycznych kolumn wszystkim sekcjom programu.
- Informacje o stanie są tekstem i, gdy potrzebna, ikoną; pomoc — dyskretną ikoną. Nie używać pustych przycisków, sztucznych etykiet ani dekoracji do wypełnienia kolumn. Nie zmieniać zatwierdzonego copy tylko dla uzyskania równej szerokości.
- Przy ukrywaniu lub dezaktywacji pól, zmianie trybu, rozszerzaniu tekstu, zmianie motywu i DPI zachować osie pozostałych elementów. Przy wąskim oknie zastosować zaplanowane przejście do układu pionowego albo przewijanie; nie zmniejszać fontów i nie dopuścić do obcinania opisów, nagłówków i akcji. Wolna przestrzeń jest dopuszczalna, jeżeli wynika z czytelnej kompozycji; nie może rozdzielać logicznie związanych kontrolek.
- W istniejącym Tkinter/ttk preferować współdzielone ramki `grid`, `grid_columnconfigure`, spójne `sticky`, `padx`, `pady`, właściwe `weight` i `columnspan`, a w uzasadnionych grupach `uniform`. Można zachować inne poprawne mechanizmy layoutu. Nie mieszać `pack` i `grid` w jednym rodzicu. Nie tworzyć nowego frameworka ani nie narzucać globalnego układu pikselowego `place`. Skorzystać z istniejących komponentów i metryk motywu.

**Wzorzec MT/PZ1:** jeden wiersz z nagłówkami Metoda / Nowe obrazy / Efekty oraz odpowiadające im kontrolki i ikona pomocy. Wybór sposobu użycia TRAIN poniżej ma własne wyrównane wiersze; stan konfiguracji i objaśnienia można pokazać w oddzielonym bloku na pełną szerokość, zakotwiczonym w tej samej siatce. Nie dodawać nowych nazw pól ani akcji bez akceptacji. Ten wzorzec nie jest poleceniem kopiowania identycznego formularza do innych modułów.

**Odbiór:** ocena zrzutu normalnej aplikacji i kontrola geometrii muszą się uzupełniać. Dla każdej zmienionej grupy sprawdzić współrzędne wspólnych osi i rozmiary porównywalnych kontrolek w tym samym układzie odniesienia; różnice wynikające z natywnej ramki lub skalowania opisać, nie uznawać automatycznie za błąd. Sprawdzić również długie komunikaty, widok pusty/wypełniony, aktywny/nieaktywny, przełączenia trybu, oba motywy, rozmiary i skale z §7. Raport ma wskazać konkretne uchybienia i ich usunięcie. Sam brak nakładania i mieszczenie się elementów na ekranie nie wystarczają do pozytywnego odbioru. Ostateczna ocena należy do operatora.

### 4.2. Przewijanie i obsługa rolki — warunek odbioru całej aplikacji

Przewijanie jest elementem ergonomii, a nie wyłącznie dostępnością paska przewijania. Dotyczy wszystkich modułów Z1–Z5, formularzy, inspektorów, konfiguratorów, tabel, list, instrukcji, okien pomocy i podglądów. Wymagania obowiązują nowe oraz modyfikowane widoki. Wcześniejsze widoki harmonizować etapami, bez globalnego zastępowania obsługi myszy w ciemno.

**Przewijanie ma być płynne, proporcjonalne, przewidywalne i responsywne.** Rolka działa nad całą właściwą powierzchnią przewijanego obszaru, także nad jego zwykłymi etykietami, polami i przyciskami, bez konieczności celowania w pasek ani wcześniejszego kliknięcia tła.

| Kontekst | Obowiązujące zachowanie |
|---|---|
| Formularz, inspektor, pomoc, instrukcja | Pionowe przewijanie właściwego obszaru pod kursorem. Nagłówki, status i główne akcje pozostają dostępne zgodnie z layoutem. |
| Zagnieżdżone obszary | Pierwszeństwo ma najbardziej wewnętrzny obszar pod kursorem, który obsługuje dane działanie. Jedno zdarzenie nie przesuwa dwóch obszarów. Na granicy ewentualne przekazanie do rodzica jest jednoznaczne, bez skoku lub podwójnego przesunięcia; w oknie modalnym nie przewijać tła. |
| Tabela / lista / otwarta lista rozwijana | Przewijanie ich treści, z zachowaniem natywnego wyboru, fokusu i skrótów. Przy liście rozwijanej zamkniętej nie zmieniać wyboru przez przypadkowe przewijanie formularza. |
| Pole liczbowe, suwak, zamknięta lista wyboru | Samo położenie kursora nie może powodować zmiany parametru podczas przewijania formularza. Ewentualna świadoma obsługa parametru rolką wymaga osobnego, jawnego trybu lub gestu, zgodnego z zaakceptowaną mechaniką. Zachować edycję kliknięciem i klawiaturą. |
| Podgląd obrazu i narzędzia robocze | Zachować istniejące celowe powiększanie/pomniejszanie oraz właściwe gesty podglądu; nie zamieniać ich na przewijanie formularza. Nie zmieniać danych obrazu, anotacji ani skrótów. |
| Pasek przewijania | Położenie odpowiada rzeczywistej widocznej treści. Przeciąganie działa bez opóźnienia i nie walczy z animacją rolki. Ukrycie paska przy braku przepełnienia nie może zmieniać wartości ani położenia pozostałych kontrolek. |

**Płynność i bezpieczeństwo obsługi:**

- Pierwsza reakcja na rolkę jest widoczna niezwłocznie. Kolejne przesunięcia są proporcjonalne do rzeczywistej liczby impulsów. Obsługiwać szybkie i wolne ruchy, odwrócenie kierunku oraz, o ile urządzenie dostarcza takie zdarzenia, małe przyrosty rolki lub touchpada. Nie gubić drobnych przyrostów przez przedwczesne zaokrąglanie ani wymuszać pełnej strony na jeden impuls.
- Dla przewijanych powierzchni formularzy i Canvas dążyć do przesunięć pikselowych lub niewielkich kroków, z krótkim wygładzaniem, jeżeli daje ono poprawę. Bez długiego bezwładu, kolejki animacji, odbijania na końcach, migotania, skakania do początku i animowania nieprzewijanej treści. Dla natywnych tabel dopuszczalny jest regularny ruch wierszami; nie przebudowywać ich na Canvas tylko w celu uzyskania animacji.
- Szybka zmiana kierunku natychmiast aktualizuje przewijanie. Na granicach zawartości zatrzymanie jest przewidywalne. Przeciągnięcie paska, zmiana zakładki, zamknięcie dialogu lub zniszczenie kontrolki nie pozostawia opóźnionych operacji. Po zmianie kategorii zachować dotychczasowe uzasadnione zachowanie położenia; nie przywracać go samoczynnie w reakcji na każde odświeżenie tekstu.
- Przewijanie nie wywołuje zmiany efektu, ponownego renderowania podglądu, losowania próbki, inferencji, zapisu profilu ani przebudowy całego formularza. Nie blokuje nawigacji klawiaturą i nie powoduje niezamierzonego przejęcia fokusu.
- Zachować responsywność na słabszej maszynie. Płynność nie uzasadnia dodawania nowej biblioteki UI, wątku renderującego, kontekstu GPU ani kosztownego odświeżania. Gdy płynna animacja nie jest praktyczna, pierwszeństwo ma regularne, lekkie i responsywne przewijanie.

**Zasady implementacji:** przed zmianą rozpoznać istniejące powiązania zdarzeń myszy, komponenty przewijania (w tym `web_slim_scrollbar.py`, istniejące ramki, Canvas, Treeview, Text i mechanizmy zoomu) oraz zasady fokusu/modalności. W miarę możliwości użyć jednego współdzielonego, lekkiego mechanizmu kierowania zdarzeń i normalizacji impulsów, ze specyficznymi adapterami dla istniejących kontrolek. Nie dodawać niezależnego globalnego `bind_all` do każdego okna ani nie usuwać cudzych powiązań przez bezwarunkowe `unbind_all`. Jedno zdarzenie ma jednego właściciela. Jeżeli potrzebne jest wygładzanie w Tk, stosować ograniczoną, anulowalną pracę pętli zdarzeń; nie wykonywać blokujących opóźnień ani dublować kolejnych animacji. Jednostki i skalowanie DPI muszą być spójne. Szczegóły implementacji potwierdzić na aktualnej wersji Tk i Windows w projekcie, nie zakładać działania na podstawie samego kodu.

**Odbiór:** sprawdzić rzeczywiste przewijanie w `main.py`, przy kursorze nad tłem, etykietą, polem, suwakiem, listą i podglądem; krótkie, szybkie i naprzemienne ruchy, końce zawartości, zagnieżdżenia, okna modalne, przeciąganie paska i zamykanie okna w trakcie ruchu. Porównać wartości ustawień przed i po przewijaniu. Sprawdzić brak podwójnej obsługi, brak dodatkowego renderowania i brak opóźnionych callbacków po zamknięciu. Oba motywy, rozmiary i skale z §7; rozróżnić testy syntetycznych zdarzeń od próby fizyczną rolką i touchpadem. Zrzut końcowy nie dowodzi płynności: potrzebny krótki zapis ekranu lub sekwencja pomiarów ruchu, a ostatecznie ocena operatora na rzeczywistym urządzeniu. Brak sprzętu do próby touchpadem jawnie oznaczyć jako niezweryfikowany.

### 4.3. Proporcje, dopracowanie układu i oszczędność treści — warunek odbioru

**Przede wszystkim proporcje.** Okna, sekcje, listy, podglądy, pola i przyciski mają tworzyć świadomie skomponowany, czytelny układ. Samo zmieszczenie kontrolek lub brak ich nakładania nie oznacza poprawnego look & feel. Wymagania dotyczą wszystkich nowych i zmienianych widoków ALPR Desktop, a nie tylko PZ1.

- **Miejsce odpowiada znaczeniu.** Najwięcej użytecznej przestrzeni otrzymuje główna czynność i jej materiał. W przeglądarce obrazów podgląd musi pozwalać ocenić materiał już podczas wyboru; rozbudowana tabela, nagłówek lub objaśnienia nie mogą sprowadzać obrazu do dekoracyjnej miniatury. Proporcje sekcji dobierać do zadania i rzeczywistej zawartości. Nie narzucać jednakowych szerokości wszystkim sekcjom ani jednego podziału procentowego całej aplikacji.
- **Wspólne osie i dopasowane grupy.** Wyrównywać nagłówki, treści, pola oraz akcje zgodnie z §4.1. Porównywalne przyciski w jednej grupie mają wspólną wysokość i szerokość dostosowaną do najdłuższej etykiety, ikony i aktualnej skali. Zachować regularne odstępy; nie rozciągać pojedynczego przycisku na całą sekcję tylko po to, aby wypełnił miejsce. Różnice rozmiaru między grupami muszą wynikać z ich funkcji.
- **Pełna czytelność.** Nie ucinać etykiet, nagłówków, tekstów przycisków, statusów ani istotnych wartości. Nie zmniejszać fontu, aby ukryć problem geometrii. Stosować zawijanie, zmianę układu lub właściwe przewijanie. Długie ścieżki i identyfikatory techniczne umieszczać w dostępnych szczegółach lub przewijanych polach umożliwiających odczyt i skopiowanie całości; nie pozwalać im zdominować głównego widoku. Skrócona nazwa na liście wymaga widocznej pełnej nazwy wybranej pozycji w szczegółach. Podpowiedź nie zastępuje czytelnej etykiety przycisku.
- **Tylko potrzebne copy.** Nie zajmować miejsca powtórzonymi tytułami, opisem oczywistego działania przycisku, instrukcjami bez związku z bieżącym stanem ani diagnostyką implementacji. Podstawowy widok zawiera informacje potrzebne do wyboru i następnej czynności. Dłuższa pomoc, historia i dane techniczne pozostają dostępne na żądanie. Komunikat o błędzie lub braku danych musi nadal podawać przyczynę i możliwy następny krok.
- **Bez przypadkowej pustki.** Odstępy mają porządkować treść, a nie rozdzielać powiązane elementy lub sztucznie powiększać okno. Nie tworzyć pustych kolumn, nadmiernych marginesów i sekcji rozciągniętych bez celu. Wolne miejsce przeznaczać przede wszystkim na materiał roboczy. Przy małym oknie lub większej czcionce najpierw ograniczać pomocnicze elementy, zmieniać kompozycję albo udostępniać przewijanie; nie odbierać czytelności podglądowi i głównej akcji.
- **Podgląd zgodny z wyborem (WYSIWYG).** Pokazywać rzeczywisty, aktualnie wskazany materiał i jego oznaczenia. Podgląd, podstawowe liczby, stan podziału oraz zatwierdzany wybór muszą odnosić się do tej samej paczki. Po zmianie pozycji nie prezentować poprzedniego obrazu jako nowego. Zoom i przesuwanie zmieniają widok, nie materiał ani wybór. Widok demonstracyjny nie jest dowodem działania wdrożonej przeglądarki.

**Odbiór:** ocenić proporcje całego okna i każdej grupy, wspólne osie, równe rozmiary porównywalnych akcji, pełne teksty oraz uzasadnienie zajmowanej przestrzeni. Sprawdzić pusty i wypełniony widok, długie nazwy i komunikaty, rozwinięte szczegóły, zmianę rozmiaru, oba motywy i skale z §7. Zrzuty rzeczywistej aplikacji i pomiary geometrii uzupełniają się; ani same testy, ani sam brak kolizji nie wystarczają do pozytywnej oceny wizualnej. Ostateczny odbiór wyglądu, proporcji i wygody należy do operatora.

## 5. Ikonografia i klasy elementów

Korzystać z istniejącego IconManagera oraz oficjalnych zasobów Lucide. Według raportu `PZ1_STANDARD_UI_I_POMOC_GRAFICZNA_20261213_RESULT.md` użyto Lucide 1.88.0; przed integracją potwierdzić wersję w aktualnym lokalnym rejestrze zasobów. Zachować przypiętą wersję, kształty, licencje i pochodzenie. Nie mieszać bibliotek, nie rysować ikon, nie zastępować ich emoji ani znakami fontu. Wykorzystać istniejące cache, zasoby lokalne i mechanizm motywów, bez nowego ciężkiego renderera.

| Typ | Wygląd i zachowanie |
|---|---|
| Informacja przy polu | `info`, ok. 16 px, bez ramki akcji; krótka podpowiedź i pomoc na kliknięcie, Tab, Enter/Spacja |
| Ogólna pomoc | Oficjalna ikona pomocy z aktualnego zestawu; ta sama stylistyka, tytuł zgodny z sekcją |
| Stan | `lock`, `circle-check`, `circle-x`, `triangle-alert` z tekstem; nieklikalny, ewentualnie podpowiedź |
| Akcja pomocnicza | Ikona 18–20 px i tekst, gdy potrzebne; np. `folder-open`, `eye`, `sliders-horizontal`, `shield-check` |
| Główna akcja | Zrozumiały tekst, spójny styl głównej akcji; nie zastępować samą ikoną |
| Rozwijanie objaśnień | `chevron-down`/`chevron-up`, bez wyglądu przycisku przetwarzania |

Dyskretny obszar trafienia ikony informacji co najmniej 24×24 logiczne px. Dostępny opis znaczenia i widoczny fokus. Ikony nie mogą zaciemniać funkcji ani być dekoracją w każdym wierszu. Sprawdzać lokalne zasoby i licencję także w pakiecie aplikacji, jeśli dany zakres dotyczy pakowania.

## 6. Zasady prezentowania wyników i diagnostyki

- Rozróżniać materiał źródłowy, plan, prognozę, faktyczny zapis i historię operacji. Liczby o różnym znaczeniu nie mogą mieć tego samego nieobjaśnionego nagłówka.
- Nie mylić pochodzenia obrazu z jego wyglądem. Tablica proceduralna bez efektów nie jest oryginałem rzeczywistym. Niezidentyfikowane pochodzenie pozostaje nieznane.
- W PZ1 zachować uzgodniony bilans: `Przed / Do dodania / Maks. / Zapisano`, z objaśnieniem zależnym od stanu. Podział źródła i proporcje po augmentacji to różne informacje. Zamrożone VAL/TEST nie zmieniają się tylko dlatego, że zmienia się TRAIN.
- Kontrola jakości pokazuje pomiar, wymaganie i decyzję. Decyzja pochodzi z właściwego algorytmu, nie z zaokrąglenia wyświetlanego pomiaru. Jeśli wartości po zaokrągleniu wyglądają identycznie, a decyzja zależy od dalszych cyfr, pokazać więcej cyfr lub wyjaśnienie różnicy. Nie zmieniać silnika, aby dopasować go do tekstu.
- Opis kontroli musi mieć potwierdzenie w rzeczywistym kodzie. W szczególności kontrola techniczna anotacji nie jest automatycznie pomiarem trafności detekcji ani oceną czytelności przez człowieka.
- Logi techniczne mogą zachować precyzyjne identyfikatory i żargon niezbędny do diagnostyki. UI pokazuje zrozumiały komunikat i, gdy potrzeba, pozwala otworzyć szczegóły. Nie ukrywać błędów ani zmieniać wyjątków na sukces.

## 7. Zarządzanie zmianami i odbiór

1. Przed zmianą ustalić aktualny stan lokalny. Zinwentaryzować dany widok, istniejące komponenty i copy; wskazać prawdziwe zachowanie funkcji.
2. Przedstawić do akceptacji operatora tylko niezbędne nowe teksty, semantykę i zmiany kompozycji. W tabeli podać identyfikator, miejsce, tekst obecny, tekst proponowany i powód; powiązać ilustrację i ikonę.
3. Po akceptacji zmienić katalog i wykorzystać wspólny komponent. Nie dodawać równoległej implementacji bez uzasadnienia i zgody. Zachować dotychczasowe mechanizmy, formaty i dane.
4. Weryfikować zarówno testy, jak i rzeczywisty GUI uruchamiany przez `main.py`. Porównywalne zrzuty przed/po; normalny widok i istotne stany, jasny/ciemny motyw, 1366×768 oraz maksymalizacja, skala 100/125/150% w miarę możliwości. Rozróżniać skalę Tk od rzeczywistego DPI systemu. Testować nawigację klawiaturą i anulowanie.
5. Sprawdzić zgodność siatki sekcji i wyrównań z §4.1, przewijanie i obsługę rolki z §4.2 oraz proporcje, czytelność i oszczędność treści z §4.3. Raportować dokładny zakres testów, błędy bazowe, ograniczenia i odstępstwa. Nie nazywać testów kierunkowych kompletnym odbiorem całej aplikacji.
6. Odbiór wizualny i językowy wykonuje operator. Agent nie zatwierdza samodzielnie ergonomii ani zmiany copy. Nie publikować zmian, gdy nie ma osobnej zgody.

## 8. Zakres obowiązywania i kolejność harmonizacji

Od momentu wprowadzenia standardu każdy nowy lub modyfikowany element UI powinien z niego korzystać. Istniejące widoki Z1–Z5 mogą być harmonizowane etapami po inwentaryzacji i zatwierdzeniu zakresu. Nie zatrzymywać prac badawczych tylko dlatego, że cały historyczny interfejs nie został jeszcze ujednolicony. W szczególności nie wstrzymywać punktu b) po pozytywnym odbiorze PZ1 w oczekiwaniu na globalny redesign.

Standard uzupełnia, ale nie unieważnia dotychczasowych wymagań dotyczących mechaniki PZ1, ochrony danych, testów i decyzji operatorskich. W razie konfliktu zatwierdzonego starszego copy z nową regułą przedstawić konkretną różnicę operatorowi. Nie rozstrzygać jej przez autonomiczne przemianowanie.

**Jedna aplikacja, jeden język, jeden system projektowania.**
