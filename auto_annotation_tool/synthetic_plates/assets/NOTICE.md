# Pochodzenie zasobów

Zasoby są lokalne; aplikacja nie pobiera fontów ani wzorców podczas działania.

* Geometria, kontury liter i cyfr oraz znak pojazdu zabytkowego: załącznik 12
  rozporządzenia Dz.U. 2024 poz. 1709, rys. 1, 3, 7–9, 12 i 17.
  https://eli.gov.pl/api/acts/DU/2024/1709/text/O/D20241709.pdf
* Prefiksy: załącznik 13 tego aktu, z poprawkami Dz.U. 2025 poz. 939
  i Dz.U. 2026 poz. 891. Stan profilu: **10.12.2026**.
  https://eli.gov.pl/eli/DU/2025/939/ogl
  https://eli.gov.pl/api/acts/DU/2026/891/text/O/D20260891.pdf
* Dz.U. 2026 poz. 1582 nie jest zastosowany: data wejścia w życie 18.01.2027.

Źródłem są urzędowe akty normatywne, nie komercyjny font ani zasoby generatora
Wasilewskiego. Art. 4 ustawy o prawie autorskim wyłącza akty normatywne oraz
urzędowe dokumenty, materiały, znaki i symbole z przedmiotu prawa autorskiego:
https://isap.sejm.gov.pl/isap.nsf/download.xsp/WDU20250000024/O/D20250024.pdf

Własna cyfrowa reprezentacja i kod podlegają licencji projektu ALPR
(AGPL-3.0, plik LICENSE w głównym katalogu). Nie użyto fontu systemowego,
FE-Schrift, generatora internetowego ani AI do tworzenia znaków.
PyMuPDF wykorzystano tylko jako narzędzie odczytu źródłowego PDF podczas
przygotowania; nie jest nową zależnością wykonawczą aplikacji.

Aktywny glyphs_pl_v3.json zawiera wektorowe kontury w mm, źródło rysunku dla każdego
glifu, nominalną szerokość śladu i wynik przybliżonego pomiaru osiowego.
Zdigitalizowane rysunki schematyczne dopasowano do gabarytów samochodowych
(80 mm; szerokość 47/43 mm z wyjątkami dla I, J, L i 1) i głównej grubości
śladu 9/10 mm. A, F, I, K, M i W zbudowano z wymiarów, ponieważ linie wymiarowe
przecinały obszary albo proporcje schematu różniły się od podanych wymiarów.
Wersja v1 pozostaje wyłącznie śladem pierwszej próby technicznej; nie jest
wybierana przez aktywny profil. Krzywe są przybliżeniami rysunków rastrowych;
nie są certyfikowanymi konturami produkcyjnymi. Nie potwierdzamy zgodności
wyrobu fizycznego ani pełnej metrologicznej dokładności każdego zaokrąglenia.

Wersja v3 zmienia wyłącznie C: przywraca górną końcówkę łuku, którą linia
wymiarowa w rysunku 7 rozdzieliła od głównego obszaru litery. Digitalizacja
obejmuje teraz oba zamknięte obszary śladu (3 i 4 w obrazie p57_12.png),
z pominięciem tła i napisu wymiarowego. Zachowano gabaryty 47×80 mm i główną
grubość śladu 9 mm. Pozostałe 34 glify oraz symbol zabytku są identyczne z v2.
Zasób v2 i zapisane wcześniej partie pozostają niezmienione; starsze obrazy
z C nie są automatycznie naprawiane. Nowe partie zapisują wersję v3 w recepturze.

P1: geometries_pl_p1.json przenosi wymiary, dopuszczalne kombinacje i odstępy
z rysunków 1, 7, 8, 10–20 załącznika 12. Osobny glyphs_pl_small_v1.json zawiera
kontury dopasowane do niezależnych wymiarów i grubości śladu z kolumn
motocyklowych i motorowerowych rysunku 7. Cyfry 3/5/8 zdigitalizowano z ich
osobnych diagramów; symbol motocykla z wypełnionego wzoru na rysunku 4.
Przybliżenia krzywych i pomiaru grubości mają te same ograniczenia co P0.
Wzorce jednorzędowe P0 i ich kontury v3 nie zostały zmienione.

Symbol EU/PL ma własny zasób eu_symbol_fig8_v2.json, oparty na rysunku 8
załącznika 12 (strona 60). Określa pole niebieskie, wymiary a–g, 12 regularnych
gwiazd pięcioramiennych o jednakowej orientacji oraz zaokrąglone P i L.
Wymiar a/6 opisuje szerokość gwiazdy pomiędzy bocznymi ramionami. Krawędzie
są rasteryzowane przez pokrycie powierzchni pikseli, bez zmiany wymiarów
w celu poprawy widoczności. Normalizacja MZ nadal może spłaszczać i redukować
drobne detale. Receptura zapisuje wersję pl_eu_fig8_v2 i SHA zasobu;
legacy_p1_v1 zachowuje wcześniejszy sposób rysowania do odtwarzania rastrów.

individual_terms_v1.json jest zamkniętym słownikiem neutralnych polskich
określeń i jawnie wymienionych wariantów technicznych. Nie oznacza akceptacji
prawnej ani sprawdzenia znaczeń we wszystkich językach. Nie badano dostępności
numerów w urzędowych rejestrach. Słownik należy rozszerzać przez świadomy
przegląd treści, nie dowolne podstawianie liter.

Archiwalne warianty nie zawierają hologramów. Profil sceny v10 udostępnia
opcjonalny model wyglądu nalepki legalizacyjnej według Dz.U. 2026 poz. 1387,
załącznik, rys. 1, części A/B: metalizowane pole 18 × 30 mm, przezroczysta
warstwa ochronna 22 × 34 mm, ciemnoniebieska numeracja o wysokości 2,5 mm,
mikrotekst „POLSKA ZNAK LEGALIZACYJNY” i stylizowane RP. Cyfrowa numeracja
ma prawidłowy format NL/AAA0000000 i jest deterministycznie generowana;
nie oznacza powiązania z urzędowym rejestrem. Układ mikrowzoru i rozkład
dyfrakcyjny są przybliżeniem opisanej folii, nie pomiarem jej mikrostruktury.
Maski, źródło urzędowe i skróty SHA są w `legalization_2026/SOURCES.json`.
Położenie pola wynika z Dz.U. 2024 poz. 1709, wymagań dla danego formatu.

W scenie v10 włączony rant korzysta z przekroju i obrysu według
[rys. 1–2 załącznika 12](https://api.sejm.gov.pl/eli/acts/DU/2024/1709/text.pdf#page=53).
W modelu przyjęto narożniki R10, pas obrzeża 7 mm i płaską część barwną 4 mm.
Obie ścianki mają po 1,5 mm szerokości w rzucie na płaszczyznę tablicy.
Zaokrąglenia przejść i rozkład światła są przybliżeniami. Zachowano regulację
do 3 mm na potrzeby augmentacji, także poza zakresem nominalnym rysunku.
