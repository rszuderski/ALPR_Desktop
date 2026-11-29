# ALPR Desktop

Aplikacja Python/Tkinter do anotacji obrazów, przygotowywania datasetów, treningu modeli
oraz analizy i importu raportów mobilnych ALPR.

## Uruchomienie w Windows / VS Code

Użyj Pythona 3.12 x64 z komponentem Tcl/Tk. Otwórz cały katalog projektu w VS Code.
W terminalu, w katalogu zawierającym `main.py`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

W VS Code wybierz **Python: Select Interpreter** → `.venv\Scripts\python.exe`,
a następnie otwórz nowy terminal. Po aktywacji środowiska uruchom:

```powershell
python main.py
```

Możesz również użyć F5 (konfiguracja jest dołączona) albo uruchomić interpreter bez aktywowania środowiska:

```powershell
.\.venv\Scripts\python.exe main.py
```

Samo pobranie repozytorium nie instaluje bibliotek — instalacja z `requirements.txt` jest
jednorazowym krokiem przygotowania środowiska. Bootstrap przy starcie wykrywa brakujące zależności.
Zależności nie narzucają wersji CUDA z poprzedniego komputera; konfiguracja GPU jest opcjonalna.

## Dane i modele

Repozytorium zawiera kod, testy, wymagane zasoby i konfigurację edytora. Nie zawiera bibliotek,
modeli, zdjęć, datasetów, wyników, Workspace.
Domyślny Workspace i ustawienia powstają w `%LOCALAPPDATA%\ALPR_Desktop`.
Starsze ustawienia w `~/.auto_annotation_tool` nie są automatycznie przenoszone.

## Opcjonalny eksport mobilny i testy

Pakiety do konwersji modeli instaluje się osobno, gdy potrzebny jest eksport mobilny:

```powershell
python -m pip install -r requirements-mobile-export.txt
```

Zależności testowe:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests/test_mobile_mt_final_hardening.py tests/test_mobile_mt_blind_review.py tests/test_mobile_human_review.py tests/test_mobile_report_full_rows.py -q
```

Testy związane z konwersją modeli mogą wymagać opcjonalnych pakietów eksportu.

R.S.

## Stanowisko TV i podgląd USB

Menu **Narzędzia** otwiera istniejącą Sortownię, wyświetlarkę TV oraz wspólne
**Połączenie z telefonem**. Sortownię z repozytorium
[rszuderski/sortownia](https://github.com/rszuderski/sortownia) umieść w katalogu
`menadzer_obrazow` obok katalogu Desktopu; nie jest kopiowana do tego repozytorium.

Podgląd rzeczywistych klatek wymaga zgodnej wersji Sortowni z modułem
`alpr_eval_sorter/live_preview.py`. Aktualizacja tego zależnego repozytorium
nie jest częścią publikacji Desktop + Android. Starsza Sortownia zachowuje
wybór offline; test połączenia obu modułów jest pomijany przy braku tej zależności.

Do połączenia wystarczą Platform-Tools (`adb.exe`) i zgodny
[ALPR Android](https://github.com/rszuderski/ALPR_Android). Na odblokowanym telefonie
zaakceptuj debugowanie USB, otwórz podgląd kamery i wybierz **Podgląd USB** z menu.
W Desktopie wybierz telefon i **Połącz**. Android Studio nie jest potrzebne do obsługi.

Projekt Sortowni musi mieć własny zweryfikowany profil stanowiska. Zmiana zdjęcia
pokazuje techniczną planszę F3 i pobiera pełną, bezstratną klatkę CameraX. Oba QR,
SHA PNG/RGB, urządzenie i geometria muszą pasować do aktualnego żądania.
Przy rozłączeniu wybór pozostaje dostępny offline. START opróżnia podgląd; brak
potwierdzenia zwolnienia zasobów blokuje uruchomienie.

Publikacja kodu nie oznacza zakończonego odbioru fizycznego ani zgody na FINAL500.
Dotychczasowe bramki kalibracji, integralności i gotowości zapisu pozostają aktywne.
