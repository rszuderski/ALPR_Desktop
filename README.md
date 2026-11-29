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

## Stanowisko TV, podgląd USB i sterowanie analizą

Menu **Narzędzia** otwiera istniejącą Sortownię i Wyświetlarkę TV. Umieść zgodną
[Sortownię](https://github.com/rszuderski/sortownia) w katalogu `menadzer_obrazow`
obok Desktopu. Oba narzędzia korzystają z jednego kontrolera i kompaktowej ikony USB.
Kliknięcie rozłączonej ikony łączy zapamiętany lub jedyny dostępny telefon.
Aktywna ikona ma menu rozłączenia i ponowienia podglądu; szczegóły są w podpowiedzi.
Urządzenie i `adb.exe` wybiera się w ustawieniach zaawansowanych konektora.

Na telefonie ze zgodnym [ALPR Android](https://github.com/rszuderski/ALPR_Android)
zaakceptuj debugowanie USB i włącz **Podgląd USB** w menu kamery. Android Studio
nie jest potrzebne do obsługi; potrzebne są Platform-Tools/ADB.

Połączenie USB i zgodna klatka fotografii mają różne oznaczenia. Zielone USB ✓
wymaga potwierdzenia obu QR, SHA PNG/RGB oraz geometrii i tożsamości źródła.
Projekt Sortowni korzysta ze swojego zweryfikowanego profilu stanowiska.

Opcja TV **Synchronizuj start i zakończenie analizy na telefonie** jest zapamiętywana
i domyślnie wyłączona. Po jej włączeniu START sprawdza gotowość, opróżnia podgląd
obrazów, uruchamia natywną sesję Androida i czeka na rzeczywistą klatkę analizy.
Kanał sterujący pozostaje otwarty. STOP oraz koniec pokazu czekają na finalizację
zapisu telefonu. Brak ACK, utrata połączenia i niekompletny zapis nie są sukcesem.
Przy wyłączonej opcji pozostaje dotychczasowa obsługa ręczna.

Potwierdzenia USB są zapisywane osobno przy nowym runie w `usb_control_<segment>.json`.
QR i zegary akwizycji pozostają podstawą oceny; czas komendy USB nie jest czasem klatki.
Zgodna wersja Androida udostępnia `alpr.usb_experiment.v1`; starsze APK wymagają aktualizacji.
Publikacja kodu i testy hosta nie oznaczają fizycznego odbioru A12/TV.
Dotychczasowa bramka NO_GO i kontrole integralności pozostają aktywne.
