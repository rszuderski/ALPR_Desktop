# ALPR Desktop

Aplikacja Python/Tkinter do anotacji obrazów, przygotowywania datasetów, treningu modeli
oraz analizy i importu raportów mobilnych ALPR.

## Instalacja Windows / NVIDIA (Desktop razem z Sortownią)

Użyj Pythona 3.12 x64 z Tcl/Tk oraz Git. Poniższe polecenia PowerShell tworzą
dwa sąsiednie klony. Sortownia jest osobnym repozytorium i korzysta z interpretera
Desktopu; jej kod nie jest pobierany ze starej instalacji. Wybierz pusty katalog
`ALPR` w swoim katalogu użytkownika albo dostosuj `$AlprRoot`.

```powershell
git --version
py -3.12 -c "import sys, struct, tkinter; print(sys.executable, sys.version, struct.calcsize('P')*8, tkinter.TkVersion)"
$AlprRoot = Join-Path $env:USERPROFILE 'ALPR'
New-Item -ItemType Directory -Force $AlprRoot | Out-Null
Set-Location $AlprRoot
git clone --config core.longpaths=true --branch checkpoint/2026-12-11-pz1-stage2 https://github.com/rszuderski/ALPR_Desktop.git start4
git clone --config core.longpaths=true --branch main https://github.com/rszuderski/sortownia.git menadzer_obrazow
Set-Location (Join-Path $AlprRoot 'start4')
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install pip==26.0.1
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-renderer.txt -r requirements-worker.txt
.\.venv\Scripts\python.exe -m pip install -r ..\menadzer_obrazow\requirements.txt -c requirements-constraints.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe worker.py launcher-check
nvidia-smi
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(), 'CUDA niedostepna - nie rozpoczynaj treningu'; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory/2**30, 'GiB VRAM'); x=torch.ones(8,device='cuda:0'); assert x.sum().item()==8; print('CUDA tensor OK')"
.\.venv\Scripts\python.exe -c "import psutil, tkinter, ultralytics, albumentations; m=psutil.virtual_memory(); print('RAM GiB total/free:',m.total/2**30,m.available/2**30); print('Ultralytics',ultralytics.__version__,'Albumentations',albumentations.__version__,'Tk',tkinter.TkVersion)"
.\.venv\Scripts\python.exe main.py
```

Przerwij po nieudanym poleceniu; nie kontynuuj z niespełnionymi zależnościami.
Nie potrzeba aktywacji venv ani zmiany globalnej ExecutionPolicy. W VS Code wybierz
**Python: Select Interpreter** → `.venv\Scripts\python.exe`; można używać F5.

Pełna instalacja powyżej obejmuje OpenGL i [Workera](docs/ALPR_WORKER.md).
Przy pracy lokalnej można pominąć zależności Workera i jego test `launcher-check`.
Bez bibliotek OpenGL generator korzysta z CPU.

Samo pobranie repozytorium nie instaluje bibliotek — instalacja z `requirements.txt` jest
jednorazowym krokiem przygotowania środowiska. Bootstrap przy starcie wykrywa brakujące zależności.
Zestaw Torch 2.5.1 / torchvision 0.20.1 / CUDA 12.1 odpowiada używanemu kodowi
i [oficjalnym wheelom PyTorch](https://pytorch.org/get-started/previous-versions/#v251).
Wymagany jest zgodny sterownik NVIDIA; do gotowych wheelów nie instaluj osobnego
CUDA Toolkit. Requirements zachowują zainstalowany build `2.5.1+cu121`.
Nie zastępuj nieudanej kontroli GPU cichym przejściem treningu na CPU.
Ograniczenia wersji bibliotek służą kompatybilności, nie zamrożeniu aplikacji.

Sprawdź otwarcie Z1–Z5 oraz **Narzędzia → Sortownia fotografii**. Przy pustej
instalacji brak modeli i materiału jest prawidłowy. Repozytorium nie pobiera ich
automatycznie do testu uruchomienia. Działanie na konkretnej RTX 4060 i trening
wymagają osobnego sprawdzenia na tym komputerze.

## Dane i modele

Repozytorium zawiera kod, testy, wymagane zasoby i konfigurację edytora. Nie zawiera bibliotek,
modeli, zdjęć, datasetów, wyników, Workspace.
Domyślny Workspace i ustawienia powstają w `%LOCALAPPDATA%\ALPR_Desktop`.
Starsze ustawienia w `~/.auto_annotation_tool` nie są automatycznie przenoszone.

Inny Workspace można wskazać przed uruchomieniem przez `ALPR_WORKSPACE_DIR`,
a osobne ustawienia przez `ALPR_DATA_DIR`. Katalogi źródłowe i gotowe datasety
wskazuje się w istniejących polach Z2/Z3/Z4; nie zakładaj litery SSD ani starej
nazwy użytkownika. Nie kopiuj środowiska `.venv` i nie modyfikuj historycznych
splitów/etykiet podczas instalacji. Manifesty Sortowni, indeksy wykluczeń,
projekty oraz profile stanowiska pozostają prywatnymi danymi operatora.

Nowe źródła Wasilewskiego i UC3M obsługuje istniejący import w Z2 oraz
`scripts/import_external_annotations.py --help`. Wasilewski zawiera ramki,
a nie referencyjne narożniki Pose; częściowy tekst UC3M MZ nie jest pełnym GT
do CER. Przy gotowym podziale Z4 użyj istniejącego splitu z 0 syntetyków.

## Aktualizacja obu klonów

W każdym katalogu wykonaj `git status --short --branch`. Sprawdź, czy Desktop jest
na gałęzi `checkpoint/2026-12-11-pz1-stage2`, a Sortownia na `main`.
Najpierw rozlicz ewentualne zmiany lokalne. W czystym katalogu właściwej gałęzi
wykonaj `git pull --ff-only`. Następnie ponów instalację wymagań
Desktopu i Sortowni oraz `pip check` tym samym interpreterem venv. Nie używaj
reset/clean/force. Aktualizacje aplikacji są zwykłymi commitami, bez specjalnych tagów.

## Opcjonalny eksport mobilny i testy

Pakiety do konwersji modeli instaluje się osobno, gdy potrzebny jest eksport mobilny:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-mobile-export.txt
```

Zależności testowe:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests/test_release_portability.py tests/test_external_annotations.py -q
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
zaakceptuj debugowanie USB i jednorazowo udziel odwoływalnej zgody
**Zdalna obsługa stanowiska USB**. Desktop może potem włączać podgląd bez
dotykania telefonu; ręczne **Podgląd USB** pozostaje dostępne. Android Studio
nie jest potrzebne do obsługi; potrzebne są Platform-Tools/ADB.

Piktogram rozróżnia dostępność telefonu, odpowiedź aplikacji, kamerę i poprawną
klatkę bieżącej fotografii. Kontrole QR, SHA PNG/RGB i tożsamości źródła pozostają
aktywne. Gotowość technicznego podglądu nie wymaga zatwierdzonej kalibracji.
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

### Kalibracja i etykiety scen

Wyświetlarka ma jedno skalowalne okno: **Pokaz fotografii**, **Geometria** oraz
**Obraz i optyka**. Pasek zakładek pozostaje nieruchomy, a projekt, połączenie
i podgląd są współdzielone. Ekran TV jest przywracany według tożsamości profilu.
Brak zapisanego TV lub niezgodność DPI nie powoduje wyboru monitora głównego.

**Kalibruj automatycznie** używa istniejących markerów i konektora. Dostępny
pozostaje pomiar z importem archiwum próby technicznej. Program kwalifikuje klatki
automatycznie. Archiwum jest osobnym trybem przeglądania w szczegółach pomiaru;
wybranie starej klatki nie zmienia bieżącego wyniku. **Zatwierdź kalibrację**
zapisuje świadomą akceptację obrazu i wykonuje trzy kontrole. Nie oznacza
nowego fizycznego pomiaru odległości; należy go podać dopiero po zmierzeniu.

Panel obrazu i optyki używa planszy technicznej, pełnych klatek CameraX,
sprawdzonych ustawień kamery i opcjonalnego odświeżania bez nakładania żądań.
Niedostępne odczyty nastaw TV nadal wymagają rzeczywistej obserwacji operatora.
Podgląd techniczny, aktualność kalibracji oraz kompletność rejestracji Androida
mają osobne stany i bramki. Zapis profilu zachowuje wcześniejsze rewizje.

Etykiety Sortowni są wiązane przez SHA-256 fotografii w Z2, materiale TV i Z4.
Opisują całą scenę. Weryfikator rozróżnia brak klasyfikacji od oceny bez cech,
zachowuje wspólne grupy etykiet i właściwe mianowniki. Tryb uzupełniania samych
cech zachowuje istniejące GT. Zamrożenie obejmuje populację, GT, etykiety i profil.
Funkcje wymagające aktualnej Sortowni korzystają z jej osobnego repozytorium;
instalacja obejmuje osobny klon Desktopu i Sortowni; nie aktualizuje Androida.

Geometria nie dowodzi kompletności zapisu sesji. Stan gotowości eksperymentu
wynika z jego rzeczywistych dowodów i osobnego odbioru. Publikacja kodu nie
zatwierdza profilu, materiału ani gotowości FINAL500.
