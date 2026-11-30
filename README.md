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
zaakceptuj debugowanie USB i jednorazowo udziel odwoływalnej zgody
**Zdalna obsługa stanowiska USB**. Desktop może potem włączać podgląd bez
dotykania telefonu; ręczne **Podgląd USB** pozostaje dostępne. Android Studio
nie jest potrzebne do obsługi; potrzebne są Platform-Tools/ADB.

Piktogram rozróżnia stan połączenia, gotowość stanowiska i poprawną klatkę
bieżącej fotografii. Klatka wymaga potwierdzenia obu QR, SHA PNG/RGB oraz
geometrii i tożsamości źródła.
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

**Wykonaj pomiar geometrii** prowadzi krótką próbę techniczną natywnymi
mechanizmami Androida i importuje jej archiwum. Program kwalifikuje klatki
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
ta publikacja obejmuje Desktop i Androida.

Próba techniczna po poprawce kolejki Androida potwierdziła zapis obrazów bez
strat, ale STOP nadal przerwał końcowe przetwarzanie jednej próby MT. Geometria
nie dowodzi kompletności sesji. Eksperyment FINAL500 pozostaje zablokowany do
osobnego odbioru zapisu. Publikacja nie zamraża ani nie zatwierdza danych operatora.
