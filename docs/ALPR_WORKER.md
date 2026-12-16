# ALPR Worker — uruchomienie i dostęp do GPU

Desktop działa jak wcześniej: `python ./main.py`. Trening lokalny nie wymaga Workera.

## Uruchomienie z kodu źródłowego

Po [instalacji Desktopu](../README.md) w głównym katalogu klonu Windows wykonaj
poniższe polecenia. Test sprawdza zależności bez uruchamiania usługi.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-worker.txt
.\.venv\Scripts\python.exe worker.py launcher-check
.\.venv\Scripts\python.exe worker.py launch
```

Żeby dodać skrót uruchamiany dwuklikiem, możesz zbudować program startowy
kompilatorem .NET Framework. Wykonaj polecenie w katalogu bez istniejącego EXE.

```powershell
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /reference:System.Windows.Forms.dll /win32icon:scripts\ALPR_Worker.ico /out:ALPR_Worker.exe scripts\ALPR_Worker.cs
```

## Uruchomienie

Na komputerze wykonawczym uruchom dwuklikiem **ALPR_Worker.exe** obok `main.py` i `worker.py`.
Launcher wybiera istniejące środowisko Python ALPR; nie pakuje ani nie instaluje drugiego PyTorch/CUDA.
Otwiera istniejący dialog **Stanowiska obliczeniowe** i ikonę przy zegarze Windows (także pod strzałką ukrytych ikon).
Nasłuch oraz wykrywanie LAN zostają włączone. Sam nasłuch nie udziela dostępu i nie rozpoczyna treningu.
Ten sam proces można uruchomić przez **Włącz nasłuch** w menu ikony sieciowej głównego Desktopu.

## Pierwsze połączenie

1. Na komputerze zlecającym otwórz **Narzędzia → Stanowiska obliczeniowe…** lub ikonę sieciową.
2. Wybierz wykryty komputer i **Poproś o dostęp**.
3. Porównaj kod na obu ekranach. Na kliencie wybierz **Kod jest zgodny**; na komputerze wykonawczym wybierz GPU i **Kod zgodny — udostępnij**.
4. Zapisane zaufanie nie wymaga powtarzania zgody dla każdego treningu. CPU jest osobną, świadomie wybieraną opcją.
5. W istniejącym **Z4/PZ2** wybierz stanowisko, udostępnione urządzenie, dataset i zaufane wagi. Ustaw parametry i uruchom trening.
6. Po ponownym otwarciu Desktopu wybierz zadanie i **Monitoruj / odbierz w Z4**.

Dostęp jest przyznawany dopiero po obu potwierdzeniach. Zgoda na GPU nie zatwierdza dowolnych plików PT.
Konkretny lokalny plik wag można zatwierdzić po SHA w ustawieniach Workera. Dotychczasowe zaufane modele pozostają dostępne.
Nie zamykaj ani nie zmieniaj bramki Wizarda tylko dlatego, że zakończył się trening zdalny — odbiór nie robi tego automatycznie.

## Stan i uprawnienia

Menu ikony udostępnia nasłuch, urządzenia, zaufane stanowiska, zadania oraz ustawienia i dziennik.
Można wstrzymać nowe zlecenia albo cofnąć dostęp. Tabela rozróżnia niepowodzenie treningu od odebrania informacji o tym niepowodzeniu.
Ikona osobno odzwierciedla wyłączony nasłuch, aktywny serwer, połączenie klienta, wykonywanie zadania i błąd; szczegóły są w podpowiedzi.

Zamknięcie Desktopu lub samej ikony zasobnika pozostawia demon i rozpoczęte treningi działające.
Prawy przycisk na ikonie przy zegarze → **Zamknij Worker i ikonę** wyłącza nasłuch i kończy zasobnik dopiero po potwierdzeniu wyjścia demona.
Gdy trwa trening lub są zadania w kolejce, program opisuje konsekwencje i pyta o potwierdzenie. Rozpoczętych treningów nie zabija; do ich kontrolowanego przerwania służy istniejące **Zatrzymaj zadanie**. Jeśli demon nie zakończy się prawidłowo, ikona pozostaje dostępna z komunikatem błędu.
Wyłączenie nasłuchu też nie zabija procesu treningu; program wyjaśnia konsekwencje przed wykonaniem tej operacji podczas uczenia.
Bez aktywnego, odblokowanego operatora nowe zgody oczekują albo wygasają. Autostart po logowaniu nie jest włączany.

Dotychczasowe parowanie jest zachowane. Nowy IP jest przyjmowany tylko po potwierdzeniu dotychczasowego certyfikatu i poświadczeń.
Zmiana certyfikatu wymaga sprawdzenia; nie jest automatycznie uznawana za to samo stanowisko.
Przy zablokowanym mDNS pozostaje **Dodaj ręcznie…** z adresem i dotychczasowym publicznym dokumentem parowania.

## Jednorazowe dostarczenie aktualizacji

Rozpakuj otrzymany pakiet i uruchom jego **ALPR_Worker.exe**. Wskaż istniejący folder ALPR i zaakceptuj lokalną aktualizację.
Zamknij wcześniej główny Desktop i zakończ treningi. Instalator zamknie wyłącznie obsługę własnego zasobnika; potrafi zakończyć panel, którego odświeżanie utknęło, bez kończenia procesu treningu. Instalator kontroluje SHA, chroni nieznane zmiany lokalne i zachowuje kopię zastępowanych plików.
Nie kopiuje Workspace ani środowiska Python i nie zmienia parowania. Po aktualizacji uruchamia Worker z folderu aplikacji.

To lokalne wdrożenie pakietu otrzymanego od zaufanego autora, nie automatyczna aktualizacja przez sieć. Manifest SHA sprawdza integralność, a nie podpis autora.
Pełne podpisywanie i zatwierdzanie aktualizacji przez sieć pozostają następnym etapem. API nie uruchamia przesłanych skryptów ani poleceń systemowych.

W pakiecie offline biblioteki mDNS i zasobnika znajdują się w `worker_support/cp312-win_amd64`, z licencjami. W klonie Git instaluje je `requirements-worker.txt`.
Inny interpreter musi mieć zgodne zależności z `requirements-worker.txt`. W przypadku braku środowiska EXE pokazuje czytelny błąd.
Launcher jest niewielkim programem .NET dla Windows i nie wymaga administratora do zwykłego uruchamiania. Źródło: `scripts/ALPR_Worker.cs`.

## Diagnostyka

W katalogu aplikacji pozostają standardowe polecenia:

```powershell
python ./worker.py
python ./worker.py start
python ./worker.py status
python ./worker.py stop
```

Pierwsze uruchamia diagnostyczny nasłuch w konsoli. Magazyn domyślny: `%LOCALAPPDATA%\ALPR_Worker`.
Parametr `--root` przed nazwą działania nadal wybiera istniejący magazyn. CLI `init`, `configure`, `pair`, `clients`, `revoke`, `trust-model`, `index`, `protect` pozostają pomocniczo dostępne.
Przenosi się tylko publiczny dokument starego parowania, nigdy klucz lub token. Nie trzeba tego robić w nowym procesie wykrywania i zgody.

TLS zawsze sprawdza certyfikat i nazwę jego tożsamości. DNS-SD rozgłasza tylko publiczną tożsamość usługi i jej stan.
Kod porównawczy jest związany z kluczem klienta, certyfikatem serwera, zobowiązaniem do losowej wartości klienta, losowym wyzwaniem serwera i zakresem dostępu.
Klient potwierdza klucz podpisem Ed25519; tokeny oraz klucz klienta chroni Windows DPAPI. Zaufanie bez zapamiętania wygasa po restarcie demona.

Nie otwieramy automatycznie zapory ani routera. W ustawieniach Workera opcja „Zezwól na dostęp w sieci prywatnej…” pokazuje konkretny interpreter i dwa porty: mDNS UDP 5353 oraz port TLS (domyślnie TCP 8765). Dopiero po świadomej akceptacji i jednorazowej zgodzie Windows dodaje reguły wyłącznie dla profilu Prywatny i lokalnej podsieci. Nie nadpisuje innych reguł. Zwykłe uruchamianie Workera nadal nie wymaga administratora.

Zachowano natywny runtime w osobnym procesie, ochronę FINAL500 i pochodnych, wspólne splity, zabezpieczenia pamięci, zaufanie wag, wznowienie transferów, historię oraz rejestrację wyników w pierwotnym projekcie i iteracji.

Dokumentacja bibliotek: [zeroconf](https://python-zeroconf.readthedocs.io/en/stable/api.html), [pystray](https://pystray.readthedocs.io/en/latest/usage.html), [Ed25519](https://cryptography.io/en/latest/hazmat/primitives/asymmetric/ed25519/).
Ikony pochodzą z istniejących lokalnych zasobów Lucide i korzystają z IconManager.
