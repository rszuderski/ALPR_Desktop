"""PZ2 wording from the accepted dynamic-MZ handoff, 2026-12-15."""
TITLE='Dynamiczne uzupełnianie zbioru treningowego'
ENABLED='Dodawaj tablice ze słabiej rozpoznawanymi znakami'
INTRO='Po walidacji program tworzy nowe tablice z wybranymi znakami. Dodaje je tylko do zbioru treningowego.'
FIELDS={
    'metric':'Miara AP',
    'interval_epochs':'Sprawdzaj co',
    'min_val_instances':'Minimum wystąpień znaku w walidacji',
    'threshold':'Różnica od mediany',
    'block_images':'Limit nowych obrazów na blok',
    'total_percent':'Łączny limit nowych obrazów',
    'first_epoch':'Pierwszy zapis po',
    'checkpoint_every':'Kolejny zapis co',
    'comparison_epochs':'Długość porównania',
    'stage_count':'Liczba etapów',
    'top_classes':'Ile różnych znaków wybrać',
    'stage_images':'Dodaj do … obrazów w etapie',
}
MODES={'continuous':'Uzupełniaj w trakcie treningu','staged':'Porównaj dalszą naukę'}
TOP_CLASSES_HELP='Liczba różnych liter lub cyfr o najniższym AP. Brakujące i niewiarygodne pomiary są pomijane.'
STAGED_HELP=('Od wspólnego zapisu porównywane są dalsza nauka bez dodatków, dobór znaków według AP '
             'i taka sama liczba losowych tablic. Każdy wariant zachowuje ten sam VAL i plan uczenia. '
             'Liczba epok całej serii wynika z terminów i długości porównania, bez sumowania powtórzonych początków.')


def staged_schedule(plan,limit):
    from ..training.mz_staged_policy import points,horizon
    anchor,measurements=points(plan)
    epochs=' i '.join(map(str,measurements))
    return f'Zapis po {anchor}. epoce. Porównanie po {epochs}. Do {plan["top_classes"]} klas i do {limit} nowych obrazów. Całość: {horizon(plan)} epok.'
from ..training.dynamic_mz_text import REASONS,COMPOSITION,HISTORY_COLUMNS
HELP=(
    'Po wskazanych epokach porównywana jest wybrana metryka znaków na tym samym VAL. '
    'Do porównania wchodzą klasy z podaną minimalną liczbą oznaczeń. '
    'Program wybiera wyniki niższe od mediany o ustawiony próg: w punktach procentowych albo procentach mediany.\n\n'
    'Cel oznacza dodatkowe wystąpienia znaku w zaakceptowanych etykietach. '
    'Jedna pełna tablica może zawierać kilka wybranych znaków. '
    'Obowiązuje mniejszy z limitów bloku oraz pozostały limit całego treningu.\n\n'
    'VAL dostarcza statystyk klas, a TEST pozostaje poza pętlą. '
    'Ocena w protokole C dotyczy danych syntetycznych. '
    'AP50 mierzy detekcję znaków; nie jest odsetkiem poprawnie odczytanych numerów.'
)
METRIC_HELP=('Obie metryki oceniają, czy model poprawnie rozpoznał znak i wskazał jego położenie. '
    'AP50 dopuszcza większe przesunięcie ramki. AP50–95 uwzględnia też dokładniejsze dopasowanie. '
    'Wybrany wynik decyduje, które znaki program spróbuje częściej umieszczać na nowych tablicach.')
THRESHOLD_HELP=('Przy medianie 80% i progu 10 p.p. wybierane są wyniki do 70% włącznie. '
    'Przy progu 10% mediany granica wynosi 72%. Wynik 71% spełnia tylko drugi warunek. '
    'Przy 7,5 p.p. granica wynosi 72,5%. Zmiana jednostki zachowuje wpisaną liczbę. '
    'Przy zerowej medianie nie wybiera się żadnego znaku.')


def epoch_unit(number):
    return 'epokę' if number==1 else 'epoki' if number%10 in (2,3,4) and number%100 not in (12,13,14) else 'epok'


def schedule(terms):
    if not terms:return 'Przed końcem treningu nie będzie sprawdzenia. Ustaw odstęp mniejszy niż liczba epok.'
    if len(terms)>8:return f'Sprawdzenia: {len(terms)} · ostatnie po epoce {terms[-1]}.'
    numbers=', '.join(map(str,terms[:-1]))+' i '+str(terms[-1]) if len(terms)>1 else str(terms[0])
    return 'Sprawdzenia po epokach '+numbers
