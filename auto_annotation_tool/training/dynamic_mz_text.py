"""Shared approved wording for monitor, decision history and report."""
REASONS={
    'all_equal_scores':'Wszystkie oceniane znaki mają ten sam wynik. Nie wybrano znaków do uzupełnienia.',
    'no_eligible_classes':'Brak znaków spełniających warunki wyboru.',
    'random_control_schedule':'Dobór losowy według zamrożonego harmonogramu liczby obrazów.',
    'random_control_no_event':'W tej epoce harmonogram nie przewiduje dodatków.',
    'disabled':'Funkcja wyłączona.',
    'final_epoch':'Pomiar końcowy — bez dodawania danych.',
    'training_stopped':'Trening zatrzymany — bez dodawania danych.',
    'between_boundaries':'Pomiar między terminami uzupełniania.',
    'fewer_than_two_classes':'Mniej niż dwie klasy spełniają minimum liczebności w VAL.',
    'unreachable_targets':'Słabsze znaki są nieosiągalne w wybranej recepturze.',
    'no_weak_classes':'Żadna klasa nie spełnia warunku różnicy od mediany.',
    'limit_reached':'Osiągnięto limit nowych obrazów.',
    'targets_selected':'Wybrano znaki do uzupełnienia.',
    'all_attempts_rejected':'Kontrola jakości nie przyjęła żadnego obrazu.',
    'added':'Dodano obrazy do TRAIN.',
}
COMPOSITION={
    'originals':'Oryginały', 'real_variants':'Warianty oryginałów',
    'procedural_clean':'Tablice wygenerowane bez efektów',
    'procedural_effects':'Tablice wygenerowane z efektami',
}
HISTORY_COLUMNS=('Znak','Ile razy w walidacji','AP50','Różnica od mediany','Cel dodania','Dodano','AP50 po kolejnym bloku')
