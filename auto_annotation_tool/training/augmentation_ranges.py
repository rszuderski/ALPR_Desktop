"""Explicit manual deviations, separate from the legacy percentage sampler."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import math
import random
from .effect_names import headlight_name

RANGE_SCHEMA = "augmentation_manual_ranges_v2"
GROUP_LABELS = {
    "atmosphere": "Atmosfera", "precipitation": "Opady", "glass": "Szyba", "optics": "Optyka",
    "mounts": "Mocowanie i uszkodzenia",
    "geometry": "Geometria", "color": "Kolor i tonalność", "weather": "Pogoda",
    "wind": "Wiatr", "illumination": "Światło", "material": "Powierzchnia",
    "relief": "Relief i kontury", "dirt": "Błoto i zabrudzenia", "sensor": "Kamera i optyka",
}


@dataclass(frozen=True)
class RangeSpec:
    key: str
    label: str
    group: str
    fields: tuple[str, ...]
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 0.01
    targets: tuple[str, ...] = ("plate", "char")
    requires: tuple[str, ...] = ()
    advanced: bool = False
    integer: bool = False
    angle: bool = False
    unit: str = ""
    kind: str = "number"
    choices: tuple[str, ...] = ()
    fixed_reason: str = ""
    activation: bool = False
    note: str = ""


def _spec(key, label, group, **kwargs):
    return RangeSpec(key, label, group, kwargs.pop("fields", (key,)), **kwargs)


SPECS = [
    _spec("rotation_limit", "Limit obrotu", "geometry", minimum=-15, maximum=15, step=.1, targets=("char",), unit="°"),
    _spec("translate_limit", "Limit przesunięcia", "geometry", maximum=.03, step=.001, targets=("char",)),
    _spec("scale_limit", "Limit zmiany skali", "geometry", maximum=.08, step=.001, targets=("char",)),
    _spec("geometry_scale", "Skala wycinka", "geometry", minimum=.2, maximum=2., step=.01, targets=("char",)),
    _spec("perspective_horizontal", "Perspektywa pozioma", "geometry", minimum=-.4, maximum=.4, step=.01, targets=("char",)),
    _spec("perspective_vertical", "Perspektywa pionowa", "geometry", minimum=-.4, maximum=.4, step=.01, targets=("char",)),
    _spec("detail_scale", "Zachowane szczegóły MZ", "geometry", minimum=.2, maximum=1., step=.01, targets=("char",)),
    _spec("geometry_translate_x", "Przesunięcie poziome", "geometry", minimum=-.3,maximum=.3,step=.01,targets=("char",)),
    _spec("geometry_translate_y", "Przesunięcie pionowe", "geometry", minimum=-.3,maximum=.3,step=.01,targets=("char",)),
    _spec("brightness_limit", "Jasność", "color", maximum=.25),
    _spec("contrast_limit", "Kontrast", "color", maximum=.25),
    _spec("saturation_limit", "Nasycenie", "color", maximum=3),
    _spec("rain_strength", "Gęstość deszczu", "weather", requires=("rain_strength",)),
    _spec("rain_drop_size", "Rozmiar kropli · min–max", "weather", fields=("rain_drop_size_min", "rain_drop_size_max"), requires=("rain_strength",)),
    _spec("rain_alpha", "Widoczność kropli", "weather", requires=("rain_strength",)),
    _spec("rain_edge_mist_strength", "Rozbryzg na konturach", "weather", requires=("rain_strength", "rain_edge_mist_strength")),
    _spec("rain_edge_mist_radius", "Zasięg rozbryzgu", "weather", requires=("rain_strength", "rain_edge_mist_strength")),
    _spec("rain_lens_strength", "Załamanie światła przez krople", "weather", requires=("rain_strength", "rain_lens_strength"), advanced=True),
    _spec("rain_vector_field_strength", "Pole deszczu", "weather", requires=("rain_strength", "rain_vector_field_strength"), advanced=True),
    _spec("rain_vortex_strength", "Wiry deszczu", "weather", requires=("rain_strength", "rain_vortex_strength"), advanced=True),
    _spec("tyndall_strength", "Efekt Tyndalla", "weather", targets=("char",), requires=("rain_strength", "tyndall_strength"), advanced=True),
    _spec("dirt_flow_wind_strength", "Siła wiatru", "wind"),
    _spec("dirt_flow_air_angle", "Kierunek wiatru", "wind", minimum=-180, maximum=180, step=1, angle=True, unit="°"),
    _spec("night_strength", "Przyciemnienie sceny", "illumination", requires=("night_strength",)),
    _spec("night_light_strength", "Światło bazowe", "illumination", requires=("night_light_strength",)),
    _spec("night_light_warmth", "Temperatura światła", "illumination", requires=("night_light_strength",)),
    _spec("scene_camera_z", "Odległość kamery", "illumination", minimum=.35, maximum=4, targets=("char",), advanced=True),
    _spec("relief_bounce_depth", "Liczba odbić światła", "illumination", minimum=1, maximum=4, step=1, integer=True, targets=("char",), requires=("dark_relief_strength", "night_light_strength"), advanced=True),
    _spec("relief_bounce_strength", "Siła odbić światła", "illumination", targets=("char",), requires=("dark_relief_strength", "night_light_strength"), advanced=True),
    _spec("overhang_shadow_strength", "Cień daszka", "illumination", targets=("char",), requires=("overhang_shadow_strength",), advanced=True),
    _spec("overhang_shadow_depth", "Zasięg cienia", "illumination", maximum=.6, targets=("char",), requires=("overhang_shadow_strength",), advanced=True),
    _spec("overhang_shadow_skew", "Skos cienia", "illumination", minimum=-1, targets=("char",), requires=("overhang_shadow_strength",), advanced=True),
    _spec("water_film_strength", "Film wodny", "material", targets=("char",), requires=("water_film_strength",)),
    *[_spec(key, label, "material", targets=("char",), requires=("water_film_strength",), advanced=True) for key, label in (
        ("water_film_unevenness", "Nierówność filmu"), ("water_film_lens_strength", "Soczewka filmu"),
        ("water_film_contour_response", "Reakcja filmu na kontury"), ("water_film_gloss_strength", "Połysk filmu"))],
    *[_spec(key, label, "material", maximum=2, targets=("char",), requires=(key,)) for key, label in (
        ("plate_reflect_gradient_strength", "Cieniowanie tablicy"), ("plate_reflect_glare_strength", "Odblask tablicy"),
        ("plate_reflect_curve_strength", "Krzywizna tablicy"))],
    _spec("dark_relief_strength", "Wypukłość konturów", "relief", maximum=3, targets=("char",), requires=("dark_relief_strength",)),
    _spec("wet_mud_gloss_strength", "Połysk błota", "dirt", targets=("char",), requires=("wet_mud_gloss_strength",)),
    _spec("dirt_flow_points", "Liczba smug błota", "dirt", maximum=2000, step=1, integer=True, targets=("char",)),
    _spec("dirt_flow_mass", "Masa błota · min–max", "dirt", fields=("dirt_flow_mass_min", "dirt_flow_mass_max"), minimum=.05, maximum=2.8, targets=("char",)),
    _spec("dirt_flow_stickiness_range", "Lepkość · min–max", "dirt", fields=("dirt_flow_stickiness_min", "dirt_flow_stickiness_max"), targets=("char",)),
    _spec("dirt_flow_opacity", "Krycie · min–max", "dirt", fields=("dirt_flow_opacity_min", "dirt_flow_opacity_max"), targets=("char",)),
    *[_spec(key, label, "dirt", targets=("char",), advanced=True) for key, label in (
        ("dirt_flow_trail_length", "Długość smug"), ("dirt_flow_humidity", "Wilgotność błota"), ("vehicle_speed", "Ruch pojazdu"))],
    _spec("noise_strength", "Szum", "sensor", maximum=.08, step=.001, requires=("noise_strength",)),
    _spec("noise_grain_size", "Ziarno szumu", "sensor", minimum=1, maximum=12, step=1, integer=True, requires=("noise_strength",), advanced=True),
    _spec("blur_strength", "Rozmycie", "sensor", requires=("blur_strength",)),
    *[_spec(key, label, "sensor", requires=(key,), advanced=True) for key, label in (
        ("night_iso_noise_strength", "Szum ISO"), ("night_bloom_strength", "Poświata"),
        ("flare_strength", "Flara kamery"), ("overexposure_strength", "Prześwietlenie"))],
]
for _index in (1, 2, 3):
    _prefix = "traffic_headlight" if _index == 1 else f"traffic_headlight_{_index}"
    _power = f"{_prefix}_strength"
    SPECS.append(_spec(_power, f"{headlight_name(_index)} · moc", "illumination", requires=(_power,), advanced=True))
    for _axis in ("x", "y", "z"):
        SPECS.append(_spec(f"{_prefix}_source_world_{_axis}", f"R{_index} · położenie {_axis.upper()}", "illumination",
                           minimum=0 if _axis == "z" else -5, maximum=8 if _axis == "z" else 5,
                           requires=(_power,), advanced=True))
    SPECS.append(_spec(f"traffic_headlight_{_index}_cone", f"R{_index} · stożek światła", "illumination",
                       minimum=.02, maximum=2.5, requires=(_power,), advanced=True))
    SPECS.append(_spec(f"traffic_headlight_{_index}_source_radius", f"R{_index} · promień źródła", "illumination",
                       maximum=2.5, requires=(_power,), advanced=True))
# v2 remains an immutable compatibility contract for saved recipes.
LEGACY_SPEC_BY_KEY = {spec.key: spec for spec in SPECS}
TYPED_RANGE_SCHEMA = "augmentation_manual_ranges_v3"
# Public fields, using the existing editor's actual limits and step sizes.
_HIDDEN_KEYS = {'translate_limit','scale_limit','flare_strength','overexposure_strength'}
SPECS = [replace(s, requires=tuple(r for r in s.requires if r != s.key))
         for s in SPECS if s.key not in _HIDDEN_KEYS]
_STEP = {'rotation_limit':1,'noise_strength':.005,'rain_drop_size':.005,
         'plate_reflect_gradient_strength':.02,'plate_reflect_glare_strength':.02,
         'plate_reflect_curve_strength':.02,'dark_relief_strength':.02,
         'dirt_flow_mass':.05,'dirt_flow_stickiness_range':.05,'dirt_flow_opacity':.05,
         'dirt_flow_trail_length':.05,'dirt_flow_humidity':.05,'vehicle_speed':.05}
_ACTIVATION = {'night_strength','night_light_strength','rain_strength','water_film_strength',
               'overhang_shadow_strength','noise_strength','blur_strength','dirt_flow_points',
               'traffic_headlight_strength','traffic_headlight_2_strength','traffic_headlight_3_strength'}
SPECS = [replace(s,step=_STEP.get(s.key,s.step),activation=s.key in _ACTIVATION,
                 targets=('char',) if s.key.startswith('rain_edge_mist') else s.targets,
                 requires=() if s.key.startswith('relief_bounce') else s.requires,
                 minimum=-3 if 'source_world_' in s.key and not s.key.endswith('_z') else s.minimum,
                 maximum=3 if 'source_world_' in s.key and not s.key.endswith('_z') else s.maximum,
                 label='Noc · przyciemnienie' if s.key=='night_strength' else s.label)
         for s in SPECS]
SPECS += [
    _spec('contour_detection_sensitivity','Czułość konturów','relief',targets=('char',)),
    _spec('dirt_flow_stop_on_dark_contour','Zatrzymuj błoto na konturze znaku','dirt',targets=('char',),kind='bool',step=1),
    _spec('geometry_border','Wypełnienie brzegu','geometry',targets=('char',),kind='enum',
          choices=('constant_black','constant_gray','constant_background'),
          note='Dotyczy wyłącznie Oryginalnego. Auto i Własny mają czarne pole poza powierzchnią.'),
    _spec('relief_profile_preset','Profil przekroju','relief',targets=('char',),kind='enum',
          choices=('rounded','flat','soft','sharp','worn','custom')),
    _spec('relief_profile_curve','Węzły profilu własnego','relief',targets=('char',),kind='curve',advanced=True,
          fixed_reason='Stałe: powiązane węzły krzywej muszą zachować monotoniczność. Można losować istniejące profile przekroju, w tym aktualny własny.'),
]
for _index in (1,2,3):
    _prefix='traffic_headlight' if _index==1 else f'traffic_headlight_{_index}'
    for _axis in ('x','y'):
        SPECS.append(_spec(f'{_prefix}_target_world_{_axis}',f'R{_index} · cel {_axis.upper()}',
            'illumination',minimum=-.5 if _axis=='x' else -.6,maximum=.5 if _axis=='x' else .6,
            advanced=True,requires=(f'{_prefix}_strength',),
            note='Cel leży na powierzchni obrazu. Granice Y wynikają z proporcji konkretnego źródła.'))
    for _channel in ('r','g','b'):
        SPECS.append(_spec(f'traffic_headlight_{_index}_{_channel}',f'R{_index} · kolor {_channel.upper()}',
            'illumination',advanced=True,requires=(f'{_prefix}_strength',),note='Składowa RGB 0–1, bez konwersji do temperatury barwowej.'))
SPECS=[replace(s,unit=' j. sceny',note=(s.note+' Szerokość źródła = 1 jednostka sceny; nie są to cm ani piksele.').strip())
       if '_world_' in s.key or s.key=='scene_camera_z' else s for s in SPECS]
_DEPENDENCY_NOTES={
    'water_film_lens_strength':'Dotychczasowy renderer tworzy minimalną warstwę dla jawnie ustawionego soczewkowania. Samo losowanie podparametru nie włącza wyłączonej warstwy.',
    'night_light_warmth':'Barwa ambientu; w recepturach bez jawnego RGB także barwa reflektorów.',
    'wet_mud_gloss_strength':'W istniejącym modelu wzmacnia również odbicia i relief przy reflektorach, także bez grudek błota.',
}
SPECS=[replace(s,requires=(),note=_DEPENDENCY_NOTES[s.key]) if s.key in _DEPENDENCY_NOTES else s for s in SPECS]
SPEC_BY_KEY = {spec.key: spec for spec in SPECS}
FIELD_TO_SPEC = {field:spec for spec in SPECS for field in spec.fields}


def resolved_spec(spec, source_size=None):
    if spec.key.endswith('_target_world_y') and source_size:
        width,height=source_size
        half=max(.08,min(1.2,height/max(1,width)))/2
        return replace(spec,minimum=-half,maximum=half)
    return spec


def _scene_specs():
    from .plate_scene_profile import scene_specs
    return scene_specs()


def public_specs(target, source_size=None, *, spatial=None, source_layout=None):
    items = [resolved_spec(s,source_size) for s in SPECS if target in s.targets]
    if spatial in (None,"mt") and target == "plate":
        from .mt_scene_profile import specs
        items.extend(specs())
    if spatial and target == "char":
        from .plate_scene_profile import UNIFIED, supported, current_specs
        items = [s for s in items if s.key != "plate_reflect_curve_strength"]
        items.extend(s for s in _scene_specs() if supported(s.key, spatial))
        if spatial in UNIFIED:
            items = current_specs(items, spatial)
    from .plate_scene_profile import CURRENT
    if spatial==CURRENT and source_layout=='single_row':
        items=[replace(s,step=2,note='Jednorzędowe: 0 lub 2 opaski.') if s.key=='strap_count' else s for s in items]
    return items


def _spec_by_key(key):
    if isinstance(key,str) and key.startswith("mt_"):
        from .mt_scene_profile import specs
        return next((s for s in specs() if s.key == key),None)
    if key in SPEC_BY_KEY:
        return SPEC_BY_KEY[key]
    return next((s for s in _scene_specs() if s.key == key), None)


def is_range_config(value):
    return isinstance(value, dict) and value.get("schema") in (RANGE_SCHEMA,TYPED_RANGE_SCHEMA)


def _number(value, default=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def normalize_range_config(value, target, normalize_legacy):
    if value.get('schema')==TYPED_RANGE_SCHEMA:
        return normalize_typed_ranges(value,target,normalize_legacy)
    legacy = value.get("legacy", {})
    if is_range_config(legacy):
        legacy = {}
    overrides = {}
    raw = value.get("overrides", {})
    if isinstance(raw, dict):
        for key, state in raw.items():
            spec = LEGACY_SPEC_BY_KEY.get(key)
            if spec is None or target not in spec.targets or not isinstance(state, dict):
                continue
            ceiling = 180 if spec.angle else spec.maximum - spec.minimum
            delta = max(0.0, min(ceiling, _number(state.get("delta"))))
            if spec.integer:
                delta = float(round(delta))
            overrides[key] = {"enabled": bool(state.get("enabled")) and delta > 0, "delta": delta}
    return {"schema": RANGE_SCHEMA, "target": target, "legacy": normalize_legacy(legacy, target), "overrides": overrides}


def unavailable_reason(spec, profile):
    target = getattr(profile, "task_target", "char")
    if target not in spec.targets:
        return "Dostępne tylko dla " + ("wycinka tablicy (MZ)." if spec.targets == ("char",) else "pełnej sceny (MT).")
    if any(_number(getattr(profile, key, 0)) < spec.minimum for key in spec.fields):
        return "Położenie jest automatyczne. Najpierw ustaw je w profilu."
    if any(abs(_number(getattr(profile, key, 0))) <= .001 for key in spec.requires):
        return "Efekt wyłączony w profilu. Włącz go w ustawieniach efektów."
    if spec.group in {"dirt", "wind"}:
        from .plate_scene_profile import has_v8_effects
        if spec.group=="wind" and has_v8_effects(profile):
            if not (profile.air_fog or profile.air_dust or profile.air_smoke or profile.camera_snow or profile.air_rain):
                return "Włącz mgłę, kurz w powietrzu, dym lub opady."
            return "Wiatr jest wyłączony w profilu." if spec.angle and not profile.dirt_flow_wind_strength else ""
        dirt = target == "char" and (getattr(profile, "dirt_flow_points", 0) > 0 or getattr(profile, "dirt_flow_strength", 0) > .001)
        rain = getattr(profile, "rain_strength", 0) > .001
        if not dirt and (spec.group == "dirt" or not rain):
            return "Włącz zabrudzenia w profilu." if spec.group == "dirt" else "Wiatr wymaga włączonego deszczu lub zabrudzeń."
    if spec.angle and getattr(profile, "dirt_flow_wind_strength", 0) <= .001:
        return "Wiatr jest wyłączony w profilu."
    if spec.key.startswith("traffic_headlight"):
        index = 2 if "headlight_2" in spec.key else 3 if "headlight_3" in spec.key else 1
        if int(getattr(profile, "traffic_headlight_count", 0)) < index:
            return f"{headlight_name(index)} jest wyłączony w profilu."
    return ""


def range_bounds(spec, profile, delta, *, bounded=False):
    """Scalar bounds, or a common offset for a range pair / circular angle."""
    values = [_number(getattr(profile, key)) for key in spec.fields]
    if spec.angle:
        if bounded:
            return max(-delta,spec.minimum-values[0]),min(delta,spec.maximum-values[0])
        return -delta, delta
    if len(values) > 1:
        return max(-delta, spec.minimum - min(values)), min(delta, spec.maximum - max(values))
    low,high=max(spec.minimum,values[0]-delta),min(spec.maximum,values[0]+delta)
    # A target-Y range made on a taller source can lie beyond a shorter one.
    # Use its actual boundary, never a value outside the resolved scene limits.
    if high<low:
        anchor=max(spec.minimum,min(spec.maximum,values[0]))
        return anchor,anchor
    return low,high


def sample_explicit_ranges(base, legacy_sample, config, seed, source_size=None, receipt=None,source_layout=None):
    if config.get('schema')==TYPED_RANGE_SCHEMA:
        return sample_typed_ranges(base,legacy_sample,config,seed,source_size,receipt,source_layout)
    updates = {}
    for key, state in config.get("overrides", {}).items():
        spec = LEGACY_SPEC_BY_KEY[key]
        # An override always replaces the legacy choice, even when the effect is off.
        updates.update({field: getattr(base, field) for field in spec.fields})
        if not state["enabled"] or unavailable_reason(spec, base):
            continue
        low, high = range_bounds(spec, base, state["delta"])
        if high <= low:
            sampled = low
        else:
            digest = hashlib.sha256(f"{seed}:{key}".encode("ascii")).digest()
            rng = random.Random(int.from_bytes(digest[:8], "big"))
            center = 0 if spec.angle or len(spec.fields) > 1 else float(getattr(base, key))
            sampled = rng.triangular(low, high, max(low, min(high, center)))
        if spec.integer:
            sampled = max(math.ceil(low), min(math.floor(high), round(sampled)))
        for field in spec.fields:
            value = float(getattr(base, field)) + sampled if len(spec.fields) > 1 or spec.angle else sampled
            if spec.angle:
                value = (value + 180) % 360 - 180
            updates[field] = int(value) if spec.integer else value
    return replace(legacy_sample, **updates, manual_randomness=config).normalized()


def legacy_amount(config, field):
    for group in config.get("groups", {}).values():
        state = group.get("fields", {}).get(field, {})
        if group.get("enabled") and state.get("enabled"):
            return _number(group.get("amount")) * _number(state.get("amount")) / 100
    return 0.0


class LegacyRangeDraft:
    """A detached edit transaction. Untouched legacy presets remain byte-equivalent data."""
    def __init__(self, profile):
        self.profile = profile.normalized()
        self.original = deepcopy(self.profile.manual_randomness)
        self.legacy = deepcopy(self.original.get("legacy", {}) if is_range_config(self.original) else self.original)
        self.overrides = deepcopy(self.original.get("overrides", {}) if is_range_config(self.original) else {})

    def state(self, spec):
        if spec.key in self.overrides:
            state = self.overrides[spec.key]
            return ("range" if state["enabled"] else "fixed"), state["delta"]
        amounts = [legacy_amount(self.legacy, field) for field in spec.fields]
        return ("legacy" if any(amounts) else "fixed"), self.default_delta(spec)

    def default_delta(self, spec):
        value = max(abs(float(getattr(self.profile, key))) for key in spec.fields)
        delta = max(spec.step, min((spec.maximum - spec.minimum) / 4, value * .1))
        return float(max(1, round(delta))) if spec.integer else delta

    def set(self, spec, enabled, delta):
        if unavailable_reason(spec, self.profile):
            raise ValueError(unavailable_reason(spec, self.profile))
        try:
            value = float(str(delta).replace(",", "."))
        except (TypeError, ValueError):
            raise ValueError("Podaj liczbę; możesz użyć przecinka jako separatora.") from None
        ceiling = 180 if spec.angle else spec.maximum - spec.minimum
        if not math.isfinite(value) or not 0 <= value <= ceiling:
            raise ValueError(f"Podaj odchylenie od 0 do {ceiling:g}.")
        if spec.integer and value != round(value):
            raise ValueError("Ten parametr wymaga liczby całkowitej.")
        self.overrides[spec.key] = {"enabled": bool(enabled) and value > 0, "delta": value}

    @property
    def changed(self):
        initial = self.original.get("overrides", {}) if is_range_config(self.original) else {}
        return self.overrides != initial

    def export(self):
        if not self.changed:
            return deepcopy(self.original)
        return {"schema": RANGE_SCHEMA, "target": self.profile.task_target,
                "legacy": deepcopy(self.legacy), "overrides": deepcopy(self.overrides)}


PROFILE_DESCRIPTIONS = {
    'fixed':'Stałe parametry efektów. Wewnętrzny układ kropli, smug i szumu nadal wynika z ziarna próbki.',
    'soft':'Małe odchylenia aktywnych parametrów. Rozkład normalny ograniczony do bezpiecznych granic; bez drugiego poszerzenia.',
    'realistic':'Dotychczasowe umiarkowane odchylenia aktywnych parametrów, z szerszym rozrzutem sceny. Nazwa nie jest pomiarem realizmu optycznego.',
    'wide':'Dotychczasowy szeroki rozrzut do prób skrajnych. Nie stanowi potwierdzenia realizmu.',
    'manual':'Własne zakresy, prawdopodobieństwa i warianty. Niezmienione pola zachowują profil, od którego rozpoczęto edycję.',
}


def normalize_typed_ranges(value,target,normalize_legacy):
    inherited=value.get('inherited',{})
    if isinstance(inherited,dict) and inherited.get('schema')==TYPED_RANGE_SCHEMA:inherited={}
    mode=value.get('base_mode','fixed')
    if mode not in ('fixed','soft','realistic','wide','manual'):mode='fixed'
    overrides={}
    for key,raw in value.get('overrides',{}).items():
        spec=_spec_by_key(key)
        if spec is None or target not in spec.targets or spec.fixed_reason or not isinstance(raw,dict):continue
        state={}
        if spec.kind=='bool':
            state={'probability':max(0.,min(100.,_number(raw.get('probability'),100)))}
        elif spec.kind=='enum':
            state={'choices':[v for v in raw.get('choices',[]) if v in spec.choices]}
            if not state['choices']:continue
        else:
            bounded=spec.angle and raw.get('bounded') is True
            ceiling=180 if spec.angle and not bounded else spec.maximum-spec.minimum
            delta=max(0.,min(ceiling,_number(raw.get('delta'))))
            if spec.integer:delta=float(round(delta))
            state={'enabled':bool(raw.get('enabled')) and delta>0,'delta':delta}
            if bounded:state['bounded']=True
            if raw.get('inherit_value'):state['inherit_value']=True
            if 'probability' in raw and spec.activation:
                state['probability']=max(0.,min(100.,_number(raw['probability'])))
        overrides[key]=state
    return dict(schema=TYPED_RANGE_SCHEMA,target=target,base_mode=mode,
                inherited=normalize_legacy(inherited,target),overrides=overrides)


def dependency_note(spec,profile):
    if spec.fixed_reason:return spec.fixed_reason
    reasons=[]
    for field in spec.requires:
        if abs(_number(getattr(profile,field,0)))<=.001:
            label=FIELD_TO_SPEC.get(field) or _spec_by_key(field)
            reasons.append((label.label if label else field)+' jest wyłączone')
    if spec.key.startswith('relief_bounce'):
        reasons.append('odbicia wymagają głębi większej niż 1; wpływ zależy od konturów i padającego światła. Sama siła przy głębi 1 nie zmienia obrazu')
    if spec.key in ('dirt_flow_wind_strength','dirt_flow_air_angle'):
        from .plate_scene_profile import has_v8_effects
        reasons.append('wiatr odchyla opady i kłęby mgły, kurzu i dymu oraz zmienia zawirowania'
                       if has_v8_effects(profile) else 'wiatr działa na deszcz lub błoto')
    if spec.group=='dirt' and spec.key in SPEC_BY_KEY and spec.key not in ('dirt_flow_points','wet_mud_gloss_strength'):
        reasons.append('wymaga grudek błota')
    return '; '.join(reasons)+('. Zakres nie włącza efektu nadrzędnego.' if reasons else '')


def sample_typed_ranges(base,inherited,config,seed,source_size=None,receipt=None,source_layout=None):
    updates={};drawn={};gates={}
    for key,state in config.get('overrides',{}).items():
        spec=resolved_spec(_spec_by_key(key),source_size)
        if not hasattr(base, spec.key) and spec.key not in SPEC_BY_KEY:
            raise ValueError("Zakres wymaga proceduralnej sceny przestrzennej.")
        digest=hashlib.sha256(f'{seed}:{key}'.encode('ascii')).digest()
        rng=random.Random(int.from_bytes(digest[:8],'big'))
        if spec.kind=='bool':
            probability=state['probability']
            updates[key]=probability>=100 or (probability>0 and rng.random()<probability/100)
            drawn[key]=updates[key]
            continue
        if spec.kind=='enum':
            updates[key]=rng.choice(state['choices'])
            drawn[key]=updates[key]
            continue
        if not state.get('inherit_value'):updates.update({f:getattr(base,f) for f in spec.fields})
        if state.get('enabled'):
            low,high=range_bounds(spec,base,state['delta'],bounded=state.get('bounded',False))
            center=0 if spec.angle or len(spec.fields)>1 else float(getattr(base,key))
            value=low if high<=low else rng.triangular(low,high,max(low,min(high,center)))
            unrounded=value
            # New v3 samples respect the public control's step. v2 is unchanged.
            value=round(value/spec.step)*spec.step
            value=max(low,min(high,value))
            from .plate_scene_profile import is_current
            if key=='strap_count' and source_layout=='single_row' and is_current(base):
                allowed=[n for n in (0,2) if low<=n<=high]
                # Imported fractional/narrow ranges may contain no valid count.
                # Keep the physical domain authoritative; a tie uses the pair.
                if not allowed:allowed=[min((2,0),key=lambda n:abs(n-unrounded))]
                value=min(allowed,key=lambda n:abs(n-unrounded))
                if receipt is not None:receipt.setdefault('domains',{})[key]=allowed
            for field in spec.fields:
                v=float(getattr(base,field))+value if spec.angle or len(spec.fields)>1 else value
                if spec.angle:
                    # The canonical wind direction is [-180,180). Do not wrap
                    # the upper endpoint of a clamped, non-circular interval.
                    v=min(v,180.-1e-7) if state.get('bounded') else (v+180)%360-180
                updates[field]=int(round(v)) if spec.integer else v
        if key=='strap_count' and source_layout=='single_row' and 'probability' in state:
            from .plate_scene_profile import is_current
            if is_current(base) and updates.get(key,getattr(inherited,key))==1:
                updates[key]=2
        drawn.update({field:updates.get(field,getattr(inherited,field)) for field in spec.fields})
        probability=state.get('probability',100)
        if spec.activation:
            gates[key]=not (probability<=0 or (probability<100 and rng.random()>=probability/100))
            if not gates[key]:updates[key]=0
    # Keep the existing independent lens in archived/base recipes. A new random
    # child must not activate an otherwise disabled film, nor bypass its gate.
    film=updates.get('water_film_strength',inherited.water_film_strength)
    if gates.get('water_film_strength') is False or (
            base.water_film_strength<=.001 and base.water_film_lens_strength<=.001 and film<=.001
            and 'water_film_lens_strength' in config.get('overrides',{})):
        updates['water_film_lens_strength']=0.
    for index,key in enumerate(('traffic_headlight_strength','traffic_headlight_2_strength','traffic_headlight_3_strength'),1):
        if key in updates and updates[key]>.001:
            updates['traffic_headlight_count']=max(index,updates.get('traffic_headlight_count',inherited.traffic_headlight_count))
    if 'blur_strength' in updates:updates['blur_enabled']=updates['blur_strength']>.001
    if updates.get('dirt_flow_points',1)==0:updates['dirt_flow_strength']=0.
    if receipt is not None:receipt.update(drawn=drawn,gates=gates,applied_overrides=deepcopy(updates))
    return replace(inherited,**updates,manual_randomness=config).normalized()


class _BoundaryRandom(random.Random):
    """Ask the native clamped sampler for its endpoint envelopes (no image render)."""
    def __init__(self,sign,width_sign):
        super().__init__(0);self.sign=sign;self.width_sign=width_sign;self.range_pair_phase=''
    def gauss(self,mu=0.,sigma=1.):
        return mu+(self.width_sign if self.range_pair_phase=='width' else self.sign)*1e100
    def uniform(self,a,b):return min(a,b) if self.sign<0 else max(a,b)


def native_profile_bounds(profile):
    from .dataset_augmentation import _jitter_augmentation_profile
    config=profile.manual_randomness
    if profile.randomness_mode=='manual' and is_range_config(config):
        typed=config['schema']==TYPED_RANGE_SCHEMA
        inherited=replace(profile,randomness_mode=config['base_mode'] if typed else 'manual',
                          manual_randomness=config['inherited'] if typed else config['legacy'])
        result=native_profile_bounds(inherited)
        registry=SPEC_BY_KEY if typed else LEGACY_SPEC_BY_KEY
        for key,state in config['overrides'].items():
            spec=_spec_by_key(key) if typed else registry[key]
            if spec.kind!='number':continue
            lo,hi=range_bounds(spec,profile,state.get('delta',0),bounded=state.get('bounded',False)) if state.get('enabled') else (0.,0.)
            for field in spec.fields:
                base=float(getattr(profile,field))
                if state.get('inherit_value'):bounds=result.get(field,(base,base))
                elif not state.get('enabled'):bounds=(base,base)
                elif len(spec.fields)>1 or spec.angle:bounds=(base+lo,base+hi)
                else:bounds=(lo,hi)
                if spec.angle and (bounds[0]<-180 or bounds[1]>180):bounds=(-180.,180.)
                if state.get('probability',100)<100:bounds=(min(0.,bounds[0]),max(0.,bounds[1]))
                result[field]=bounds
        return result
    samples=[_jitter_augmentation_profile(profile,_BoundaryRandom(sign,width))
             for sign in (-1,1) for width in (-1,1)]
    result={}
    for spec in public_specs(profile.task_target, spatial="mt" if hasattr(profile,"frame_version") else getattr(profile, "scene_version", False)):
        if spec.kind!='number':continue
        for field in spec.fields:
            values=[float(getattr(sample,field)) for sample in samples]
            result[field]=(min(values),max(values))
    return result


def sampling_receipt(base, sampled, source_size=None, decisions=None):
    """Record requested/sampled/effective recipe separately from pixel visibility."""
    from .dataset_augmentation import _effective_image_profile,describe_augmentation_components,effective_water_film_strength
    effective=_effective_image_profile(sampled)
    effective=replace(effective,water_film_strength=effective_water_film_strength(effective))
    decisions=decisions or {}
    components=describe_augmentation_components(effective)
    return dict(schema='alpr.augmentation_sampling.v3',policy=base.randomness_mode,
        configuration=deepcopy(base.manual_randomness),
        fields={s.key:dict(requested={f:getattr(base,f) for f in s.fields},
                          sampled={f:decisions.get('drawn',{}).get(f,getattr(sampled,f)) for f in s.fields},
                          passed_to_renderer={f:getattr(sampled,f) for f in s.fields},
                          effective={f:getattr(effective,f) for f in s.fields},
                          dependency=dependency_note(s,effective)) for s in public_specs(base.task_target,source_size,spatial="mt" if hasattr(base,"frame_version") else getattr(base, "scene_version", False))},
        effective_components=components,decisions=deepcopy(decisions),
        qualification='Recipe activation is not proof of changed pixels or optical realism.')


class RangeDraft(LegacyRangeDraft):
    """Detached transaction; browsing a profile never changes its sampler."""
    def __init__(self,profile,source_size=None):
        self.profile=profile.normalized();self.source_size=source_size
        self.original=deepcopy(self.profile.manual_randomness)
        self.initial_mode=self.profile.randomness_mode
        typed=self.initial_mode=='manual' and self.original.get('schema')==TYPED_RANGE_SCHEMA
        self.base_mode=self.original.get('base_mode',self.initial_mode) if typed else self.initial_mode
        self.legacy=deepcopy(self.original.get('inherited',{}) if typed else self.original)
        self.overrides=deepcopy(self.original.get('overrides',{}) if typed else {})
        self.initial_overrides=deepcopy(self.overrides)
        self.bounds=native_profile_bounds(self.inherited_profile())

    def inherited_profile(self):
        return replace(self.profile,randomness_mode=self.base_mode,manual_randomness=self.legacy)

    def state(self,spec):
        if spec.fixed_reason:return 'fixed',0.
        if spec.key in self.overrides:
            state=self.overrides[spec.key]
            if spec.kind=='bool':return ('typed' if 0<state.get('probability',0)<100 else 'fixed'),0.
            if spec.kind=='enum':return ('typed' if len(state.get('choices',[]))>1 else 'fixed'),0.
            if not state.get('inherit_value'):
                return ('range' if state.get('enabled') else 'fixed'),state.get('delta',0.)
        if spec.kind!='number':return 'fixed',0.
        varying=any(self.bounds.get(field,(0,0))[0]!=self.bounds.get(field,(0,0))[1] for field in spec.fields)
        return ('legacy' if varying else 'fixed'),self.default_delta(spec)

    def default_delta(self,spec):
        if spec.kind!='number':return 0.
        return super().default_delta(spec)

    def set(self,spec,enabled,delta,*,bounded=False):
        if spec.fixed_reason:raise ValueError(spec.fixed_reason)
        if spec.kind!='number':raise ValueError('Ten parametr wymaga prawdopodobieństwa lub wariantów.')
        try:value=float(str(delta).replace(',','.'))
        except (ValueError,TypeError):raise ValueError('Podaj poprawną liczbę.') from None
        ceiling=180 if spec.angle and not bounded else spec.maximum-spec.minimum
        if not math.isfinite(value) or not 0<=value<=ceiling:raise ValueError(f'Odchylenie musi należeć do 0–{ceiling:g}.')
        if spec.integer and value!=round(value):raise ValueError('Wymagana liczba całkowita.')
        old=self.overrides.get(spec.key,{})
        self.overrides[spec.key]=dict(enabled=bool(enabled) and value>0,delta=value,
            **({'probability':old['probability']} if 'probability' in old else {}))
        if spec.angle and bounded:self.overrides[spec.key]['bounded']=True

    def set_probability(self,spec,probability):
        if not(spec.kind=='bool' or spec.activation):raise ValueError('Parametr nie jest włącznikiem efektu.')
        value=float(str(probability).replace(',','.'))
        if not math.isfinite(value) or not 0<=value<=100:raise ValueError('Prawdopodobieństwo: 0–100%.')
        state=deepcopy(self.overrides.get(spec.key,{}))
        if spec.kind!='bool' and not state:state=dict(enabled=False,delta=0.,inherit_value=True)
        state['probability']=value;self.overrides[spec.key]=state

    def set_choices(self,spec,choices):
        values=list(dict.fromkeys(choices))
        if spec.kind!='enum' or not values or any(v not in spec.choices for v in values):
            raise ValueError('Wskaż co najmniej jeden istniejący wariant.')
        self.overrides[spec.key]={'choices':values}

    def is_sampled(self,spec):
        p=self.overrides.get(spec.key,{}).get('probability',100)
        return self.state(spec)[0]!='fixed' or 0<p<100

    @property
    def changed(self):return self.overrides!=self.initial_overrides

    def export(self):
        if not self.changed:return deepcopy(self.original)
        return dict(schema=TYPED_RANGE_SCHEMA,target=self.profile.task_target,base_mode=self.base_mode,
                    inherited=deepcopy(self.legacy),overrides=deepcopy(self.overrides))

    def render_profile(self):
        return replace(self.profile,randomness_mode='manual' if self.changed else self.initial_mode,manual_randomness=self.export())

    def summary(self,spec):
        mode,delta=self.state(spec)
        state=self.overrides.get(spec.key,{})
        if spec.fixed_reason:
            value=getattr(self.profile,spec.key)
            return spec.fixed_reason+' Baza (x, y): '+', '.join(f'({x:g}, {y:g})' for x,y in value) if spec.kind=='curve' else spec.fixed_reason
        if spec.kind=='bool':
            p=state.get('probability',100 if getattr(self.profile,spec.key) else 0)
            return f'Włączone w {p:g}% prób. Każdy obraz jest osobnym losowaniem, nie wymuszoną kwotą.'
        if spec.kind=='enum':return 'Warianty: '+', '.join(state.get('choices',[str(getattr(self.profile,spec.key))]))
        if mode=='legacy':
            ranges=['%.4g–%.4g'%self.bounds[f] for f in spec.fields]
            from .dataset_augmentation import describe_augmentation_randomness_mode
            text='Profil '+describe_augmentation_randomness_mode(self.base_mode)+': '+ ' / '.join(ranges)+'. Rozkład normalny z ograniczeniem; pola mogą być zależne.'
        elif mode=='range':
            lo,hi=range_bounds(spec,self.profile,delta)
            if len(spec.fields)>1:
                text='Granice przedziału przesuwane razem: '+', '.join(f'{label}: {getattr(self.profile,f)+lo:g}–{getattr(self.profile,f)+hi:g}' for label,f in zip(('min','max'),spec.fields))+'. Wewnątrz efektu losowane są pojedyncze krople/grudki.'
            elif spec.angle:text=f'Kierunek bazowy ±{delta:g}°, z przejściem przez ±180°.'
            else:text=f'W serii: {lo:g}–{hi:g}; rozkład trójkątny wokół bazy, krok {spec.step:g}.'
        else:text='Stała wartość bazowa.'
        if 'probability' in state:text+=f" Aktywacja: {state['probability']:g}% na obraz; nie jest to kwota serii."
        if spec.activation and not state.get('enabled') and _number(getattr(self.profile,spec.key))<=.001:
            if spec.key=='water_film_strength' and self.profile.water_film_lens_strength>.001 and state.get('probability',100)>0:
                text+=' Intensywność bazowa 0; soczewkowanie nadal tworzy minimalną warstwę wody. Aktywacja 0% wyłącza oba składniki.'
            else:
                text+=' Intensywność bazowa 0: efekt pozostaje wyłączony.'
        note=dependency_note(spec,self.profile)
        return text+(' '+note if note else '')+(' '+spec.note if spec.note else '')
