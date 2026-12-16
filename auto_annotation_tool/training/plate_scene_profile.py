"""Versioned procedural MZ scene. Legacy AugmentationProfile has no new fields."""
from dataclasses import asdict, dataclass, replace
import math

from .dataset_augmentation import AugmentationProfile
from .effect_names import plate_light_name

VERSION = "pl_plate_surface_v2"


@dataclass(frozen=True)
class Parameter:
    key: str
    label: str
    group: str
    minimum: float = 0.
    maximum: float = 100.
    step: float = 1.
    unit: str = "%"
    primary: bool = True
    advanced: bool = False


OPTICAL = (
    Parameter("lens_flare", "Flara obiektywu", "sensor"),
    Parameter("prism", "Rozszczepienie światła", "sensor"),
    Parameter("interference", "Interferencja", "sensor"),
    Parameter("bokeh", "Bokeh", "sensor"),
    Parameter("starburst", "Efekt gwiazdy", "sensor"),
    Parameter("crepuscular", "Promienie zmierzchowe", "sensor"),
)
OPTICAL_KEYS = frozenset(item.key for item in OPTICAL)
FRAME_RAIN = frozenset(k for k in AugmentationProfile.__dataclass_fields__
                       if k.startswith("rain_") or k == "tyndall_strength")

PARAMETERS = (
    Parameter("bend_mm", "Wygięcie poziome", "geometry", -24, 24, .5, "mm"),
    Parameter("vertical_mm", "Wygięcie pionowe", "geometry", -4, 4, .1, "mm"),
    Parameter("asymmetry", "Asymetria wygięcia", "geometry", -100, 100, primary=False),
    Parameter("rim_mm", "Wypukły rant", "material", 0, 3, .1, "mm"),
    Parameter("gloss", "Połysk powierzchni", "material"),
    Parameter("strap_count", "Liczba opasek", "mounts", 0, 2, 1, ""),
    Parameter("strap_x", "Położenie opaski", "mounts", 12, 88, primary=False),
    Parameter("strap_width", "Szerokość opaski", "mounts", 2, 12, .5, "mm", False),
    Parameter("strap_height", "Grubość opaski", "mounts", .4, 2.4, .1, "mm", False, True),
    Parameter("strap_angle", "Kąt opaski", "mounts", -6, 6, .5, "°", False),
    Parameter("strap_head", "Głowica", "mounts", 2, 7, .5, "mm", False, True),
    Parameter("strap_tail", "Wystająca końcówka", "mounts", 0, 36, 1, "mm", False, True),
    Parameter("pressure_mm", "Miejscowe ugięcie", "mounts", 0, 3, .1, "mm", False, True),
    Parameter("fold_mm", "Zagięcie narożnika", "mounts", -12, 12, .5, "mm"),
    Parameter("dent_mm", "Głębokość wgnieceń", "mounts", 0, 8, .25, "mm"),
    Parameter("ripple_mm", "Falowanie", "mounts", 0, 3, .1, "mm", advanced=True),
    Parameter("rim_damage", "Uszkodzenie rantu", "mounts", advanced=True),
    Parameter("scratches", "Rysy i przytarcia", "mounts"),
    Parameter("wear", "Zużycie powierzchni", "mounts"),
    Parameter("mud_mm", "Grubość zabrudzenia", "dirt", 0, 10, .25, "mm"),
    Parameter("mud_cover", "Pokrycie", "dirt", primary=False),
    Parameter("mud_water", "Mokre błoto", "dirt", primary=False),
    Parameter("wet_plate", "Mokra tablica", "weather"),
    Parameter("plate_snow", "Śnieg na tablicy", "weather"),
    Parameter("slush", "Mokry śnieg", "weather"),
    Parameter("plate_frost", "Szron na tablicy", "weather"),
    Parameter("plate_ice", "Lód na tablicy", "weather"),
    Parameter("camera_drops", "Krople na szybie", "weather"),
    Parameter("camera_snow", "Śnieg w powietrzu", "weather"),
    Parameter("camera_frost", "Szron przed kamerą", "weather"),
    Parameter("camera_ice", "Lód przed kamerą", "weather"),
)
LAMP_FIELDS = tuple(
    Parameter(f"lamp{i}_{field}", f"{plate_light_name(i)} · {title}", "illumination",
              lo, hi, 1, unit, field == "enabled")
    for i in (1, 2) for field,title,lo,hi,unit in (
        ("enabled","Włącz lampkę",0,1,""), ("power","Natężenie",0,100,"%"),
        ("red","Czerwony",0,255,""), ("green","Zielony",0,255,""), ("blue","Niebieski",0,255,""),
        ("position","Położenie wzdłuż tablicy",0,100,"%"),
        ("offset","Wysunięcie przed tablicę",5,160,"mm"),
        ("aim_x","Punkt celowania w poziomie",0,100,"%"),
        ("aim_y","Punkt celowania w pionie",0,100,"%"),
        ("angle","Szerokość wiązki",10,156,"°")))
LAMP_SWITCHES = ("lamp1_enabled", "lamp2_enabled")
MOTION_FIELDS = (
    Parameter("motion_kmh", "Prędkość w płaszczyźnie tablicy", "sensor", 0,160,1,"km/h"),
    Parameter("motion_ms", "Czas ekspozycji", "sensor", .1,10,.1,"ms",False),
    Parameter("motion_direction", "Kierunek ruchu", "sensor", 0,360,1,"°",False),
)
SURFACE_DETAILS = (
    Parameter("ink_gloss", "Połysk znaków", "material"),
    Parameter("strap_gloss", "Połysk opaski", "mounts",primary=False),
    Parameter("water_spots", "Plamy wody na tablicy", "weather"),
    Parameter("plate_insects", "Owady na tablicy", "dirt"),
    Parameter("plate_dust", "Kurz na tablicy", "dirt"),
    Parameter("glass_insects", "Owady na szybie", "dirt"),
    Parameter("glass_dust", "Kurz na szybie", "dirt"),
    *LAMP_FIELDS,
    *MOTION_FIELDS,
)
DETAIL_KEYS = frozenset(s.key for s in SURFACE_DETAILS)
AIR_FIELDS = (
    Parameter("air_fog", "Mgła", "weather"),
    Parameter("air_dust", "Kurz w powietrzu", "weather"),
    Parameter("air_tint", "Odcień kurzu", "weather", -100, 100, primary=False),
    Parameter("air_smoke", "Dym", "weather"),
    Parameter("air_phase", "Rozwój kłębu", "weather", primary=False),
    Parameter("air_direction", "Kierunek unoszenia", "weather", 0,360,1,"°",False),
    Parameter("air_scatter", "Efekt Tyndalla", "weather", primary=False),
)
AIR_KEYS = frozenset(s.key for s in AIR_FIELDS)
COATING_FIELDS = (
    Parameter("sand_impacts", "Uderzenia piasku", "mounts"),
    Parameter("corrosion", "Korozja brzegów", "mounts"),
)
COATING_KEYS = frozenset(s.key for s in COATING_FIELDS)
RAIN_FIELD = Parameter("air_rain", "Deszcz w powietrzu", "weather")
RUST_SITES = {
    "fold_age": ("fold_mm", "narożnik"),
    "dent_age": ("dent_mm", "wgniecenia"),
    "rim_age": ("rim_damage", "rant"),
    "scratch_age": ("scratches", "rysy"),
    "wear_age": ("wear", "zużycie"),
    "sand_age": ("sand_impacts", "odpryski"),
    "edge_age": ("corrosion", "brzegi"),
}
AGE_FIELDS = tuple(Parameter(k, "Wiek korozji · "+name, "mounts", primary=False)
                   for k,(_,name) in RUST_SITES.items())
DENT_COUNT = Parameter("dent_count", "Liczba wgnieceń", "mounts", 0, 12, 1, "", False)
HOUSING_FIELDS = tuple(Parameter(f'lamp{i}_{key}',f'{plate_light_name(i)} · {label}','illumination',primary=False)
    for i in (1,2) for key,label in (('dirt','Zabrudzenie klosza'),('damage','Uszkodzenie lampki')))
HOUSINGS = {'legacy':'Dotychczasowa','bulb':'Żarówka','led':'LED'}
HOUSING_KEYS = tuple(f'lamp{i}_housing' for i in (1,2))
SURFACE_FLAGS = (Parameter('dent_peeling','Łuszczenie przy wgnieceniach','mounts',0,1,1,'',False),
                 Parameter('plate_seal','Nalepka holograficzna','material',0,1,1,''))
BOOLEAN_FIELDS = (*LAMP_SWITCHES,*(p.key for p in SURFACE_FLAGS))
NEW_SCENE_DEFAULTS = {**dict.fromkeys(HOUSING_KEYS,'bulb'),'dent_peeling':True,'plate_seal':True}
INTEGER_FIELDS = ("strap_count", "dent_count")
# Append only. The order of earlier fields is part of the seeded sampler.
SCENE_PARAMETERS = (PARAMETERS + OPTICAL + SURFACE_DETAILS + AIR_FIELDS + COATING_FIELDS
                    + (RAIN_FIELD, DENT_COUNT) + AGE_FIELDS + HOUSING_FIELDS + SURFACE_FLAGS)


def damage_requires(key):
    if key == "dent_count":
        return ("dent_mm",)
    if key in ("dent_age","dent_peeling"):
        return ("dent_count", "dent_mm")
    return (RUST_SITES[key][0],) if key in RUST_SITES else ()
TIES = {"black": "Opaska czarna", "translucent": "Opaska półprzezroczysta"}
LAMP_LAYOUTS = {"auto": "Automatycznie wg formatu", "pair": "Dwie lampki",
                "mini": "Pojedyncza lampka LED", "frame": "Ramka LED",
                "rear": "Dolne białe okienko lampy tylnej", "bolts": "Śruby LED M6"}
DOUBLE_LAYOUTS = {k:LAMP_LAYOUTS[k] for k in ("mini", "frame")}
FORMAT_LIGHTS = {"car_single":"pair", "car_reduced":"mini", "motorcycle":"rear", "moped":"rear"}


def lamp_layout(profile, geometry):
    if not has_format_lighting(profile):
        return "pair"
    return resolve_layout(profile.lamp_layout,profile.double_layout,geometry)


def resolve_layout(selection, double_layout, geometry):
    if selection != "auto":
        return selection
    if geometry == "car_double":
        return double_layout
    return FORMAT_LIGHTS.get(geometry, "pair")


@dataclass(frozen=True)
class PlateSceneProfile(AugmentationProfile):
    task_target: str = "char"
    scene_version: str = VERSION
    bend_mm: float = 0.
    vertical_mm: float = 0.
    asymmetry: float = 0.
    rim_mm: float = 0.
    gloss: float = 0.
    strap_count: int = 0
    strap_material: str = "black"
    strap_x: float = 36.
    strap_width: float = 6.
    strap_height: float = 1.
    strap_angle: float = 0.
    strap_head: float = 4.
    strap_tail: float = 12.
    pressure_mm: float = 1.
    fold_mm: float = 0.
    dent_mm: float = 0.
    ripple_mm: float = 0.
    rim_damage: float = 0.
    scratches: float = 0.
    wear: float = 0.
    mud_mm: float = 0.
    mud_cover: float = 22.
    mud_water: float = 0.
    wet_plate: float = 0.
    plate_snow: float = 0.
    slush: float = 0.
    plate_frost: float = 0.
    plate_ice: float = 0.
    camera_drops: float = 0.
    camera_snow: float = 0.
    camera_frost: float = 0.
    camera_ice: float = 0.
    lens_flare: float = 0.
    prism: float = 0.
    interference: float = 0.
    bokeh: float = 0.
    starburst: float = 0.
    crepuscular: float = 0.
    ink_gloss: float = 0.
    strap_gloss: float = 35.
    water_spots: float = 0.
    plate_insects: float = 0.
    plate_dust: float = 0.
    glass_insects: float = 0.
    glass_dust: float = 0.
    lamp1_enabled: bool = False
    lamp1_power: float = 65.
    lamp1_red: float = 255.
    lamp1_green: float = 235.
    lamp1_blue: float = 206.
    lamp1_position: float = 28.
    lamp1_offset: float = 48.
    lamp1_aim_x: float = 28.
    lamp1_aim_y: float = 58.
    lamp1_angle: float = 96.
    lamp2_enabled: bool = False
    lamp2_power: float = 65.
    lamp2_red: float = 255.
    lamp2_green: float = 235.
    lamp2_blue: float = 206.
    lamp2_position: float = 72.
    lamp2_offset: float = 48.
    lamp2_aim_x: float = 72.
    lamp2_aim_y: float = 58.
    lamp2_angle: float = 96.
    motion_kmh: float = 0.
    motion_ms: float = 1.
    motion_direction: float = 0.
    lamp_layout: str = "auto"
    double_layout: str = "mini"
    air_fog: float = 0.
    air_dust: float = 0.
    air_tint: float = 0.
    air_smoke: float = 0.
    air_phase: float = 38.
    air_direction: float = 90.
    air_scatter: float = 65.
    sand_impacts: float = 0.
    corrosion: float = 0.
    air_rain: float = 0.
    dent_count: int = 1
    fold_age: float = 0.
    dent_age: float = 0.
    rim_age: float = 0.
    scratch_age: float = 0.
    wear_age: float = 0.
    sand_age: float = 0.
    edge_age: float = 50.
    lamp1_housing: str = 'legacy'
    lamp2_housing: str = 'legacy'
    lamp1_dirt: float = 0.
    lamp2_dirt: float = 0.
    lamp1_damage: float = 0.
    lamp2_damage: float = 0.
    dent_peeling: bool = False
    plate_seal: bool = False
    # Only a migrated v9 preset carries its original material settings.
    # A new scene may also have legacy lamps, so they cannot identify a replay.
    v9_surface: tuple = ()

    def surface_settings(self):
        return (self.rim_mm, self.dent_mm, self.dent_count, self.plate_insects, self.glass_insects)

    @property
    def material_version(self):
        if self.v9_surface and self.v9_surface == self.surface_settings() and not self.dent_peeling:
            return SURFACE_V9
        return self.scene_version

    def normalized(self):
        if self.scene_version not in (VERSION, *UNIFIED) or self.task_target != "char":
            raise ValueError("Scena przestrzenna wymaga proceduralnej tablicy MZ.")
        if self.strap_material not in TIES or self.plate_reflect_curve_strength:
            raise ValueError("Nieznany materiał opaski lub jednoczesne użycie dwóch modeli wygięcia.")
        if self.lamp_layout not in LAMP_LAYOUTS or self.double_layout not in DOUBLE_LAYOUTS:
            raise ValueError("Układ oświetlenia")
        if not has_format_lighting(self) and (self.lamp_layout != "auto" or self.double_layout != "mini"):
            raise ValueError("Układ oświetlenia · ustawienie wymaga nowej wersji profilu.")
        values = dict(lamp_layout=self.lamp_layout, double_layout=self.double_layout)
        if self.v9_surface not in ((), []):
            if (not is_current(self) or not isinstance(self.v9_surface, (list, tuple))
                    or len(self.v9_surface) != len(self.surface_settings())
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in self.v9_surface)):
                raise ValueError("Nieprawidłowy zapis powierzchni profilu v9.")
            if tuple(self.v9_surface) == self.surface_settings() and not self.dent_peeling:
                values["v9_surface"] = self.surface_settings()
        for key in HOUSING_KEYS:
            value=getattr(self,key)
            if value not in HOUSINGS or (not is_current(self) and value!='legacy'):
                raise ValueError('Oprawa lampki')
            values[key]=value
        for spec in SCENE_PARAMETERS:
            value = float(getattr(self, spec.key))
            if not supported(spec.key, self.scene_version):
                if value != PlateSceneProfile.__dataclass_fields__[spec.key].default:
                    raise ValueError(f"{spec.label} · ustawienie wymaga nowej wersji profilu.")
                continue
            if not math.isfinite(value) or not spec.minimum <= value <= spec.maximum:
                raise ValueError(f"{spec.label} · zakres {spec.minimum:g}–{spec.maximum:g} {spec.unit}")
            if spec.key in BOOLEAN_FIELDS:
                if value not in (0.,1.):
                    raise ValueError(spec.label)
                value = bool(value)
            if spec.key in INTEGER_FIELDS:
                if not value.is_integer() or isinstance(getattr(self,spec.key),bool):
                    raise ValueError(f"{spec.label} musi być całkowita.")
                value = int(value)
            values[spec.key] = value
        base = super().normalized()
        data = asdict(base)
        if self.scene_version in UNIFIED:
            for field in retired_fields(self.scene_version):
                data.pop(field, None)
            data["blur_enabled"] = bool(base.blur_strength)
            data["rain_drop_size"] = (base.rain_drop_size_min + base.rain_drop_size_max) / 2
        return PlateSceneProfile(**data, **values, scene_version=self.scene_version,
                                 strap_material=self.strap_material)

    def active(self):
        return (formed_scene(self) and self.dark_relief_strength > 0) or any(
            getattr(self, spec.key) for spec in SCENE_PARAMETERS
            if spec.primary and (spec.key != "dent_mm" or self.dent_count))


def scene_from(base, **values):
    return PlateSceneProfile(**{**asdict(base), "plate_reflect_curve_strength": 0., **values}).normalized()


def vary(profile, rng, mode):
    """Continue the established sampler after all historic draws."""
    if not isinstance(profile, PlateSceneProfile) or mode not in ("soft", "realistic", "wide"):
        return profile
    fraction = {"soft": .03, "realistic": .06, "wide": .12}[mode]
    changes = {}
    for spec in SCENE_PARAMETERS:
        value = getattr(profile, spec.key)
        # A zero-valued property must not shift another physical layer's draw.
        if not supported(spec.key, profile.scene_version):
            continue
        draw = rng.uniform(-1.,1.) if physical_ink(profile) else None
        if value == 0 or spec.key in INTEGER_FIELDS or spec.key in BOOLEAN_FIELDS:
            continue
        if any(not getattr(profile, parent) for parent in damage_requires(spec.key)):
            continue
        if spec.key.startswith("lamp") and not getattr(profile,spec.key.split("_")[0]+"_enabled"):
            continue
        if spec.key.startswith("motion_") and not profile.motion_kmh and not (
                spec.key=="motion_ms" and has_v8_effects(profile) and (profile.air_rain or profile.camera_snow)):
            continue
        if spec.key == "air_tint" and not profile.air_dust:
            continue
        if spec.key in AIR_KEYS and not (profile.air_dust or profile.air_fog or profile.air_smoke
                or (has_v8_effects(profile) and spec.key=="air_scatter" and (profile.camera_snow or profile.air_rain))):
            continue
        if spec.key.startswith("strap_") and not profile.strap_count:
            continue
        delta = abs(value)*fraction
        low, high = max(spec.minimum,value-delta), min(spec.maximum,value+delta)
        changes[spec.key] = (rng.uniform(low,high) if draw is None else low+(draw+1.)*.5*(high-low))
    return replace(profile, **changes)

def scene_specs():
    from .augmentation_ranges import RangeSpec
    specs = [RangeSpec(s.key, s.label, s.group, (s.key,), minimum=s.minimum, maximum=s.maximum,
                       step=s.step, targets=("char",), advanced=s.advanced, integer=s.key in INTEGER_FIELDS,
                       kind="bool" if s.key in BOOLEAN_FIELDS else "number",
                       requires=("strap_count",) if s.key=="strap_gloss" else
                                ("air_dust",) if s.key=="air_tint" else
                                (s.key.split("_")[0]+"_enabled",)
                                if s.key.startswith("lamp") and s.key not in LAMP_SWITCHES else
                                ("motion_kmh",) if s.key in ("motion_ms","motion_direction") else damage_requires(s.key),
                       unit=(" "+s.unit if s.unit else ""), activation=s.primary)
             for s in SCENE_PARAMETERS]
    specs.append(RangeSpec("strap_material", "Materiał opaski", "mounts", ("strap_material",),
                           targets=("char",), kind="enum", choices=tuple(TIES)))
    specs.extend(RangeSpec(key,f'{plate_light_name(i)} · Oprawa lampki','illumination',(key,),targets=('char',),
                 kind='enum',choices=tuple(HOUSINGS),requires=(f'lamp{i}_enabled',))
                 for i,key in enumerate(HOUSING_KEYS,1))
    return specs

# The v2 reader remains available for a frozen manifest. New work has one
# shape, one wet material, one mud layer and a separate camera medium.
RELIEF_LABEL = "Wypukłość znaków"
PREVIOUS = "pl_plate_surface_v3"
SURFACE_V4 = "pl_plate_surface_v4"
SURFACE_V5 = "pl_plate_surface_v5"
SURFACE_V6 = "pl_plate_surface_v6"
SURFACE_V7 = "pl_plate_surface_v7"
SURFACE_V8 = "pl_plate_surface_v8"
SURFACE_V9 = "pl_plate_surface_v9"
CURRENT = "pl_plate_surface_v10"
V8_EFFECTS = (SURFACE_V8, SURFACE_V9, CURRENT)
FORMAT_LIGHTING = (SURFACE_V7, *V8_EFFECTS)
FORMED = (SURFACE_V6, *FORMAT_LIGHTING)
UNIFIED = (PREVIOUS, SURFACE_V4, SURFACE_V5, *FORMED)


def supported(key, version):
    if key in ('dent_peeling','plate_seal'):return version==CURRENT
    if key in HOUSING_KEYS or key in {s.key for s in HOUSING_FIELDS}:
        return version == CURRENT
    if key in RUST_SITES or key == "dent_count":
        return version in (SURFACE_V9,CURRENT)
    if key in COATING_KEYS or key=="air_rain":
        return version in V8_EFFECTS
    if key in AIR_KEYS or key in ("lamp_layout", "double_layout"):
        return version in FORMAT_LIGHTING
    if key in DETAIL_KEYS:
        return version in FORMED
    return key not in OPTICAL_KEYS or version in (SURFACE_V5, *FORMED)
_RETIRED_V3 = frozenset({
    "plate_reflect_curve_strength", "plate_reflect_glare_strength",
    "water_film_strength", "water_film_lens_strength", "water_film_contour_response",
    "water_film_unevenness", "water_film_gloss_strength", "wet_reflection_strength",
    "wet_mud_gloss_strength", "dirt_streak_strength", "translate_limit", "scale_limit", "vehicle_speed",
    "scene_view_yaw", "scene_view_pitch", "scene_view_roll", "scene_plate_texture_enabled",
    *(key for key in AugmentationProfile.__dataclass_fields__
      if key.startswith("dirt_flow_") and key not in ("dirt_flow_air_angle", "dirt_flow_wind_strength"))
})
# In v4 the vector ink mask is authoritative. Directional shading was
# a second flat lighting filter, not a physical property of the material.
RETIRED = _RETIRED_V3 | {"contour_detection_sensitivity", "plate_reflect_gradient_strength"}


def retired_fields(version):
    return _RETIRED_V3 if version == PREVIOUS else RETIRED


def unified(profile):
    return getattr(profile, "scene_version", None) in UNIFIED


# Default values for v1/v2-dependent settings do not activate an effect.
_INCOMPATIBLE = {
    "contour_detection_sensitivity": "Czułość wykrywania konturów",
    "plate_reflect_gradient_strength": "Kierunkowe cieniowanie",
    "plate_reflect_curve_strength": "Wygięcie poziome powierzchni",
    "plate_reflect_glare_strength": "Odblask tablicy",
    "water_film_strength": "Grubość filmu", "water_film_lens_strength": "Soczewkowanie filmu",
    "wet_reflection_strength": "Odbicia powierzchni", "wet_mud_gloss_strength": "Połysk mokrego błota",
    "dirt_flow_strength": "Błoto", "dirt_streak_strength": "Smugi błota",
    "dirt_flow_points": "Liczba grudek błota", "translate_limit": "Limit przesunięcia",
    "scale_limit": "Limit zmiany skali", "vehicle_speed": "Prędkość/uderzenie",
    "water_film_contour_response": "Reakcja filmu na kontur",
    "water_film_gloss_strength": "Połysk filmu", "water_film_unevenness": "Nierówność filmu",
    "dirt_flow_mass_min": "Minimalna masa grudek", "dirt_flow_mass_max": "Maksymalna masa grudek",
    "dirt_flow_splash_scale": "Skala rozprysku błota",
    "dirt_flow_trail_length": "Długość smug", "dirt_flow_humidity": "Wilgotność błota",
    "dirt_flow_stickiness_min": "Minimalna lepkość błota",
    "dirt_flow_stickiness_max": "Maksymalna lepkość błota",
    "dirt_flow_opacity_min": "Minimalne krycie błota",
    "dirt_flow_opacity_max": "Maksymalne krycie błota",
    "dirt_flow_gravity_angle": "Kierunek spływania błota",
    "dirt_flow_gravity_strength": "Siła spływania błota",
    "dirt_flow_stop_on_dark_contour": "Zatrzymanie błota na konturze",
}


def is_current(profile):
    return getattr(profile, "scene_version", None) == CURRENT

def has_v9_damage(profile):
    return getattr(profile,'scene_version',None) in (SURFACE_V9,CURRENT)


def has_v8_effects(profile):
    return getattr(profile, "scene_version", None) in V8_EFFECTS


def has_format_lighting(profile):
    return getattr(profile, "scene_version", None) in FORMAT_LIGHTING


def formed_scene(profile):
    return getattr(profile, "scene_version", None) in FORMED


def physical_ink(profile):
    return getattr(profile, "scene_version", None) in (SURFACE_V4, SURFACE_V5, *FORMED)


def optical_scene(profile):
    return getattr(profile, "scene_version", None) in (SURFACE_V5, *FORMED)


def conflicts(profile, version=CURRENT):
    retired = retired_fields(version)
    from .augmentation_ranges import _spec_by_key
    defaults = AugmentationProfile.__dataclass_fields__
    items = {key: title for key, title in _INCOMPATIBLE.items()
             if key in retired and getattr(profile, key) != defaults[key].default}
    for key in profile.manual_randomness.get("overrides", {}):
        spec = _spec_by_key(key)
        if key in retired or (spec and retired.intersection(spec.fields)):
            items[key] = spec.label if spec else _INCOMPATIBLE.get(key, key)
    return items


def _manual_fields(config, version=CURRENT):
    """Retain the inherited sampler and distribution, excluding retired controls."""
    from .augmentation_ranges import _spec_by_key
    retired = retired_fields(version)
    if version in (SURFACE_V5, *FORMED):
        retired = retired | FRAME_RAIN
    def select(data):
        result = {}
        for key, value in data.items():
            if key in retired:
                continue
            if key == "overrides":
                result[key] = {k: v for k, v in value.items() if k not in retired and
                               not retired.intersection(getattr(_spec_by_key(k), "fields", ()))}
            else:
                result[key] = select(value) if isinstance(value, dict) else value
        return result
    return select(config)


def migrated_ages(base):
    """Split the v8 coating only at sites actually affected by its common control."""
    if getattr(base,"scene_version",None) != SURFACE_V8:
        return {}
    overrides = base.manual_randomness.get("overrides", {})
    if not base.corrosion and "corrosion" not in overrides:
        return {}
    return {key:base.corrosion for key in ("edge_age","scratch_age","wear_age","sand_age")
            if getattr(base,RUST_SITES[key][0]) or RUST_SITES[key][0] in overrides}


def current_scene(base=None, *, discard_conflicts=False, **values):
    if base is None:
        values={**NEW_SCENE_DEFAULTS,**values}
    base = base or AugmentationProfile(task_target="char")
    if base.task_target != "char" or RETIRED.intersection(values):
        raise ValueError("Scena przestrzenna wymaga proceduralnej tablicy MZ.")
    incompatible = conflicts(base)
    if incompatible and not discard_conflicts:
        raise ValueError(" · ".join(incompatible.values()))
    data = {k: v for k, v in asdict(base).items() if k not in RETIRED}
    if base.blur_enabled and not base.blur_strength:
        data["blur_strength"] = .18
    if getattr(base,"scene_version",None) == SURFACE_V6 and (base.lamp1_enabled or base.lamp2_enabled):
        data["lamp_layout"] = "pair"
    ages = migrated_ages(base)
    data.update(ages)
    if getattr(base, "scene_version", None) == SURFACE_V9 and (
            base.rim_mm or (base.dent_mm and base.dent_count) or base.plate_insects or base.glass_insects):
        data["v9_surface"] = base.surface_settings()
    overrides = data["manual_randomness"].get("overrides", {})
    old = overrides.get("corrosion", {})
    if ages and old.get("enabled"):
        for key in ages:
            overrides[key] = {k:v for k,v in old.items() if k != "probability"}
    data.update(values)
    data.update(scene_version=CURRENT, manual_randomness=_manual_fields(data["manual_randomness"]))
    return PlateSceneProfile(**data).normalized()


def scene_record(profile):
    data = asdict(profile)
    if data.get("v9_surface"):
        data["v9_surface"] = list(data["v9_surface"])
    else:
        data.pop("v9_surface", None)
    if hasattr(profile, "frame_version"):
        data.pop("mt_presets",None)
        return data
    for i in (1,2):
        keys=(f'lamp{i}_housing',f'lamp{i}_dirt',f'lamp{i}_damage')
        if data.get(keys[0],'legacy')=='legacy' and not any(data.get(k,0) for k in keys[1:]):
            for key in keys:data.pop(key,None)
    for key in ('dent_peeling','plate_seal'):
        if not data.get(key):data.pop(key,None)
    if optical_scene(profile):
        for key in FRAME_RAIN:
            if data[key] == AugmentationProfile.__dataclass_fields__[key].default:
                data.pop(key)
    for key in (OPTICAL_KEYS | DETAIL_KEYS | AIR_KEYS | COATING_KEYS | RUST_SITES.keys()
                | {"lamp_layout","double_layout","air_rain","dent_count",*HOUSING_KEYS,
                   *(s.key for s in HOUSING_FIELDS)}):
        if not supported(key, getattr(profile, 'scene_version', None)):
            data.pop(key, None)
    if not unified(profile):
        return data
    for key in retired_fields(profile.scene_version) | {"rain_drop_size", "blur_enabled"}:
        data.pop(key, None)
    data["manual_randomness"] = _manual_fields(data["manual_randomness"], profile.scene_version)
    return data


def current_specs(items, version=CURRENT):
    result = []
    for spec in items:
        if version in V8_EFFECTS and spec.key=="motion_ms":
            spec = replace(spec,requires=())
        if version not in (SURFACE_V9,CURRENT) and spec.key in ("dent_mm", "corrosion"):
            spec = replace(spec,label="Wgniecenie" if spec.key=="dent_mm" else "Korozja")
        if retired_fields(version).intersection(spec.fields):
            continue
        if version in (SURFACE_V5, *FORMED) and FRAME_RAIN.intersection(spec.fields):
            continue
        if version in (SURFACE_V4, SURFACE_V5, *FORMED) and spec.key == "dark_relief_strength":
            spec = replace(spec, label=RELIEF_LABEL, unit=" mm" if version in FORMED else spec.unit)
        if spec.key in ("dark_relief_strength", "relief_profile_preset", "relief_profile_curve"):
            spec = replace(spec, group="material")
        elif spec.key in ("geometry_scale", "geometry_translate_x", "geometry_translate_y",
                          "geometry_border", "rotation_limit", "perspective_horizontal",
                          "perspective_vertical", "scene_camera_z", "detail_scale"):
            spec = replace(spec, group="sensor")
        result.append(spec)
    return result
