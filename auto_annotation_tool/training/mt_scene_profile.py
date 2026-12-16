"""Versioned full-frame effects. An MT recipe cannot be a plate surface."""
from dataclasses import asdict, dataclass, field, replace
import math

from .dataset_augmentation import AugmentationProfile
from .plate_scene_profile import AIR_FIELDS, OPTICAL, RAIN_FIELD, Parameter, CURRENT, PlateSceneProfile

VERSION = "mt_frame_v2"
LEGACY_VERSION = 'mt_frame_v1'
LIGHT_TYPES = ("spot", "street", "sun", "image")
# Keep the fields distinct from the MZ range registry. Both targets may occur
# in one workspace and an archive must retain exactly its original sampler.
PARAMETERS = tuple(replace(p, key="mt_"+p.key, group=group) for group, items in (
    ("atmosphere", AIR_FIELDS),
    ("precipitation", (RAIN_FIELD, Parameter("camera_snow", "Śnieg w powietrzu", "weather"))),
    ("glass", (Parameter("glass_tilt", "Pochylenie od pionu", "glass",0,75,1,"°",False),
               Parameter("glass_curve", "Krzywizna szyby", "glass",primary=False),
               Parameter("camera_drops", "Krople na szybie", "glass"),
               Parameter("glass_dust", "Kurz na szybie", "glass"),
               Parameter("glass_insects", "Owady na szybie", "glass"))),
    ("optics", OPTICAL),
    ("wind", (Parameter("wind_angle", "Kierunek wiatru", "wind", -180, 180, 1, "°", False),
              Parameter("wind_force", "Siła wiatru", "wind", 0, 1, .01, "", False))),
    ("sensor", (Parameter("motion_ms", "Czas ekspozycji", "sensor", .1, 10, .1, "ms", False),
                Parameter("travel", "Ruch kamery", "sensor", 0, 64, .5, "px"),
                Parameter("heading", "Kierunek ruchu", "sensor", 0, 360, 1, "°", False))),
) for p in items)


@dataclass(frozen=True)
class FrameProfile(AugmentationProfile):
    task_target: str = "plate"
    frame_version: str = VERSION
    mt_depth: str = "basic"
    mt_light_1: str = "spot"
    mt_light_2: str = "spot"
    mt_light_3: str = "spot"
    mt_air_fog: float = 0.
    mt_air_dust: float = 0.
    mt_air_smoke: float = 0.
    mt_air_phase: float = 38.
    mt_air_direction: float = 90.
    mt_air_tint: float = 0.
    mt_air_scatter: float = 65.
    mt_air_rain: float = 0.
    mt_camera_snow: float = 0.
    mt_glass_dust: float = 0.
    mt_glass_insects: float = 0.
    mt_camera_drops: float = 0.
    mt_glass_enabled: bool = True
    mt_glass_shape: str = 'car'
    mt_glass_tilt: float = 35.
    mt_glass_curve: float = 40.
    mt_lens_flare: float = 0.
    mt_prism: float = 0.
    mt_interference: float = 0.
    mt_bokeh: float = 0.
    mt_starburst: float = 0.
    mt_crepuscular: float = 0.
    mt_motion_ms: float = 1.
    mt_travel: float = 0.
    mt_heading: float = 0.
    mt_wind_angle: float = 0.
    mt_wind_force: float = 0.
    # A build carries an immutable snapshot. Saved individual profiles and
    # per-image receipts must never recursively embed the whole TRAIN plan.
    mt_presets: list = field(default_factory=list)

    def normalized(self):
        if self.task_target != "plate" or self.frame_version not in (VERSION,LEGACY_VERSION):
            raise ValueError("Niezgodny profil efektów MT.")
        if self.mt_depth not in ("basic", "estimated") or any(
                k not in LIGHT_TYPES for k in (self.mt_light_1, self.mt_light_2, self.mt_light_3)):
            raise ValueError("Nieznany wariant głębi lub oświetlenia MT.")
        if self.mt_glass_shape not in ('car','flat'):
            raise ValueError('Nieznany kształt szyby.')
        normalized = super().normalized()
        values = {k:getattr(normalized,k) for k in AugmentationProfile.__dataclass_fields__}
        for param in PARAMETERS:
            v = float(getattr(self,param.key))
            if not math.isfinite(v):
                raise ValueError(param.label)
            values[param.key] = min(param.maximum,max(param.minimum,v))
        return replace(self,frame_version=VERSION,**values)


def frame(base, **values):
    if base.task_target != 'plate' or hasattr(base,'scene_version'):
        raise ValueError("Wybierz profil efektów MT.")
    if isinstance(base,FrameProfile):
        return replace(base, **values).normalized()
    return FrameProfile(**{**asdict(base), **values}).normalized()


def active(p):
    return any(getattr(p,s.key) for s in PARAMETERS if s.primary
               and (s.group!='glass' or p.mt_glass_enabled)) or any(
        getattr(p,'mt_light_'+str(i))!='spot' and getattr(p,'traffic_headlight'+('' if i==1 else '_'+str(i))+'_strength')
        for i in (1,2,3))


def optics(p):
    # The common air and camera functions operate in one reference-plane
    # coordinate system. Never pass the result to the MZ geometry renderer.
    data={s.key[3:]:getattr(p,s.key) for s in PARAMETERS if s.key[3:] in PlateSceneProfile.__dataclass_fields__}
    if not p.mt_glass_enabled:
        data.update(camera_drops=0.,glass_dust=0.,glass_insects=0.)
    return PlateSceneProfile(scene_version=CURRENT,scene_camera_z=.72,
        **{k:getattr(p,k) for k in ("night_strength","night_light_strength","night_light_warmth")},
        dirt_flow_wind_strength=p.mt_wind_force,dirt_flow_air_angle=p.mt_wind_angle,**data)


def specs():
    from .augmentation_ranges import RangeSpec
    numeric = tuple(RangeSpec(s.key,s.label,s.group,(s.key,),s.minimum,s.maximum,s.step,("plate",),
                           unit=s.unit,activation=s.primary,
                           requires={"mt_heading":("mt_travel",),"mt_air_tint":("mt_air_dust",),
                                     "mt_wind_angle":("mt_wind_force",)}.get(s.key,()))
                 for s in PARAMETERS)
    return numeric + (RangeSpec('mt_glass_shape','Kształt szyby','glass',('mt_glass_shape',),targets=('plate',),
                                kind='enum',choices=('car','flat')),
                       RangeSpec("mt_depth","Głębia sceny","atmosphere",("mt_depth",),targets=("plate",),
                                kind="enum",choices=("basic","estimated")),) + tuple(
        RangeSpec(k,"R"+k[-1]+" · Źródło światła","illumination",(k,),targets=("plate",),kind="enum",choices=LIGHT_TYPES)
        for k in ("mt_light_1","mt_light_2","mt_light_3"))


def vary(p, rng, mode):
    if mode=='manual':
        return p
    factor={'soft':.04,'realistic':.1,'wide':.23}.get(mode,0.)
    return replace(p,**{s.key:getattr(p,s.key)*rng.uniform(1.-factor,1.+factor)
                        for s in PARAMETERS if s.primary and getattr(p,s.key)})
