"""Retained technical camera for a generator-owned, immutable plate sample.

World lengths are fractions of plate width. The view looks along local +Y,
with +Z up. This camera observes the same materials but never owns dataset GT.
"""
from dataclasses import dataclass
import random
import time

import cv2
import numpy as np

from .plate_mesh import plate_mesh, strap_meshes, _SHAPE_KEYS
from .plate_scene import deposit_meshes, camera, _final_colour
from .plate_optics import surface, shade, _normal, lens, preview_drops
from ..training.plate_scene_profile import OPTICAL_KEYS, formed_scene


@dataclass(frozen=True)
class View:
    size: tuple
    rotation: tuple
    center: tuple
    scale: float

    @classmethod
    def fitted(cls, size, rotation, aspect, zoom=1., pan=(0., 0.)):
        w, h = size
        # The plate defines the fit once. Never derive bounds from lamps,
        # the camera, the current silhouette, or the diagnostic layers.
        # Fixed side gutters keep the default controls reachable at 1x.
        scale = max(1., min(w * .86, (h - 126.) / aspect))
        return cls(size, rotation, (w*.5 + pan[0], h*.5 + 18. + pan[1]), scale * zoom)

    def project(self, point):
        x, y, z = point
        a, _, b = self.rotation
        return (self.center[0] + self.scale * (a[0]*x + a[1]*y + a[2]*z),
                self.center[1] - self.scale * (b[0]*x + b[1]*y + b[2]*z))

    def drag(self, point, pixel, plane=None):
        """Intersect the screen ray with a coordinate plane, preserving depth."""
        r = np.asarray(self.rotation)
        u = (pixel[0] - self.center[0]) / self.scale
        v = (self.center[1] - pixel[1]) / self.scale
        ray = r[1]
        on_screen = u*r[0] + v*r[2]
        axis = int(np.argmax(np.abs(ray))) if plane is None else plane
        if abs(ray[axis]) < 1.e-5:
            # At exact edge-on only one target dimension is observable.
            delta = on_screen + np.dot(point, ray)*ray - point
            delta[axis] = 0.
            return np.asarray(point) + delta
        return on_screen + (point[axis]-on_screen[axis])/ray[axis] * ray

    def rows(self):
        w,h = self.size
        sx,sy = self.center
        r = np.asarray(self.rotation)
        return np.float32([(*r[0]*(2*self.scale/w), 2*sx/w-1),
                           (*r[2]*(-2*self.scale/h), 2*sy/h-1),
                           (*(-r[1]*.5), 0.)])


def world(mesh, dimensions):
    return mesh.positions * np.array([1., -1., 1.]) / dimensions[0]


def surface_point(mesh, dimensions, u, v):
    return mesh.at(np.asarray(u), np.asarray(v)) * [1., -1., 1.] / dimensions[0]


def surface_uv(mesh, dimensions, view, pixel, previous):
    """Inverse of the actual piecewise-affine projection, including side views."""
    q = np.clip(np.array(previous, dtype=float), 0., 1.)
    def point(a):
        return np.asarray(view.project(surface_point(mesh, dimensions, *a)))
    for _ in range(7):
        error = np.asarray(pixel) - point(q)
        if error @ error < .005:
            break
        tangent = np.column_stack([(point(q+d) - point(q-d)) * 500. for d in np.eye(2)*.001])
        step = np.linalg.pinv(tangent, rcond=.012) @ error
        q = np.clip(q+step, 0., 1.)
    return q


@dataclass(frozen=True)
class Frame:
    view: View
    profile: object
    seed: int
    lights: tuple
    textured: bool = True
    wire: bool = False
    annotations: bool = False


def relief_map(masks, profile):
    from ..training.dataset_augmentation import _build_contour_profile_surface
    ink = np.maximum.reduce(masks).astype(np.float32)/255
    surface = _build_contour_profile_surface(ink, profile)
    height = surface.get("height", ink)
    edges = cv2.morphologyEx((ink >= .5).astype("uint8"), cv2.MORPH_GRADIENT,
                             np.ones((3,3), np.uint8))
    # Keep both the physical ink edge and the selected cross section.
    channel = lambda a: np.clip(a*255., 0, 255).astype("uint8")
    return cv2.merge([channel(height), edges*255, channel(ink)])


class Scene:
    """Single-source scene. A view change never rebuilds these resources."""
    def __init__(self, base, backend):
        self.base = base
        self.backend = backend
        self.dim = tuple(base.reference["physical_size_mm"])
        self.source = base.working_image if base.working_image is not None else base.image
        self.masks = base.working_masks if base.working_masks is not None else base.masks
        self.scale = self.source.shape[1] // base.image.shape[1]
        self.geometry = self.section = self.deposits = self.parts = None
        self.finish = None
        self.glass = {}
        self.die_cache = {}
        self.glass_soil = {}
        self.air = None
        self.light_depths = ()
        self.gpu_air = False
        self.model = None
        self.texture = self.source
        self.coating = None
        self.stats = dict(mesh=0, ink=0, deposits=0, frames=0, reads=0, read_bytes=0,
                          uploads=0, upload_bytes=0, indices=0, source_uploads=0)
        self.renderer = None

    def _prepare_physical(self, frame):
        from .plate_relief import formed
        from .plate_mesh import dent_seed
        from ..training.plate_scene_profile import RUST_SITES
        p = frame.profile
        section = (p.dark_relief_strength,p.relief_profile_preset,p.relief_profile_curve)
        shape = (p.material_version,section,dent_seed(p,frame.seed), *(getattr(p,k) for k in _SHAPE_KEYS))
        if self.geometry != shape:
            self.geometry = shape
            self.stats["mesh"] += 1
        if self.section != section:
            # The source provides these masks; they never come from a rendered
            # contrast edge. The vertex normals already include the stamp.
            ink = np.maximum.reduce(self.masks)
            edges = cv2.morphologyEx(ink, cv2.MORPH_GRADIENT,np.ones((3,3),'uint8'))
            self.ink = cv2.merge((ink,edges,ink))
            self.section = section
            self.stats["ink"] += 1
        model = formed(self.base,p,frame.seed,self.die_cache)
        if model is not self.model:
            self.model = model
            self.mesh = model.top
            self.straps = [("band", obj) for _, obj in model.parts]
            self.layers = []
            self.stats["deposits"] += 1
        finish = (p.material_version,frame.seed,p.plate_ice,p.plate_frost,p.wet_plate,p.gloss,p.ink_gloss,p.scratches,p.wear,
                  p.mud_mm,p.mud_cover,p.mud_water,p.plate_snow,p.slush,p.water_spots,p.plate_dust,
                  p.plate_insects,p.sand_impacts,p.corrosion,*(getattr(p,k) for k in RUST_SITES),
                  p.dent_count,p.dent_mm,p.dent_peeling,p.plate_seal,p.fold_mm,bool(p.rim_mm),p.rim_damage,
                  p.overhang_shadow_strength,p.overhang_shadow_depth,p.overhang_shadow_skew)
        if self.finish != finish:
            self.texture,self.coating,_ = model.texture(
                self.source,p,frame.seed,self.scale,self.ink[...,2].astype('f')/255.)
            self.finish = finish
        self.lights = model.lighting(p,frame.lights,frame.seed)
        from .plate_air import incident
        self.light_depths = incident(p,frame.seed,self.dim[1]/self.dim[0],self.lights)
        if self.backend.kind != "gpu":
            self.visibility = model.shadows(self.lights,self.light_depths)

    def prepare(self, frame):
        p = frame.profile
        if formed_scene(p):
            return self._prepare_physical(frame)
        self.model = None
        self.light_depths = ()
        self.lights = frame.lights
        shape = (p.scene_version, *(getattr(p,k) for k in _SHAPE_KEYS))
        straps = (shape, p.strap_height, p.strap_head, p.strap_tail, p.strap_material)
        section = (p.relief_profile_preset, p.relief_profile_curve)
        deposits = (shape, p.mud_mm, p.mud_cover, p.plate_snow, p.slush, frame.seed)
        if self.geometry != shape:
            self.mesh = plate_mesh(self.dim, p)
            self.geometry = shape
            self.stats["mesh"] += 1
        if self.parts != straps:
            self.straps = [("band", obj) for _, obj in strap_meshes(self.mesh, self.dim, p)]
            self.parts = straps
        if self.deposits != deposits:
            self.layers = [(kind,obj) for kind,obj,_,_,_ in
                           deposit_meshes(self.mesh,self.dim,p,self.source.shape[:2],frame.seed,self.scale)
                           if len(obj.faces)]
            self.deposits = deposits
            self.stats["deposits"] += 1
        if self.section != section:
            self.ink = relief_map(self.masks, p)
            self.section = section
            self.stats["ink"] += 1
        # A camera drag changes neither the UVs nor the seeded material.
        finish = (frame.seed, p.wet_plate, p.plate_frost, p.plate_ice, p.wear,
                  p.scratches, p.gloss, p.dark_relief_strength, p.night_strength,
                  p.night_light_strength, p.night_light_warmth, p.night_bloom_strength,
                  p.night_iso_noise_strength, p.overhang_shadow_strength,
                  p.overhang_shadow_depth, p.overhang_shadow_skew)
        if self.finish != finish:
            from ..training import dataset_augmentation as d
            texture = self.source
            if p.night_strength or p.night_light_strength or p.night_bloom_strength or p.night_iso_noise_strength:
                texture = d._apply_night_effect(texture, p)
            if p.overhang_shadow_strength:
                texture = d._apply_overhang_shadow_effect(texture, p, random.Random(frame.seed))
            if any((p.wet_plate, p.plate_frost, p.plate_ice, p.scratches, p.wear, p.gloss)):
                texture, self.coating, _, _ = surface(texture, p, frame.seed, self.scale, self.ink[..., 2]/np.float32(255))
            else:
                self.coating = None
            self.texture = texture
            self.finish = finish

    def observe(self, frame, pixels):
        """Apply sensor-space operators after projection, before Tk overlays."""
        p = frame.profile
        from . import plate_air
        airborne = plate_air.enabled(p) and not self.gpu_air
        debris = p.glass_insects or p.glass_dust
        from . import precipitation
        flat_snow = p.camera_snow and not precipitation.active(p)
        medium = p.camera_drops or flat_snow or p.camera_frost or p.camera_ice or debris
        if not p.camera_drops:
            self.glass.clear()
        if not debris:
            self.glass_soil.clear()
        optical = any(getattr(p, k) for k in OPTICAL_KEYS)
        tone = p.brightness_limit or p.contrast_limit or p.saturation_limit != 1.
        if not frame.textured or not (airborne or medium or optical or tone or p.motion_kmh or p.blur_strength or
                                      p.noise_strength or p.night_iso_noise_strength or p.night_bloom_strength
                                      or p.detail_scale < 1.):
            return pixels
        from ..training import dataset_augmentation as d
        image = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        if p.motion_kmh:
            from .plate_exposure import observer_motion
            exposure = observer_motion(p,self.dim[0],frame.view)
            image = exposure.integrate(image,(24,18,11))
        h, w = image.shape[:2]
        # The glass stays fixed to this camera, independently of zoom and pan.
        scale = max(1, round(w/self.base.image.shape[1]))
        if airborne:
            from ..training.plate_scene_profile import AIR_FIELDS
            signature = (frame.view,frame.seed,p.scene_camera_z,p.night_strength,p.night_light_strength,
                         p.night_light_warmth,plate_air.wind(p),p.air_rain,p.camera_snow,p.motion_ms,
                         tuple(getattr(p,s.key) for s in AIR_FIELDS),
                         tuple((tuple(src),tuple(dst),tuple(color),*rest) for src,dst,color,*rest in self.lights),
                         tuple(getattr(light,'fixture',()) for light in self.lights))
            if self.air is None or self.air[0] != signature:
                maps = plate_air.transport(p,frame.seed,self.dim[1]/self.dim[0],(w,h),self.lights,view=frame.view)
                particles = precipitation.projected(p,frame.seed,self.dim,(w,h),self.lights,view=frame.view)
                self.air = signature,maps,particles
            image,_ = plate_air.apply(image,self.air[1])
            if len(self.air[2]):
                from .lamp_housing import physical
                image = precipitation.composite(image,self.air[2],physical=physical(p))
        if medium or optical:
            lights = []
            for src, dst, rgb, power, cone, radius in self.lights:
                x, y = frame.view.project(dst)
                target = np.float32([x/w-.5, (h*.5-y)/w, 0.])
                direction = np.asarray(frame.view.rotation) @ (np.asarray(src)-dst)
                source = target+np.float32([direction[0], direction[2], -direction[1]])
                lights.append((source, target, rgb, power, cone, radius))
            if (p.camera_drops or debris) and not (flat_snow or p.camera_ice or p.camera_frost) and w*h <= 2097152:
                if p.camera_drops:
                    image = preview_drops(image, p, frame.seed, scale, lights, self.glass)
                if debris:
                    from .plate_relief import preview_soil
                    image = preview_soil(image,p,frame.seed,scale,self.glass_soil)
                if optical:
                    image = lens(image, p, lights, scale)
            elif medium:
                image, _, _ = camera(image, np.zeros_like(image, dtype='f'), p, frame.seed, scale, lights=lights)
            else:
                image = lens(image, p, lights, scale)
        if self.model is not None:
            from .plate_relief import sensor
            image = sensor(image,p,frame.seed,scale)
        elif p.blur_strength:
            image = cv2.GaussianBlur(image, (0,0), max(.15, p.blur_strength*scale*1.35))
        if self.model is None and p.noise_strength:
            image = d._apply_coarse_noise(image, p, random.Random(frame.seed))
        if tone:
            adjusted = _final_colour(image, p)
            # Keep the workspace neutral, including the 3D controls and guides.
            bg = cv2.inRange(image, (24,18,11), (24,18,11))
            cv2.copyTo(image, bg, adjusted)
            image = adjusted
        if p.detail_scale < 1.:
            image, _ = d._apply_mz_detail_loss(image, p.detail_scale)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def draw(self, frame):
        start = time.perf_counter()
        self.prepare(frame)
        if self.renderer is None:
            if self.backend.kind == "gpu":
                from .gpu_view import SurfaceView
                self.renderer = SurfaceView(self)
            else:
                self.renderer = SoftwareView(self)
        self.stats["prepare_ms"] = (time.perf_counter()-start)*1000
        # With shutter motion the airborne layer must follow exposure and
        # precede the fixed glass. Use the same order as the capture path.
        from . import plate_air
        self.gpu_air = self.backend.kind=="gpu" and plate_air.enabled(frame.profile) and not frame.profile.motion_kmh
        pixels = self.observe(frame, self.renderer.draw(frame))
        self.stats["frames"] += 1
        self.stats["total_ms"] = (time.perf_counter()-start)*1000
        return pixels

    def close(self):
        self.glass.clear()
        self.glass_soil.clear()
        self.die_cache.clear()
        self.air = None
        self.light_depths = ()
        self.model = None
        if self.renderer:
            self.renderer.close()
            self.renderer = None


def perimeter(grid):
    return np.concatenate([grid[0],grid[1:,-1],grid[-1,-2::-1],grid[-2:0:-1,0]])


class SoftwareView:
    """Triangle/depth fallback for an explicitly selected CPU or unavailable GL."""
    def __init__(self, scene):
        self.scene = scene

    def close(self):
        pass

    def draw(self, frame):
        s = self.scene
        w,h = frame.view.size
        screen = np.full((h,w,3), (11,18,24), np.uint8)
        depth = np.full((h,w), -np.inf, np.float32)
        matrix = frame.view.rows()
        for kind, mesh in [("plate",s.mesh), *s.straps, *s.layers]:
            xyz = world(mesh,s.dim)
            coords = xyz @ matrix[:,:3].T + matrix[:,3]
            coords[:,:,:2] = (coords[:,:,:2]+1.)*.5
            uv,z,norm = mesh.raster(s.dim, (h,w), projected=coords)
            hit = z > depth
            depth[hit] = z[hit]
            if kind == "plate":
                points = np.rint(perimeter(coords)[:,:2] * [w,h]).astype("i")
                cv2.polylines(screen,[points],True,(91,171,135),1,cv2.LINE_AA)
                if not hit.any():
                    continue
                # cv2.remap limits the length of each dimension to 32766.
                maps = uv * s.source.shape[1::-1] - .5
                def sample(a):
                    return cv2.remap(a, maps.astype("f"), None, cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)[hit]
                rgb = sample(s.texture)[:,::-1].astype("f") if frame.textured else np.full((np.count_nonzero(hit),3),42.,'f')
                gradients = sample(s.ink)
                n = norm[hit]*np.float32([1,-1,1])
                pos = (np.column_stack([np.nonzero(hit)[1]+.5, np.nonzero(hit)[0]+.5]) -
                       frame.view.center) / frame.view.scale
                pos = np.column_stack((pos[:,0],-2.*z[hit],-pos[:,1])) @ frame.view.rotation
                p = frame.profile
                rough = .59
                if s.coating is not None:
                    layer = sample(s.coating)
                    n[:, :2] += layer[:, :2]
                    rough = layer[:, 2]
                if p.dark_relief_strength and s.model is None:
                    dx = np.stack(np.gradient(s.ink[...,0].astype('f')/255.), axis=-1)
                    n[:, :2] += sample(dx)[:, ::-1]*np.float32([-2, 2])*p.dark_relief_strength
                eye = -np.float32(frame.view.rotation[1])
                if s.model is not None:
                    from .plate_relief import shade as physical_shade
                    from .plate_scene import _sample
                    shadows = [_sample(field,uv)[hit] if lamp[3] else 1.
                               for field,lamp in zip(s.visibility,s.lights)]
                    metal = layer[:,3] if s.coating is not None and s.coating.shape[2]>3 else 0.
                    rgb = physical_shade(rgb,n,pos.astype('f'),eye,rough,s.lights,shadows,p,metal=metal,
                                         sky_delta=_sample(s.model.sky_delta,uv)[hit] if s.model.sky_delta is not None else None,
                                         seal_intact=_sample(s.model.seal_intact,uv)[hit] if s.model.seal_intact is not None else 1.,
                                         seal=s.model.seal_rect,uv=uv[hit],seal_serial=s.model.seal_serial)
                    if eye[2] < -1.e-5:
                        rgb[:] = np.float32([90,97,103])*(1.-.85*p.night_strength)
                else:
                    rgb = shade(rgb, _normal(n), pos.astype('f'), eye, rough, frame.lights,
                                p.night_light_strength,p.gloss*.01,max(p.wet_plate,p.plate_ice,p.plate_frost)*.01)
                if frame.wire or not frame.textured:
                    line = np.abs((uv[hit]*[24,10]+.5)%1.-.5)
                    rgb[(line.min(axis=1)<.021)|(gradients[:,1]>88)] = [52,187,154]
                if frame.annotations:
                    rgb[gradients[:,1]>88] = [34,200,191]
                screen[hit] = np.clip(rgb,0,255)
            elif kind == "band" and s.model is not None:
                from .plate_relief import shade as physical_shade, strap_roughness
                p = frame.profile
                px = (np.column_stack([np.nonzero(hit)[1]+.5,np.nonzero(hit)[0]+.5])-
                      frame.view.center)/frame.view.scale
                point = (np.column_stack((px[:,0],-2.*z[hit],-px[:,1])) @ frame.view.rotation).astype('f')
                eye = -np.float32(frame.view.rotation[1])
                black = p.strap_material=="black"
                color = physical_shade(np.full_like(point,16 if black else 218), norm[hit]*[1,-1,1],
                                       point,eye,strap_roughness(p),s.lights,
                                       s.model.contact_shadows(point,s.lights,s.light_depths),p,band=True)
                k = 0. if black else np.exp(-.32*p.strap_height/np.maximum(.3,norm[hit,2,None]))
                screen[hit] = np.clip(screen[hit]*k + color*(1.-k),0,255)
            elif kind == "band" and frame.profile.strap_material != "black":
                thickness = frame.profile.strap_height/np.maximum(.3, norm[hit,2])
                throughput = np.exp(-.32*thickness[:,None])
                screen[hit] = screen[hit]*throughput + 215*(1.-throughput)
            else:
                screen[hit] = dict(band=(24,24,24),mud=(86,59,34),snow=(235,242,249),slush=(174,171,157))[kind]
        return screen


class ViewSession:
    """GL operations must stay on the generator executor. The CPU stages of
    a current preview run in the existing preview thread, leaving the owner
    available for navigation between GL calls. Tk never waits for a future.
    """
    def __init__(self, base, backend, worker, valid):
        self.scene = Scene(base, backend)
        self.worker = worker
        self.valid = valid
        self.closed = False
        self.kind = backend.kind
        self.description = backend.description
        self.aspect = base.image.shape[0] / base.image.shape[1]

    def _check(self):
        if self.closed or not self.valid():
            raise InterruptedError("Próbka lub backend zmieniły się. Otwórz edytor ponownie.")

    def _on_owner(self, fn, *args, **kwargs):
        self._check()
        return fn(*args, **kwargs)

    def submit(self, frame):
        self._check()
        return self.worker.submit(self._on_owner, self.scene.draw, frame)

    def _dispatch(self, name, *args, **kwargs):
        # Only the existing background effect worker enters this path.
        self._check()
        method = getattr(self.scene.backend, name)
        return self.worker.submit(self._on_owner, method, *args, **kwargs).result()

    def lens(self, *args):
        return self._dispatch("lens", *args)

    def raster_mesh(self, *args, **kwargs):
        return self._dispatch("raster_mesh", *args, **kwargs)

    def close(self):
        if not self.closed:
            self.closed = True
            self.worker.submit(self.scene.close)
