"""V6 plate: indexed stamp geometry, deposits and finite local light sources.

Millimetres in the forming die, +Y down. Lighting uses plate widths, +Y up,
+Z facing the capture camera. No image segmentation or OCR is involved.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .plate_mesh import Mesh, triangles, _normalize, _SHAPE_KEYS, plate_mesh, strap_meshes, dent_seed
from .plate_scene import _noise, _rng, _blur, _sample
from .plate_optics import surface, _normal, _dot
from ..training.plate_scene_profile import has_format_lighting, CURRENT, lamp_layout, RUST_SITES


@dataclass(frozen=True)
class Patch:
    name: str
    mesh: Mesh
    height_mm: float


def _patch(name, sheet, height):
    # Patches share the sheet vertices: there is no coplanar second sheet at
    # a glyph boundary. Each character has its own set of indexed triangles.
    idx = np.flatnonzero(height > .0001)
    if not len(idx):
        return None
    y, x = np.unravel_index(idx, height.shape)
    box = np.s_[max(0,y.min()-1):y.max()+2, max(0,x.min()-1):x.max()+2]
    faces = triangles(*height[box].shape)
    faces = faces[(height[box].ravel()[faces] > .0001).any(axis=1)]
    faces.setflags(write=False)
    return Patch(name, Mesh(sheet.uv[box], sheet.positions[box], sheet.normals[box], faces),
                 float(height.max()))


def _grid(dim):
    w, h = dim
    density = min(1.38, math.sqrt(130000/(w*h)))
    return round(h*density)+1, round(w*density)+1


def _sheet(mesh, height, *, cut=None):
    h,w = height.shape
    x,y = np.linspace(0,1,w), np.linspace(0,1,h)
    u,v = np.meshgrid(x,y)
    uv = np.stack((u,v),axis=-1)
    if mesh.uv.shape == uv.shape and np.array_equal(mesh.uv,uv):
        xyz = mesh.positions.copy()
        rim = mesh.rim_height
    else:
        xyz,rim = mesh.at(u,v,with_rim=True)
        xyz = xyz.astype('f')
        if rim is not None:
            rim.setflags(write=False)
    if cut is not None:
        # Follow the normal of the stamped metal, including a bent rim
        # or a glyph shoulder. Subsequent deposits lie on that surface.
        dy,dx = np.gradient(xyz,axis=(0,1))
        xyz += cut[...,None]*_normalize(np.cross(dx,dy))
    xyz[...,2] += height
    dy,dx = np.gradient(xyz,axis=(0,1))
    normal = _normalize(np.cross(dx,dy))
    for arr in (xyz,uv,normal):
        arr.setflags(write=False)
    return Mesh(uv,xyz,normal,triangles(h,w),rim)


def _glyph_heights(base, dim, p):
    """Sample each original path with its holes, then shape both bevels in mm."""
    from .render import glyph_set, assets, DEFAULT_GEOMETRY
    from ..training.dataset_augmentation import (relief_profile_curve_for_preset,
                                                  _formed_symbol_profile)
    ref = base.reference
    h,w = _grid(dim)
    sx,sy = base.image.shape[1],base.image.shape[0]
    transform = np.asarray(ref["image_preparation"]["source_to_crop"])
    library = glyph_set(ref.get("geometry_id", DEFAULT_GEOMETRY), assets())
    curve = relief_profile_curve_for_preset(p.relief_profile_preset, p.relief_profile_curve)
    pitch = dim[0]/(w-1)
    shoulder = max(2.4, 1.8*p.dark_relief_strength)
    supersample = 3
    for glyph in ref["glyphs"]:
        paths = []
        for contour in library[glyph["character"]]["contours"]:
            xy = (np.asarray(contour)+glyph["position_mm"])*4
            q = np.column_stack((xy,np.ones(len(xy)))) @ transform.T
            uv = (q[:,:2]/q[:,2,None]+.5)/[sx,sy]
            paths.append(uv*[w-1,h-1])
        all_pts = np.concatenate(paths)
        pad = math.ceil(shoulder/pitch)+3
        x0,y0 = np.maximum(0,np.floor(all_pts.min(axis=0)).astype(int)-pad)
        x1,y1 = np.minimum([w,h],np.ceil(all_pts.max(axis=0)).astype(int)+pad)
        mask = np.zeros(((y1-y0)*supersample,(x1-x0)*supersample),'uint8')
        rings = [np.rint((c-[x0,y0])*supersample*256).astype('i') for c in paths]
        cv2.fillPoly(mask,rings,1,shift=8)
        inside = cv2.distanceTransform(mask,cv2.DIST_L2,5)
        outside = cv2.distanceTransform(1-mask,cv2.DIST_L2,5)
        cap = _formed_symbol_profile(mask.astype('f'),mask,inside,outside,shoulder*supersample/pitch,curve)
        if cap is None:
            raise ValueError("Brak siatki znaku.")
        cap = cap[::supersample,::supersample]
        height = np.zeros((h,w),'f')
        height[y0:y1,x0:x1] = p.dark_relief_strength*cap/max(1.e-6,float(cap.max()))
        yield str(glyph["index"])+"-"+glyph["character"],height


def stamp(base,dim,p,seed=0):
    blank = plate_mesh(dim,p,seed=seed)
    if not p.dark_relief_strength:
        return blank, []
    glyphs = list(_glyph_heights(base,dim,p))
    sheet = _sheet(blank,np.maximum.reduce([h for _,h in glyphs]))
    patches = [_patch(name,sheet,h) for name,h in glyphs]
    if not all(patches):
        raise ValueError("Brak siatki znaku.")
    return sheet,patches


def _spots(shape, seed, name, amount, pitch, radius):
    """Seeded impact centres, irregular cores, stretched ejecta and satellites."""
    rng = _rng(seed,name)
    h,w = shape
    field = np.zeros(shape,'f')
    count = max(3,round(amount*h*w*pitch*pitch/(math.pi*radius**2)*1.8))
    def splash(cx,cy,a,b,angle,peak):
        span = int(max(a,b)*1.2)+2
        x0,y0 = max(0,int(cx)-span),max(0,int(cy)-span)
        x1,y1 = min(w,int(cx)+span+1),min(h,int(cy)+span+1)
        if x1<=x0 or y1<=y0:
            return
        y,x = np.ogrid[y0:y1,x0:x1]
        co,si = math.cos(angle),math.sin(angle)
        xx = (co*(x-cx)+si*(y-cy))/a
        yy = (co*(y-cy)-si*(x-cx))/b
        cap = np.maximum(0.,1.-xx*xx-yy*yy)
        roi = field[y0:y1,x0:x1]
        np.maximum(roi,peak*np.sqrt(cap),out=roi)
    for _ in range(count):
        cx = rng.uniform(0,w)
        cy = h*(1.-rng.random()**1.45)
        r = radius/pitch*np.clip(rng.lognormal(-.23,.52),.26,2.1)
        angle = rng.uniform(0,math.pi)
        splash(cx,cy,r,r*rng.uniform(.55,1.),angle,rng.uniform(.65,1.))
        for _ in range(int(rng.integers(3,8))):
            a = angle+rng.normal(0.,1.4)
            off = r*rng.uniform(.65,2.4)
            q = r*rng.uniform(.08,.38)
            splash(cx+off*math.cos(a),cy+off*math.sin(a),q*1.5,q,a,rng.uniform(.3,.85))
    grain = _noise(shape,seed,name+" grit",1.3,1)
    soil = _noise(shape,seed,name+" grains",4.,1)
    field = field*(.61+.28*soil+.32*grain)+.14*grain+.1*soil
    cutoff = float(np.quantile(field,1.-amount))
    level = np.clip((field-cutoff)/max(.1,float(field.max())-cutoff),0.,1.)
    return np.sqrt(level), grain


def contamination(shape, seed, location, insects, dust, scale):
    """Continuous dust haze plus particulate impacts, in UV or on the glass."""
    h,w = shape
    density = dust*.01
    opacity = np.zeros(shape,'f')
    raised = np.zeros_like(opacity)
    if dust:
        fine = _noise(shape,seed,location+" powder",.4,scale)
        large = _noise(shape,seed,location+" dust",8,scale)
        opacity = np.clip((.09+.41*large)*density+
                          np.maximum(0.,fine-1.+.23*density)*2.5,0,.92)
        raised = opacity*.085
    if insects:
        rng = _rng(seed,location+" insects")
        impacts = np.zeros_like(opacity)
        for _ in range(max(1, round(insects*.17*w*h/(16384*scale**2)))):
            x,y = int(rng.uniform(0,w)),int(rng.uniform(0,h))
            theta = rng.uniform(0,math.tau)
            r = max(.9, rng.uniform(.72,2.5)*scale)
            def point(a,b):
                return (round(x+r*(a*math.cos(theta)-b*math.sin(theta))),
                        round(y+r*(b*math.cos(theta)+a*math.sin(theta))))
            for side in (-1,1):
                cv2.ellipse(impacts,point(.55,.54*side),(round(.92*r),max(1,round(.27*r))),
                            math.degrees(theta)+side*30,0,360,.32,-1)
            for _ in range(13):
                cv2.circle(impacts,point(rng.normal(.45,1.6),rng.normal(0,.68)),
                           round(r*rng.uniform(.03,.25)),float(rng.uniform(.18,.75)),-1)
            cv2.ellipse(impacts,(x,y),(round(r),max(1,round(.52*r))),math.degrees(theta),0,360,1.,-1)
        impacts = _blur(impacts, .23*scale)
        opacity = np.maximum(opacity,impacts)
        raised += impacts*.42
    return opacity,raised


def soil_layers(dim,p,seed):
    h,w = shape = _grid(dim)
    pitch = dim[0]/(w-1)
    if p.water_spots:
        field, grain = _spots(shape,seed,"splash",p.water_spots*.007,pitch,3.8)
        yield "water",field*.46,grain,1.
    if p.mud_mm and p.mud_cover:
        field, grain = _spots(shape,seed,"soil",p.mud_cover*.01,pitch,6.8)
        # Bound local slopes with a wet meniscus at the edge of each clod.
        core = _blur(field*(.56+.44*grain),max(.48,p.mud_mm*.115/pitch))
        yield "mud",core*p.mud_mm/max(1.e-6,float(core.max())),grain,p.mud_water*.01
    for name,amount,depth in (("snow",p.plate_snow,6.),("slush",p.slush,4.)):
        if not amount:
            continue
        coarse = _noise(shape,seed,name,10/pitch,1.)
        grain = _noise(shape,seed,name+" fine",1.3/pitch,1.)
        edge = np.linspace(0,1,h,dtype='f')[:,None]**5
        field = np.clip((.65*coarse+.35*grain+.27*edge-(1.-.0084*amount))*4,0,1)
        yield name,depth*_blur(field*(.35+.65*coarse),1.25),grain,.78 if name=="slush" else 0.
    if p.plate_insects or p.plate_dust:
        if has_format_lighting(p):
            from .plate_deposits import deposits
            opacity, height, tint = deposits(shape,seed,"plate",p.plate_insects,p.plate_dust,1./pitch,
                                             legacy=p.material_version != CURRENT)
            yield "debris",height,opacity,tint
        else:
            opacity, height = contamination(shape,seed,"plate",p.plate_insects,p.plate_dust,w/256.)
            yield "debris",height,opacity,None


def _resize(data, shape):
    if data.shape[:2] == shape:
        return data
    return cv2.resize(data, shape[::-1], interpolation=cv2.INTER_LINEAR)


def _closed_strap(kind,obj,p):
    """Two skins and a closed wall around the boundary of each moulded part."""
    top = obj.positions
    rows,cols = top.shape[:2]
    u,v = obj.uv[...,0],obj.uv[...,1]
    crown = np.interp(abs(u-.5),[0,.4,.498,.5],[1.,.98,.8,.0])
    thickness = .08+p.strap_height*crown
    if kind=="head":
        thickness += p.strap_head*crown*np.minimum(1,np.minimum(v,1.-v)*10)
    bottom = top.copy()
    bottom[...,2] -= thickness
    # The free end has a visible underside, not a second translucent pass.
    dy,dx = np.gradient(bottom,axis=(0,1))
    normals = np.concatenate((obj.normals,-_normalize(np.cross(dx,dy))))
    positions = np.concatenate((top,bottom))
    uv = np.concatenate((obj.uv,obj.uv))
    ids = np.arange(rows*cols,dtype='i').reshape(rows,cols)
    ring = np.concatenate((ids[0],ids[1:,-1],ids[-1,-2::-1],ids[-2:0:-1,0]))
    other = np.roll(ring,-1)
    count = rows*cols
    walls = np.column_stack((ring,ring+count,other, other,ring+count,other+count)).reshape(-1,3)
    faces = np.vstack((obj.faces,obj.faces[:,::-1]+count,walls)).astype('i')
    # Blend the adjacent wall normal into the two seam vertices, without
    # smoothing the whole head or losing its chamfer.
    adjacent = positions[:rows].reshape(-1,3)[other]-positions[:rows].reshape(-1,3)[ring]
    side = _normalize(np.cross(adjacent,np.float32([0,0,1])))
    side = _normalize(side+np.roll(side,1,axis=0))
    for offset in (0,count):
        n = normals.reshape(-1,3)
        n[ring+offset] = _normalize(n[ring+offset]+1.8*side)
    for arr in (normals,positions,uv,faces):
        arr.setflags(write=False)
    return Mesh(uv,positions,normals,faces)


class FormedPlate:
    """One indexed metal surface with separate glyph and deposit submeshes."""
    def __init__(self, base, p, seed, *, stamped=None, rim=None):
        self.dim = tuple(base.reference['physical_size_mm'])
        from .plate_seal import placement,serial
        self.seal_rect=placement(base.reference)
        self.seal_serial=serial(base.reference)
        self.geometry_id = base.reference.get("geometry_id", "car_single")
        self.aspect = base.image.shape[0]/base.image.shape[1]
        self.sheet, self.glyphs = stamped if stamped is not None else stamp(base,self.dim,p,seed)
        self.grid = _grid(self.dim)
        from .plate_mesh import sheet_skylight
        self.sky_delta = (sheet_skylight(self.dim,self.grid,dent_seed(p,seed),p.dent_count,p.dent_mm,
                                         p.rim_mm,p.rim_damage)
                          if p.material_version == CURRENT and (p.rim_mm or p.dent_mm and p.dent_count) else None)
        self.rim = None
        if p.material_version == CURRENT and p.rim_mm:
            from .render import _vector_working_raster
            scale = base.reference['rasterization']['supersampling']
            self.rim = rim if rim is not None else _vector_working_raster(base,scale,rim_only=True)
        from . import plate_damage
        self.damage = plate_damage.build(base,self.dim,self.grid,p,seed,seal_rect=self.seal_rect)
        self.seal_intact = None
        if self.damage is not None and self.damage.seal_wear is not None:
            # A bare metal scratch can still reflect but cannot carry a
            # hologram or its printed number. Track film separately from metal.
            self.seal_intact = 1.-self.damage.seal_wear[...,0]
        self.top = self.sheet
        self.layers = []
        self.elevations = []
        rise = np.zeros(self.grid,'f')
        for kind, height, grain, finish in soil_layers(self.dim,p,seed):
            rise += height
            self.layers.append((kind,height,grain,finish))
        # Frost and the glaze use the same local substrate as the other
        # deposits. Thin layers are displaced along with the embossed sheet.
        for key,value,thickness in (("plate frost",p.plate_frost,.32), ("plate ice",p.plate_ice,.92)):
            if value:
                field = _noise(self.grid,seed,key,18.,self.grid[1]/256.)
                rise += _blur(np.clip((field-1.+.01*value)*4.,0,1),.85)*thickness
        if self.damage is not None or rise.max()>0.:
            cut = None if self.damage is None else self.damage.displacement
            self.top = _sheet(self.sheet,rise,cut=cut)
            self.elevations = [part for name,z,_,_ in self.layers
                               if (part:=_patch(name,self.top,z)) is not None]
        self.parts = [(name,_closed_strap(name,obj,p)) for name,obj in strap_meshes(self.sheet,self.dim,p)]
        self.transparent = p.strap_material=="translucent"
        self.shadow_cache = {}
        # Build a light-space occluder map at fixed physical sampling. A
        # strap's head and tail cast shadows, even if they cover no glyph.
        h,w = self.grid
        self.ground = _resize(self.top.positions.astype('f'),self.grid)
        if self.top is self.sheet and not self.glyphs:
            u,v = np.meshgrid(np.linspace(0,1,w), np.linspace(0,1,h))
            self.ground = self.top.at(u,v).astype('f')
        # A curved sheet shortens in the XY projection. Build a metric height
        # map there; a uniform UV step is not a constant world-space step.
        xs = self.ground[0,:,0]
        ys = self.ground[:,0,1]
        self.minimum = np.float32((xs[0],ys[0]))
        self.step = np.float32(((w-1)/(xs[-1]-xs[0]),(h-1)/(ys[-1]-ys[0])))
        ix = np.interp(np.linspace(xs[0],xs[-1],w),xs,np.arange(w)).astype('f')
        iy = np.interp(np.linspace(ys[0],ys[-1],h),ys,np.arange(h)).astype('f')
        self.sheet_depth = cv2.remap(self.ground[...,2],*np.meshgrid(ix,iy),cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        self.highest = self.sheet_depth.copy()
        if self.parts:
            for name,obj in self.parts:
                xyz = obj.positions
                # Strap local UV describes its width. Its shadow must instead
                # follow the position of each band across the entire plate.
                pos = ((xyz[...,:2]-self.minimum)*self.step+.5)/[w,h]
                screen = np.dstack((pos,xyz[...,2]))
                _, z, _ = obj.raster(self.dim,self.grid,projected=screen)
                np.maximum(self.highest,z,out=self.highest)
        self.crest = float(self.highest.max())
        self.stride = min(.85,1./float(max(self.step))) if self.parts else .95

    def texture(self, src, p, seed, scale, ink):
        shape = src.shape[:2]
        if self.rim is not None:
            margin,paint,coverage = self.rim
            src = src.copy()
            ink = ink.copy()
            src[margin] = paint
            ink[margin] = coverage
        seal = self.seal_rect if p.plate_seal else None
        seal_light = None
        if p.overhang_shadow_strength:
            import random
            from ..training.dataset_augmentation import _apply_overhang_shadow_effect
            unlit = src
            src = _apply_overhang_shadow_effect(src,p,random.Random(seed))
            if seal is not None:
                # The registered label sits in an unprinted gap. Reuse its
                # local RGB transmission without moving the shadow pass or
                # applying it twice to exposed lacquer in the torn areas.
                from .plate_seal import window
                area,_ = window(shape,seal)
                seal_light = np.divide(src[area],unlit[area],where=unlit[area]>0,
                                       out=np.ones_like(unlit[area],dtype='f'))
        color, field, attenuation, refracted = surface(src,p,seed,scale,ink,damage=self.damage,
                                                       seal=seal,seal_light=seal_light)
        color = color.astype('f')
        opaque = np.zeros(shape,'f')
        for name,height,fine,finish in self.layers:
            z = _resize(height,shape)
            grain = _resize(fine,shape)
            if name == 'water':
                y,x = np.indices(shape,'f')
                dx = cv2.Sobel(z,cv2.CV_32F,1,0,scale=.35*scale)
                dy = cv2.Sobel(z,cv2.CV_32F,0,1,scale=.35*scale)
                drop = np.clip(z*4.,0,1)
                shifted = cv2.remap(color,x+dx*scale,y+dy*scale,cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
                color += (shifted*.94-color)*drop[...,None]
                field[...,2] += (.14-field[...,2])*drop
                if field.shape[2]>3:
                    field[...,3] *= 1.-drop
                refracted[(drop>0) & (np.hypot(dx,dy)*scale>1./64.)] = 1.
                attenuation += (1.-attenuation)*drop*.055
                continue
            if name == "mud":
                # A rough, absorbent soil body with granular albedo. Water
                # darkens the diffuse part and narrows its specular lobe.
                water = finish
                opaque_part = 1.-np.exp(-5.3*z)
                tone = np.float32([37.,65.,96.])*(.55+.72*grain[...,None])*(1.-.41*water)
                rough = .82-.65*water+.12*(grain-.5)
            elif name == "debris":
                opaque_part = grain
                tone = (_resize(finish,shape) if finish is not None else
                        np.where((z>.085)[...,None],np.float32([19,37,48]),np.float32([118,149,164])))
                rough = .84
            else:
                opaque_part = 1.-np.exp(-1.5*z)
                tone = np.float32([247,241,232] if name=="snow" else [160,175,182])*(.74+.28*grain[...,None])
                rough = .91 if name=="snow" else .28
            color += (tone-color)*opaque_part[...,None]
            field[...,2] += (rough-field[...,2])*opaque_part
            field[...,:2] *= (1.-opaque_part[...,None])
            if field.shape[2]>3:
                field[...,3] *= 1.-opaque_part
            attenuation += (1.-attenuation)*opaque_part
            opaque[(z>.002) & (opaque_part>.91 if name=="debris" else True)] = 1.
        return color.clip(0,255).astype('uint8'), field, cv2.merge((opaque,attenuation,refracted))

    def point(self, x, y):
        width,height = self.dim
        v = float(np.clip(.5-y*width/height,0,1))
        xyz = self.top.at(np.clip(x+.5,0,1),v)
        return xyz*np.float32([1,-1,1])/width

    def lighting(self, profile, external, seed=None):
        """Sources are always in the front half-space. Aim at the actual surface."""
        width,height = self.dim
        result = []
        minimum_z = max(.01,(self.crest+2.)/width)
        for src, dst, rgb, power, cone, radius in external[:3]:
            source = (float(src[0]),float(src[1]),max(minimum_z,float(src[2])))
            target = self.point(dst[0],dst[1]*height/(width*self.aspect)) if abs(dst[2])<1.e-7 else dst
            angle = math.radians(8.+34.*min(1.,cone/2.5))
            result.append((source,tuple(target),tuple(rgb),power,math.tan(angle),radius))
        while len(result)<3:
            result.append(((0,0,1),(0,0,0),(1,1,1),0.,.2,.08))
        layout = lamp_layout(profile, self.geometry_id)
        # A strip or a four-diode housing has one switch and one total flux.
        # Sample the luminous area in mm, not in dataset pixels.
        if layout == "frame":
            mounts = [(1, x, 3., 7.) for x in np.linspace(.075,.925,7)]
        elif layout == "mini":
            mounts = [(1, .5+dx/width, 6., 2.2) for dx in (-15.,-5.,5.,15.)]
        elif layout == "rear":
            mounts = [(1, .5, 10., 14.)]
        else:
            lift, radius = (-8.,3.) if layout == "bolts" else (4.,5.)
            mounts = [(i, getattr(profile,f"lamp{i}_position")*.01,lift,radius) for i in (1,2)]
        from .lamp_housing import decorate
        for slot,(i,x,lift,radius) in enumerate(mounts):
            def get(field):
                return getattr(profile,f"lamp{i}_{field}")
            mount = self.point(x-.5,(.5*height+min(lift,0.))/width)
            src = (mount[0],mount[1]+max(lift,0.)/width,max(minimum_z,mount[2]+get('offset')/width))
            aim = get('aim_x')*.01 if layout in ("pair","bolts") else x if layout=="frame" else .5
            target = self.point(aim-.5,(.5-.01*get('aim_y'))*height/width)
            color = tuple(get(k)/255. for k in ('red','green','blue'))
            power = .01*get('power') if get('enabled') else 0.
            if has_format_lighting(profile):
                # The shader measures distance in plate widths. Correct the
                # local source intensity for that unit and divide among LEDs.
                power *= (520./width)**2
                if layout not in ("pair","bolts"):
                    power *= (2.1 if layout == "frame" else 1.)/len(mounts)
            values=(src,tuple(target),color,power,math.tan(math.radians(.5*get('angle'))),radius/width)
            result.append(decorate(values,profile,i,slot,profile.seed if seed is None else seed))
        return result

    def shadows(self, lights, depths=()):
        fields = []
        for i,(source,_,_,energy,_,radius) in enumerate(lights):
            key = tuple(source),radius,bool(energy)
            if i not in self.shadow_cache or self.shadow_cache[i][0] != key:
                sheet = self._transmission(source,radius) if energy else np.ones(self.grid,'f')
                self.shadow_cache[i] = key,sheet
            fields.append(self.shadow_cache[i][1])
        if depths:
            from .plate_air import surface_visibility
            ground = self.ground*np.float32([1,-1,1])/self.dim[0]
            return surface_visibility(fields,depths,ground)
        return fields

    def contact_shadows(self, points, lights, depths=()):
        # OpenCV limits either remap axis to 32766.
        xyz = points*np.float32([self.dim[0],-self.dim[0],self.dim[0]])
        fields = [np.concatenate([self._transmission(src,radius,xyz[None,i:i+16000])[0]
                                for i in range(0,len(xyz),16000)]) if energy else 1.
                for src,_,_,energy,_,radius in lights]
        if depths:
            from .plate_air import surface_visibility
            return surface_visibility(fields,depths,points)
        return fields

    def _transmission(self, src, radius, receiver=None):
        """March towards one finite source with a widening penumbra, in mm."""
        width,height = self.dim
        lamp = np.asarray(src,'f')*np.float32([width,-width,width])
        surface = self.ground if receiver is None else receiver
        z = surface[...,2]
        maximum_rise = self.crest-float(z.min())
        if maximum_rise < .001:
            return np.ones_like(z)
        # Convert the ray direction to local grid steps. Projected shadows go
        # in the opposite direction, without flipping Y a second time.
        delta = lamp-surface
        horizontal = np.maximum(.001,cv2.magnitude(delta[...,0],delta[...,1]))
        inv = 1./horizontal
        ux = delta[...,0]*inv*self.step[0]
        uy = delta[...,1]*inv*self.step[1]
        slope = delta[...,2]*inv
        minimum_slope = float(slope.min())
        x,y = np.moveaxis((surface[...,:2]-self.minimum)*self.step,-1,0)
        block = np.zeros_like(z)
        softness = radius*width/np.maximum(1.,np.hypot(horizontal,delta[...,2]))
        # A sparse geometric progression can step over a 2 mm band or the
        # edge of a locking head, producing several disjoint false shadows.
        # Sample no further apart than the narrowest projected blocker.
        stride = self.stride
        extent = min(float(np.hypot(*self.dim)),maximum_rise/max(minimum_slope,1.e-5))
        for step in np.arange(.56,extent+stride,stride,dtype='f'):
            if step*minimum_slope>maximum_rise:
                break
            mx,my = x+ux*step,y+uy*step
            obstacle = cv2.remap(self.highest,mx,my,cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,borderValue=-500.)
            distance = z+.07+slope*step
            penumbra = .12+step*softness
            overlap = (obstacle-distance)/penumbra
            if self.transparent and self.parts:
                substrate = cv2.remap(self.sheet_depth,mx,my,cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT,borderValue=-500.)
                absorption = 1.-np.exp(-.32*np.maximum(0.,obstacle-substrate))
                overlap = np.maximum((substrate-distance)/penumbra,np.clip(overlap,0,1)*absorption)
            np.maximum(block,np.where(horizontal>step,overlap,0.),out=block)
        return 1.-(_blur(np.minimum(1.,block),.48) if receiver is None else np.minimum(1.,block))


def formed(base, p, seed, cache):
    shape = (*_SHAPE_KEYS,"dark_relief_strength","relief_profile_curve","relief_profile_preset")
    keys = (*shape,"strap_material",
            "strap_height","strap_head","strap_tail","plate_frost","plate_ice",
            "mud_mm","mud_cover","mud_water","plate_snow","slush","water_spots",
            "plate_insects","plate_dust","scratches","wear","sand_impacts","corrosion","dent_peeling",*RUST_SITES)
    key = (id(base),p.material_version,seed, *(getattr(p,k) for k in keys))
    old = cache.get("physical")
    # Toggling intact foil only changes the texture. Damage also changes
    # the height of torn edges, while the stamped metal remains reusable.
    if cache.get("die") != key or (old is not None and old.damage is not None and cache.get("seal") != p.plate_seal):
        # A change in the coating cannot change the path of a stamped glyph.
        die = (id(base),p.material_version,dent_seed(p,seed),*(getattr(p,k) for k in shape))
        same = old is not None and cache.get("stamp_key")==die
        same_base = old is not None and cache['die'][:2]==key[:2]
        model = FormedPlate(base,p,seed,stamped=(old.sheet,old.glyphs) if same else None,
                            rim=old.rim if same_base else None)
        cache.update(die=key,stamp_key=die,physical=model,seal=p.plate_seal)
    return cache["physical"]


def shade(rgb, normal, position, eye, roughness, lights, visibility, p, *, band=False,metal=0.,seal=None,uv=None,seal_serial=None,sky_delta=None,seal_intact=1.):
    """Linear exposure of a diffuse substrate and a dielectric coating.

    Night reduces ambient light, not the albedo of the sheet or the lamp flux.
    Auto-exposure gain is bounded. Clipping is done once after all emitters.
    """
    visible = None
    if seal is not None and uv is not None and p.plate_seal and not band:
        from .plate_seal import coverage
        seal_mask = coverage(uv,seal)*seal_intact
        # Limit the atlas lookups and spectral calculation to surviving foil.
        use = (seal_mask > 0) & (metal > 0)
        if use.any():
            visible = use
            foil_uv = uv[visible]
    if visible is not None and seal_serial:
        from .plate_seal import numbering
        ink=seal_mask*np.clip(metal/.97,0,1)
        ink[visible]*=numbering(foil_uv,seal,seal_serial)
        rgb=rgb*(1.-ink[...,None])+np.float32([17,36,100])*ink[...,None]
        roughness=roughness+(.46-roughness)*ink
        metal=metal*(1.-.98*ink)
    base = np.square(rgb/255.)
    n = _normal(normal)
    view = _normal(eye)
    facing = _dot(n,view)
    sky = _normal(np.float32([.32,.41,1.]))
    night = float(p.night_strength)
    ambient = (.006+.994*(1.-night)**2.7) * (1.-.5*(1.-n[...,2]))
    fill = p.night_light_strength*(.24+.48*_dot(n,sky))
    from ..training.plate_scene_profile import has_v8_effects
    if has_v8_effects(p):
        from .plate_optics import base_light
        rgb_fill,mix = base_light(p.night_light_warmth,p.night_light_strength)
        tint = np.float32(rgb_fill)
        incident = ambient[...,None]*(1.-mix+mix*tint)
        out = base*(incident+(fill*(1.-.78*ambient))[...,None]*tint)
    else:
        warmth = float(p.night_light_warmth)-.5
        tint = np.float32([1.+.68*warmth,1.,1.-.72*warmth])
        out = base*(ambient[...,None]+fill[...,None]*tint)
    if sky_delta is not None:
        out *= (1.+sky_delta)[...,None]
    rough = np.clip(roughness,.12,1.)
    if visible is not None:
        foil=(seal_mask*np.clip(metal,0,1))[visible,None]
        from .plate_seal import tint as foil_tint
        foil_view=np.broadcast_to(view,n.shape)[visible]
        foil_normal=n[visible]
        environment_half=_normal(sky+foil_view)
        environment_tint=foil_tint(foil_uv,sky+foil_view,seal,foil_normal)
        # Spectral filtering of existing sky/fill illumination, not emission.
        out[visible]*=1.+.6*foil*(environment_tint-1.)
        environment=(.06*ambient[visible]+.08*fill[visible])*_dot(foil_normal,environment_half)**12
        out[visible]+=environment[:,None]*foil*environment_tint
    for k,(src,dst,tint,energy,cone,radius) in enumerate(lights):
        if energy <= .001:
            continue
        src = np.asarray(src,'f')
        aim = src-np.asarray(dst,'f')
        axis = _normal(aim)
        ray = src-position
        l = _normal(ray)
        axial = np.sum(ray*axis,axis=-1)
        lateral = ray-axial[...,None]*axis
        width = np.maximum(.001, axial*cone+radius*.42)
        ratio = np.sum(lateral*lateral,axis=-1)/(width*width)
        # Smooth falloff and a finite source radius at the cone apex.
        spot = np.clip((1.22-ratio)/.86,0,1)
        spot *= spot*(3.-2.*spot)*(axial>0)*np.exp(-1.28*ratio)
        from .lamp_housing import response
        spot *= response(lights[k],-ray[...,0],-ray[...,1],-ray[...,2],width)
        nl = _dot(n,l)
        half = _normal(l+view)
        nh = _dot(n,half)
        f0 = .035+.57*metal
        f = f0+(1.-f0)*(1.-_dot(view,half))**5
        a2 = np.maximum(.001,rough**4+.24*radius**2)
        d = a2/(math.pi*(nh**2*(a2-1.)+1.)**2)
        v = .5/np.maximum(.001,nl*np.sqrt(a2+(1.-a2)*facing**2)+
                          facing*np.sqrt(a2+(1.-a2)*nl**2))
        spec = np.minimum(3.,d*v*f)*(.12+(1.-rough)**2)
        # Raised shoulders expose a narrow unprinted edge. The ink itself
        # also reflects light at grazing angles, independently of diffuse ink.
        bevel = 0. if band else np.clip((1.-n[...,2])*.88,0,.37)
        reflected = base*(1.-f[...,None])+np.asarray(spec+bevel+.009)[...,None]
        if visible is not None:
            spectral=foil_tint(foil_uv,l[visible]+foil_view,seal,foil_normal)
            reflected[visible]+=spec[visible,None]*foil*(spectral-1.)
        falloff = (.075 if k>=3 else 2.45)/np.maximum(.017 if k>=3 else .22,
                                                      np.sum(ray*ray,axis=-1)+radius*radius)
        amount = energy*(1.+night*1.65)*spot*nl*falloff*visibility[k]
        out += reflected*amount[...,None]*np.asarray(tint,'f')
    return np.sqrt(np.maximum(0.,out))*255.


def glass_layer(shape,p,seed,scale):
    if has_format_lighting(p):
        from .plate_deposits import glass_layer as layer
        return layer(shape,p,seed,scale)
    opacity, thickness = contamination(shape,seed,"glass",p.glass_insects,p.glass_dust,scale)
    opacity = _blur(opacity,.42*scale)
    body = _blur((thickness>.085).astype('f'),.42*scale)
    tint = np.float32([118.,149.,164.])+body[...,None]*np.float32([-96.,-115.,-118.])
    return opacity,body,tint


def on_glass(image,p,seed,scale,*,layer=None):
    opacity,body,tint = glass_layer(image.shape[:2],p,seed,scale) if layer is None else layer
    # A thin film on a lens is out of the plane of focus. It takes on the
    # incident colour locally, and never modifies the underlying plate UVs.
    illumination = _blur(_resize(image,(max(3,image.shape[0]//scale),max(3,image.shape[1]//scale))),3.)
    tint = tint*(.12+.88*(_resize(illumination,image.shape[:2]).astype('f')/255.))
    return (image+(tint-image)*opacity[...,None]).clip(0,255).astype('uint8'), opacity, body


def preview_soil(image, p, seed, scale, cache):
    """Keep the optical pattern fixed on the glass. Re-evaluate only its light."""
    h,w = image.shape[:2]
    key = (p.material_version,w,h,seed,p.glass_insects,p.glass_dust,scale)
    if cache.get('key') != key:
        cache.clear()
        amount, _, tint = glass_layer((h,w),p,seed,scale)
        cache.update(key=key,opacity=amount,inverse=1.-amount,tint=cv2.convertScaleAbs(tint))
    illumination = _blur(cv2.resize(image,(max(3,w//scale),max(3,h//scale))),3.)
    light = cv2.convertScaleAbs(illumination,alpha=.88,beta=30.6)
    tint = cv2.multiply(cache["tint"],cv2.resize(light,(w,h)),scale=1./255)
    return cv2.blendLinear(image,tint,cache["inverse"],cache["opacity"])


def strap_roughness(p):
    return .66-.0052*p.strap_gloss


def contact_light(p, lights, point, normal, radiance, model, depths=()):
    from .plate_scene import _capture_distance
    observer = _capture_distance(p)*np.float32([-.10,-.08,1.])
    return shade(radiance,normal,point,observer-point,
                 strap_roughness(p),lights,model.contact_shadows(point,lights,depths),p,band=True)


def capture(model, material, masks, p, scale, seed, uv, z, normal, gpu, distance):
    """Resolve the actual raised surface before the final sensor transform."""
    from .plate_scene import _raster, _digest
    h,w = material.shape[:2]
    width,height = model.dim
    texture, coat, visibility = model.texture(material,p,seed,scale,np.maximum.reduce(masks).astype('f')/255.)
    if model.top is not model.sheet:
        uv, z, normal = _raster(model.top,model.dim,(h,w),gpu,distance=distance)
    valid = np.isfinite(z)
    depth = np.where(valid,z,0.).astype('f')
    field = _sample(coat,uv)
    n = normal*np.float32([1,-1,1])
    n[...,:2] += field[...,:2]
    # Inverse of the off-axis capture projection, in plate widths.
    zz = depth/width
    factor = 1.-zz/distance
    xx = (np.arange(w,dtype='f')+.5)/w-.5
    yy = (.5-(np.arange(h,dtype='f')+.5)/h)*(height/width)
    point = np.dstack((xx*factor-.10*zz, yy[:,None]*factor-.08*zz, zz))
    eye = np.float32([-.10*distance,-.08*distance,distance])-point
    from .plate_optics import emitters
    lights = model.lighting(p,emitters(p,(h//scale,w//scale),include_disabled=True),seed)
    from .plate_air import incident
    depths = incident(p,seed,height/width,lights)
    if depths:
        from .plate_air import surface_visibility
        ground = model.ground*np.float32([1,-1,1])/width
        geometric = model.shadows(lights)
        shadows = surface_visibility(geometric,depths,ground)
    else:
        geometric = shadows = model.shadows(lights)
    texel = _sample(texture,uv)[...,::-1].astype('f')
    # Avoid allocating per-pixel transport buffers for every lamp at HQ.
    color = np.empty_like(texel)
    for row in range(0,h, max(1,98304//w)):
        strip = slice(row,row+max(1,98304//w))
        trans = [_sample(s,uv[strip]) if light[3] else 1. for s,light in zip(shadows,lights)]
        color[strip] = shade(texel[strip],n[strip],point[strip],eye[strip],field[strip,:,2],
                             lights,trans,p,metal=field[strip,:,3] if field.shape[2]>3 else 0.,
                             sky_delta=_sample(model.sky_delta,uv[strip]) if model.sky_delta is not None else None,
                             seal_intact=_sample(model.seal_intact,uv[strip]) if model.seal_intact is not None else 1.,
                             seal=model.seal_rect,uv=uv[strip],seal_serial=model.seal_serial)[...,::-1]
    maps = _sample(visibility,uv)
    maps[~valid] = 0
    binding = np.zeros((h,w),'uint8')
    parts = []
    for part,obj in model.parts:
        _, dz, norm = _raster(obj,model.dim,(h,w),gpu,distance=distance)
        hit = (dz>depth)&valid
        depth[hit] = dz[hit]
        binding[hit] = 1
        if hit.any():
            black = p.strap_material=="black"
            rgb = np.full((hit.sum(),3),16. if black else 218.,'f')
            ys,xs = np.nonzero(hit)
            level = dz[hit]/width
            front = 1.-level/distance
            points = np.column_stack((xx[xs]*front-.10*level, yy[ys]*front-.08*level, level))
            value = contact_light(p,lights,points,norm[hit]*np.float32([1,-1,1]),rgb,model,depths)
            if black:
                color[hit] = value[:,::-1]
                maps[hit,0] = 1.
                maps[hit,1] = 1.
            else:
                through = np.exp(-.32*np.maximum(.12,dz[hit]-z[hit])/np.maximum(.3,norm[hit,2]))
                color[hit] = color[hit]*through[:,None]+value[:,::-1]*(1.-through[:,None])
                maps[hit,1] = 1.-(1.-maps[hit,1])*through
        parts.append([part,len(obj.faces),int(hit.sum())])
    color[~valid]=0.
    info = dict(components=parts, triangles=len(model.top.faces), strap_sha256=_digest(binding),
                front_depth_sha256=_digest(z), shadow_sha256=_digest(np.asarray(geometric)),
                glyph_meshes=[(x.name,len(x.mesh.faces),x.height_mm) for x in model.glyphs],
                deposits=[(x.name,len(x.mesh.faces),x.height_mm) for x in model.elevations],
                light_shadow_pixels=[int((s<.95).sum()) for s in geometric])
    if depths:
        info["light_optical_depth_sha256"] = [_digest(x) if x is not None else None for x in depths]
    return color.clip(0,255).astype('uint8'),valid,uv,maps,info


def sensor(image,p,seed,scale):
    """Effects after lighting and glass, in sensor pixels for both cameras."""
    if p.night_bloom_strength:
        flux = cv2.subtract(image, (185,185,185,0))
        image = cv2.addWeighted(image,1.,_blur(flux,2.4*scale),1.6*p.night_bloom_strength,0)
    if p.blur_strength:
        image = _blur(image,1.35*scale*p.blur_strength)
    if p.noise_strength or p.night_iso_noise_strength:
        rng = _rng(seed,"sensor")
        grain = max(1,round(scale*p.noise_grain_size))
        h,w = image.shape[:2]
        raw = rng.standard_normal((math.ceil(h/grain),math.ceil(w/grain)),dtype='f')
        noise = cv2.resize(raw,(w,h),interpolation=cv2.INTER_NEAREST)
        amount = p.noise_strength*255.+p.night_iso_noise_strength*(5.+17.*p.night_strength)
        image = np.clip(image+amount*noise[...,None],0,255).astype('uint8')
    return image
