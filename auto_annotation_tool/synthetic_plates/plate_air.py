"""Finite billows between the plate and the camera.

Plate-width units, front at +Z. This is a seeded single-scattering
approximation, not a reconstruction of wind velocity or exhaust emissions.
"""
from functools import lru_cache
import math

import cv2
import numpy as np

from .plate_scene import _capture_distance, _rng


def enabled(p):
    from .precipitation import active
    return bool(p.air_fog or p.air_dust or p.air_smoke or active(p))


# Bounded sampling volume. Turbulence is evaluated in world space so the
# optical camera and a rotated observer can see the same individual eddies.
_NZ, _NY, _NX = 36, 84, 112
_DEPTH = 1.32


def _octave(rng, n):
    layers = rng.standard_normal((n,n,2*n),dtype='f')
    sheets = np.stack([cv2.resize(layer,(_NX,_NY),interpolation=cv2.INTER_CUBIC)
                       for layer in layers])
    return cv2.resize(sheets.reshape(n,-1),(_NX*_NY,_NZ),
                      interpolation=cv2.INTER_LINEAR).reshape(_NZ,_NY,_NX)


@lru_cache(maxsize=3)
def _plume(seed, kind, aspect, phase, angle):
    """Distort an expanding wake of overlapping puffs and a detached cloud."""
    rng = _rng(seed,"air "+kind)
    z,y,x = np.ogrid[0:_DEPTH:complex(_NZ), -.78:.78:complex(_NY), -1.:1.:complex(_NX)]
    a = math.radians(angle)
    c,s = math.cos(a),math.sin(a)
    cx = rng.uniform(-.26,.26)
    cy = -aspect*.24
    u = (x-cx)*c+(y-cy)*s
    v = (y-cy)*c-(x-cx)*s
    roll = _octave(rng,5)
    grit = _octave(rng,18)
    # Advect coherent billows through the depth of the wake. Independent
    # noise per slice would average to an almost uniform veil.
    grain = _rng(seed,"billow "+kind)
    xx = ((u-.38*phase)*64.+64.).astype('f')[0]
    yy = ((v+.04*math.sin(5.*phase))*64.+64.).astype('f')[0]
    def eddy(n):
        tile = cv2.resize(grain.standard_normal((n,n),dtype='f'),(128,128),
                          interpolation=cv2.INTER_CUBIC)
        return cv2.remap(tile,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    curl = eddy(11)
    xx += 4.*curl
    yy += 4.*eddy(14)
    swirl = .59*eddy(16)+.34*eddy(37)+.19*eddy(68)
    # A curl in the wake pulls apart the edge and exposes small clearings.
    twist = .048*np.sin(roll*1.6+phase*3.+z*6.)
    u = (u+twist+.019*grit+.035*swirl).astype('f')
    v = (v+.061*roll+.016*grit+.047*curl).astype('f')
    depth = (z+twist).astype('f')
    cloud = np.zeros_like(roll)
    for i in range(7):
        age = phase*(.34+.66*i/6.)
        reach = .65*age + .069*i/6.
        width = (.081+.29*age)*rng.uniform(.72,1.34)
        lateral = rng.uniform(-.13,.13)+.085*math.sin(9.*age+i)
        up = .058+i*.048+age*.38
        r2 = ((u-reach)/(1.31*width))**2+((v-lateral)/width)**2+((depth-up)/width)**2
        cloud += np.maximum(0.,1.-r2*.57)**2
    # Residual air close to the plate catches the very short lamp beams.
    # Fog also has a broad bank behind the dense pockets.
    bank = np.exp(-1.3*z).astype('f')
    t = .091+.12*phase if kind=="fog" else .034
    field = cloud*(1.79-phase*1.14)*(1. if kind!="smoke" else 1.24)
    if kind == "fog":
        field += .23*np.maximum(0.,roll+.34)
    field = t*bank+field*np.clip(.89+.41*roll+.23*grit+.78*swirl,.015,2.4)
    field *= np.minimum(1.,(_DEPTH-z)*5.)*np.clip((1.-np.maximum(abs(x),abs(y)/.78))*6.,0.,1.)
    field = field.astype('f')
    field.setflags(write=False)
    return field


@lru_cache(maxsize=3)
def _wisps(seed,kind,phase,angle):
    """Whorls finer than a voxel, advected with the centre of the billow."""
    rng = _rng(seed,"wisps "+kind)
    n = 448
    y,x = np.indices((n,n),dtype='f')
    theta = math.radians(angle)
    x -= phase*math.cos(theta)*n*.19
    y -= phase*math.sin(theta)*n*.19
    def octave(size):
        tile = cv2.resize(rng.standard_normal((size,size),dtype='f'),(n,n),
                          interpolation=cv2.INTER_CUBIC)
        return cv2.remap(tile,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    # Integrate two scales of divergence-free displacement (curl noise).
    for size,amount in ((19,7.),(47,1.8)):
        stream = octave(size)
        dy,dx = np.gradient(stream)
        x += dy*(amount*n/size)
        y -= dx*(amount*n/size)
    detail = .55*octave(25)+.38*octave(57)+.21*octave(133)+.09*octave(256)
    detail.setflags(write=False)
    return detail


def _rays(rows, cols, p, aspect, geometry, view):
    """Construct camera rays in the same XYZ frame as the local emitters."""
    y,x = np.indices((rows,cols),dtype='f')
    distance = _capture_distance(p)
    if view is None:
        w,h = geometry["input_size"]
        ow,oh = geometry["output_size"]
        screen = np.dstack(((x+.5)*(ow/cols)-.5,(y+.5)*(oh/rows)-.5))
        xy = cv2.perspectiveTransform(screen,np.linalg.inv(np.asarray(geometry["matrix"],'d')))
        u = (xy[...,0]+.5)/w-.5
        v = (.5-(xy[...,1]+.5)/h)*aspect
        return (u,v,0.),(-.10-u/distance,-.08-v/distance,1.),0.,min(distance,_DEPTH)
    a,b,c = np.asarray(view.rotation,'f')
    u = ((x+.5)*(view.size[0]/cols)-view.center[0])/view.scale
    v = (view.center[1]-(y+.5)*(view.size[1]/rows))/view.scale
    origins = tuple(u*dx+v*dy for dx,dy in zip(a,c))
    side = math.hypot(b[0],b[1])
    span = min(distance,_DEPTH+side*.95)
    return (origins,-b,-span,side) if b[2]>0 else (origins,-b,-side,span)


def _sample(field, x,y,z):
    # Bilinear within two planes and linear between them. The 3D observer
    # requires a different depth for each sample of an oblique slice.
    nz,ny,nx = field.shape
    mx = (x+1.)*((nx-1)/2.)
    my = (y+.78)*((ny-1)/1.56)
    iz = z*((nz-1)/_DEPTH)
    if np.ndim(iz)==0:
        i = min(nz-2,int(iz))
        plane = cv2.addWeighted(field[i],1.-(iz-i),field[i+1],iz-i,0.)
        return cv2.remap(plane,mx,my,cv2.INTER_LINEAR)
    iz = np.clip(iz,0.,nz-1.001)
    i = np.floor(iz)
    atlas = field.reshape(-1,nx)
    my = np.clip(my,0.,ny-1.)+i*ny
    low = cv2.remap(atlas,mx,my,cv2.INTER_LINEAR)
    high = cv2.remap(atlas,mx,my+ny,cv2.INTER_LINEAR)
    result = low+(high-low)*(iz-i)
    result[(z<0.)|(z>_DEPTH)] = 0.
    return result


def _density(field, detail, x, y, z):
    scale = .5*(detail.shape[0]-1)
    dx = (x+.13*z+1.)*scale
    dy = (y+.09*z+1.)*scale
    wisps = cv2.remap(detail,dx,dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    return _sample(field,x,y,z)*np.clip(1.+.69*wisps,.12,2.1)


def wind(p):
    """The XY tool points downwind. V7 did not use this tool for air."""
    from ..training.plate_scene_profile import has_v8_effects
    force = p.dirt_flow_wind_strength if has_v8_effects(p) else 0.
    return (p.dirt_flow_air_angle,force) if force else (0.,0.)


@lru_cache(maxsize=3)
def _advected(seed,kind,aspect,phase,angle,direction,force):
    """Trace material coordinates upwind before either source or eye sampling.

    The axis of the wake is independent of wind. Higher speed introduces
    transverse shear, smaller rolls and depth-dependent downstream transport.
    """
    field = _plume(seed,kind,aspect,phase,angle)
    detail = _wisps(seed,kind,phase,angle)
    if not force:
        return field,detail
    heading = math.radians(direction)
    c,s = math.cos(heading),math.sin(heading)
    response = {"fog":.76,"smoke":1.12,"dust":.94}[kind]
    strength = response*force
    age = .16+.84*phase
    seed_angle = _rng(seed,"wind "+kind).uniform(-math.pi,math.pi)
    # Streamwise stretching of a wake, with paired counter-rotating eddies.
    # Pressure changes with depth, even along a single line of sight.
    def upwind(x,y,z):
        along = x*c+y*s
        across = y*c-x*s
        freq = 7.+force*16.
        shear = strength*(.056+.31*age)*(.39+.83*z)
        u = (along-shear)/(1.+.67*age*strength)
        v = across*(1.+.17*age*strength)
        f = freq*(.56*u-.22*phase)+seed_angle
        g = freq*(v+.23*z)+.61*np.sin(f)
        k = freq*(z-.37*u)+.73*np.cos(g)
        swirl = strength*(.023+.061*age)
        along = u+swirl*(np.sin(g)*np.cos(k)+.4*np.sin(2.1*f+g))
        across = v+swirl*(np.sin(k)*np.cos(f)+.38*np.sin(2.3*g-f))
        depth = z+swirl*np.sin(f)*np.cos(g)*np.minimum(1.,z*8.)
        return c*along-s*across,s*along+c*across,depth

    z,y,x = np.indices(field.shape,dtype='f').reshape(3,-1,_NX)
    wx,wy,wz = upwind(x*(2./(_NX-1))-1.,y*(1.56/(_NY-1))-.78,z*(_DEPTH/(_NZ-1)))
    advected = _sample(field,wx,wy,wz).reshape(field.shape)
    # Ease the edge of the simulation domain as the wake leaves the box.
    advected *= np.clip((1.-np.maximum(abs(x*2./(_NX-1)-1.),abs(y*2./(_NY-1)-1.)))*9.,0.,1.).reshape(field.shape)
    n = detail.shape[0]
    y,x = np.indices(detail.shape,dtype='f')
    u,v,_ = upwind(x*(2./(n-1))-1.,y*(2./(n-1))-1.,.26)
    fine = cv2.remap(detail,(u+1.)*((n-1)*.5),(v+1.)*((n-1)*.5),cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT_101)
    advected.setflags(write=False)
    fine.setflags(write=False)
    return advected,fine


def _medium(p,seed,aspect,*,full_frame=False):
    from .precipitation import active
    fine = .048*p.air_rain+.073*p.camera_snow if active(p) else 0.
    if full_frame and active(p):
        # Light drizzle is resolved drops, not a milky veil. The unresolved
        # spray rises towards a downpour, through the same shared medium.
        fine = .048*p.air_rain*(.75*(p.air_rain*.01)**1.6)+.073*p.camera_snow
    return seed,aspect,p.air_phase*.01,p.air_direction,*wind(p),p.air_fog,p.air_dust,p.air_smoke,fine


@lru_cache(maxsize=3)
def _suspended(seed,aspect,phase,angle,direction,force,fog,fine):
    # Unresolved spray and powder are a continuous scattering medium.
    # Mix them with the neutral fog channel before light and camera rays
    # are traced. The resolved individual particles remain separate.
    rng = _rng(seed,"suspended precipitation")
    field = np.clip(.55+.16*_octave(rng,5)+.12*_octave(rng,16),.05,1.3)
    detail = _wisps(seed,"rain",.3,direction+force*18.)
    if fog:
        bank,whorls = _advected(seed,"fog",aspect,phase,angle,direction,force)
        weight = fog/(fog+fine)
        field = field+(bank-field)*weight
        detail = detail+(whorls-detail)*weight
    return field,detail


def _components(medium):
    seed,aspect,phase,angle,direction,force,fog,dust,smoke,fine = medium
    for kind,amount in zip(("fog","dust","smoke"),(fog+fine,dust,smoke)):
        if amount:
            if kind=="fog" and fine:
                field,detail = _suspended(seed,aspect,phase,angle,direction,force,fog,fine)
            else:
                field,detail = _advected(seed,kind,aspect,phase,angle,direction,force)
            yield kind,field,detail,.038*amount


@lru_cache(maxsize=2)
def _extinction(medium):
    # Shared 3D extinction grid for the light rays. Independent of viewpoint,
    # lamp settings, phase function, dust colour and shutter motion.
    z,y,x = np.indices((_NZ,_NY,_NX),dtype='f').reshape(3,-1,_NX)
    x = x*(2./(_NX-1))-1.
    y = y*(1.56/(_NY-1))-.78
    z = z*(_DEPTH/(_NZ-1))
    sigma = np.zeros_like(x)
    for _,field,detail,k in _components(medium):
        sigma += k*_density(field,detail,x,y,z)
    return sigma.reshape(_NZ,_NY,_NX)


LIGHT_GRID = (20, 42, 56)


@lru_cache(maxsize=12)
def _light_depth(medium, source):
    """Incident optical depth for one source. Integrate up to the box exit."""
    sigma = _extinction(medium)
    nz,ny,nx = LIGHT_GRID
    z,y,x = np.indices(LIGHT_GRID,dtype='f').reshape(3,-1,nx)
    x = x*(2./(nx-1))-1.
    y = y*(1.56/(ny-1))-.78
    z = z*(_DEPTH/(nz-1))
    dx,dy,dz = (np.float32(a)-coord for a,coord in zip(source,(x,y,z)))
    reach = np.ones_like(x)
    for pos,delta,lo,hi in ((x,dx,-1.,1.),(y,dy,-.78,.78),(z,dz,0.,_DEPTH)):
        span = np.where(delta>0,hi-pos,pos-lo)
        reach = np.minimum(reach,span/np.maximum(np.abs(delta),1.e-7))
    reach = np.maximum(0.,reach)
    distance = np.sqrt(dx*dx+dy*dy+dz*dz)*reach
    # Short emitters only need high accuracy in the small volume between
    # their housing and the sheet. Use midpoints, including the near field.
    steps = 6 if source[2]<.36 else 12
    depth = np.zeros_like(x)
    for step in range(steps):
        t = ((step+.5)/steps)*reach
        depth += _sample(sigma,x+dx*t,y+dy*t,z+dz*t)
    depth *= distance/steps
    depth.setflags(write=False)
    return depth.reshape(LIGHT_GRID)


def incident(p,seed,aspect,lights,*,full_frame=False):
    if not enabled(p):
        return ()
    key = _medium(p,seed,aspect,full_frame=full_frame)
    return tuple(_light_depth(key,tuple(src)) if power>.001 else None
                 for src,_,_,power,_,_ in lights)


def surface_visibility(shadows, depths, points):
    """Multiply geometric shadow transmission by source-to-receiver transmission."""
    if not depths:
        return shadows
    x,y,z = np.moveaxis(np.atleast_2d(points).astype('f',copy=False).reshape(-1,3),-1,0)
    # OpenCV remap axes must fit int16 even for a long sequence of contact hits.
    shape = points.shape[:-1]
    result = []
    for shadow,depth in zip(shadows,depths):
        if depth is None:
            result.append(shadow)
            continue
        def chunk(lo):
            sel = slice(lo,lo+16000)
            return _sample(depth,x[None,sel],y[None,sel],np.maximum(0.,z[None,sel]))
        tau = np.concatenate([chunk(lo) for lo in range(0,len(z),16000)],axis=1).reshape(shape)
        result.append(shadow*np.exp(-tau))
    return result


def _phase(cosine, g):
    """Henyey–Greenstein relative to isotropic scattering, directions of travel."""
    return (1.-g*g)/np.maximum(.001,1.+g*g-2.*g*cosine)**1.5


def _beam(x,y,z, source, direction, radius, cone, strength, local, eye, phase_g, depth,emitter=None):
    """Same finite spotlight cone as the surface shader, before N dot L."""
    dx,dy,dz = (x-source[0], y-source[1], z-source[2])
    axial = dx*direction[0]+dy*direction[1]+dz*direction[2]
    r2 = dx*dx+dy*dy+dz*dz
    along = np.maximum(.001,axial*cone+radius*.42)
    ratio = np.maximum(0.,r2-axial*axial)/(along*along)
    spot = np.clip((1.22-ratio)/.86,0,1)
    spot *= spot*(3.-2.*spot)*(axial>0)*np.exp(-1.28*ratio)
    if emitter is not None:
        from .lamp_housing import response
        spot *= response(emitter,dx,dy,dz,along)
    falloff = (.075 if local else 2.45)/np.maximum(.017 if local else .22,r2+radius*radius)
    cosine = (dx*eye[0]+dy*eye[1]+dz*eye[2])/np.sqrt(np.maximum(1.e-7,r2))
    transmission = np.exp(-_sample(depth,x,y,z))
    return np.minimum(9.,spot*strength*falloff)*transmission*_phase(cosine,phase_g)


def appearance(p):
    tint = p.air_tint*.01
    return {"fog":((.92,.91,.89),.45),
            "dust":((.39-.105*tint,.53-.018*tint,.66+.087*tint),.32),
            "smoke":((.16,.155,.15),.21)}


def exposure(p):
    sky = .009+.88*(1.-p.night_strength)**2.4+.27*p.night_light_strength
    from ..training.plate_scene_profile import has_v8_effects
    from .plate_optics import base_light
    color,mix = base_light(p.night_light_warmth,p.night_light_strength)
    sky = np.full(3,sky,'f')
    if has_v8_effects(p):
        sky *= 1.-mix+mix*np.float32(color[::-1])
    return sky,.01*p.air_scatter*(1.+p.night_strength*1.65)


def transport(p, seed, aspect, size, lights, *, geometry=None, view=None):
    """Integrate extinction and in-scattered BGR radiance, back to front."""
    width,height = size
    scale = min(1., (152 if view else 288)/max(width,height))
    rows,cols = max(2,round(height*scale)),max(2,round(width*scale))
    rgb = np.zeros((rows,cols,3),'f')
    through = np.ones((rows,cols),'f')
    origins, ray, low, high = _rays(rows,cols,p,aspect,geometry,view)
    occluded = None
    if view and ray[2]<-.0001:
        # A reverse view can see the plume around, but not through, the sheet.
        t = -origins[2]/ray[2]
        occluded = (np.abs(origins[0]+ray[0]*t)<=.5)&(np.abs(origins[1]+ray[1]*t)<=.5*aspect)
    optics = appearance(p)
    media = tuple(_components(_medium(p,seed,aspect)))
    active = []
    if p.air_scatter:
        depths = incident(p,seed,aspect,lights)
        for i,(src,dst,color,power,cone,radius) in enumerate(lights):
            if power<=.001:
                continue
            axis = np.float32(dst)-src
            axis /= max(1.e-6,float(np.linalg.norm(axis)))
            active.append((np.float32(src),axis.astype('f'),radius,cone,power,i>=3,np.float32(color[::-1]),depths[i],lights[i]))
    # Denser steps at the sheet prevent missing the short beams of the LEDs.
    count = 18 if view else 32
    curve = np.linspace(0.,1.,count+1)**1.62
    levels = high*curve
    if low<-.001:
        levels = np.unique(np.r_[low*curve[::-1], levels])
    step_length = np.sqrt(sum(v*v for v in ray))
    eye = tuple(v/step_length for v in ray)
    sky,gain = exposure(p)
    for start,stop in zip(levels,levels[1:]):
        mid = np.float32((start+stop)*.5)
        x,y,z = (o+mid*d for o,d in zip(origins,ray))
        if view and (z.max()<=0. or z.min()>=_DEPTH):
            continue
        sigma = np.zeros_like(through)
        anisotropy = np.zeros_like(through)
        reflectance = np.zeros_like(rgb)
        for kind,field,detail,density in media:
            albedo,g = optics[kind]
            layer = _density(field,detail,x,y,z)*density
            sigma += layer
            anisotropy += layer*g
            reflectance += layer[...,None]*np.float32(albedo)
        if sigma.max()<1.e-6:
            continue
        lighting = np.full_like(rgb,sky)
        phase_g = anisotropy/np.maximum(1.e-6,sigma)
        for src,axis,radius,cone,power,local,color,depth,emitter in active:
            if axis[2]<0 and np.min(z)>src[2]+radius:
                continue
            beam = _beam(x,y,z,src,axis,radius,cone,power,local,eye,phase_g,depth,emitter)
            lighting += beam[...,None]*color*gain*(1.9 if local else .72)
        tr = np.exp(-sigma*(np.float32(stop-start)*step_length))
        rgb *= tr[...,None]
        rgb += reflectance*lighting*((1.-tr)/np.maximum(1.e-6,sigma))[...,None]
        through *= tr
    if occluded is not None:
        through[occluded] = 1.
        rgb[occluded] = 0.
    return through,rgb


def apply(image, transport_maps):
    """Bound scratch space at HQ and preserve colour outside the plume."""
    h,w = image.shape[:2]
    trans, radiance = transport_maps
    through = cv2.resize(trans,(w,h),interpolation=cv2.INTER_LINEAR)
    light = cv2.resize(radiance,(w,h),interpolation=cv2.INTER_LINEAR)
    out = np.empty_like(image)
    step = max(1,131072//w)
    for y in range(0,h,step):
        strip = slice(y,y+step)
        linear = cv2.multiply(image[strip],image[strip],dtype=cv2.CV_32F)
        tr = cv2.cvtColor(through[strip],cv2.COLOR_GRAY2BGR)
        cv2.multiply(linear,tr,dst=linear)
        cv2.addWeighted(linear,1.,light[strip],65025.,0,dst=linear)
        cv2.sqrt(linear,dst=linear)
        cv2.convertScaleAbs(linear,dst=out[strip])
    return out,through
