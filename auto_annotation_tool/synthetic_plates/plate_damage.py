"""Directional abrasion of printed reflective sheeting in material coordinates.

The tracks are sampled in millimetres on the developed panel. The same cut
profile drives the displaced mesh, sub-vertex slopes and exposed material.
Depths and optical parameters are relative simulation values.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .plate_scene import _noise, _rng


def _sat(value):
    return np.clip(value,0.,1.)


def _ramp(x,a,b):
    v = _sat((x-a)/(b-a))
    return v*v*(3.-2.*v)


def _resize(array,shape):
    if array.shape[:2]==shape:
        return array
    mode = cv2.INTER_AREA if shape[1]<array.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(array,shape[::-1],interpolation=mode)


def _tracks(shape,seed,ppm,strength,relief):
    """Curved dragging contacts with a shared path and finer parallel cuts."""
    h,w = shape
    length_mm = w/ppm
    rng = _rng(seed,"coating contacts")
    cuts = np.zeros(shape,'f')
    transfers = np.zeros_like(cuts)
    for i in range(math.ceil(4.5*strength)):
        amount = min(1.,4.5*strength-i)
        # One main scrape, with subsequent independent, shorter contacts.
        x0 = rng.uniform(.26,.74)*w
        y0 = rng.uniform(.16,.84)*h
        length = min(length_mm*.76,rng.uniform(95,210) if i==0 else rng.uniform(40,133))
        theta = rng.uniform(-.47,.47) if i%3!=2 else rng.uniform(-1.35,1.35)
        bend = float(rng.choice([-1.,1.]))*length*rng.uniform(.035,.18)
        wave = rng.uniform(0.,2*math.pi)
        width = rng.uniform(3.2,9.) if i==0 else rng.uniform(1.7,6.)
        c,s = math.cos(theta),math.sin(theta)
        reach = abs(bend)+2.5*width+5.
        dx = math.ceil(ppm*(.52*length*abs(c)+reach*abs(s)))
        dy = math.ceil(ppm*(.52*length*abs(s)+reach*abs(c)))
        patch = np.s_[max(0,int(y0)-dy):min(h,int(y0)+dy+1),max(0,int(x0)-dx):min(w,int(x0)+dx+1)]
        y,x = np.ogrid[patch]
        x,y = ((x-x0)/ppm).astype('f'),((y-y0)/ppm).astype('f')
        u = (x*c+y*s)*2./length
        path = bend*(u*u-.29)+.85*np.sin(4.7*u+wave)+.23*np.sin(15.*u+wave)
        v = (y*c-x*s)-path
        # Vary local contact pressure, curvature and width independently.
        taper = _ramp(1.-np.abs(u),0.,.26)
        load = .58+.25*np.cos(5.1*u+wave)+.13*np.sin(12.*u-wave)
        local = relief[patch]
        contact = np.clip(.86+.30*local+.08*np.sin(u*19.+wave),.54,1.21)
        grain = _noise(v.shape, seed, "scuff grain "+str(i),1.3,ppm)
        fine = _noise(v.shape, seed, "scuff fine "+str(i),.44,ppm)
        span = width*(.55+.47*load+.22*grain)
        band = _sat(1.-(v/span)**2)*taper
        # Some passes leave just a narrow hairline, others rub a whole
        # patch of sheeting. Keep fibre width independent of track length.
        rub = (1.,.28,.75,.19,.53)[i]
        transfer = band*contact*(.19+.57*grain+.34*fine)*amount
        np.maximum(transfers[patch],transfer*rub,out=transfers[patch])
        depth = band*load*contact*(.25+.29*grain)*rub
        # The sharpest core meanders within the broad rub. Other grains
        # engage intermittently; they do not have common straight endpoints.
        for j in range(10):
            offset = 0. if j==0 else rng.uniform(-1.15,1.15)*width
            phase = rng.uniform(0.,math.tau)
            start = -.99 if j==0 else rng.uniform(-.98,.22)
            end = .97 if j==0 else rng.uniform(max(.32,start+.21),1.)
            envelope = _ramp(u,start,start+.15)*_ramp(end-u,0.,.21)
            half = ((.40+rub*.74) if j==0 else rng.uniform(.13,.62))
            half = half*(.36+.56*load+.26*np.sin(10.*u+phase)+.44*fine)
            track = offset*(.93+.13*u)+.28*np.sin(9.*u+phase)+.14*(grain-.5)
            profile = _sat(1.-np.abs(v-track)/(half+.12))
            pressure = .54+.39*np.sin(4.2*u+phase)+.13*np.cos(23*u-wave)
            if j==0:
                pressure = .55+.5*load+.15*np.cos(14*u+wave)
            score = profile*envelope*pressure*contact*(.82+.38*fine)*(1. if not j else rub)
            np.maximum(depth,score+.31*depth*profile,out=depth)
        np.maximum(cuts[patch],depth*amount*(.58+.76*strength),out=cuts[patch])
    return _sat(cuts),_sat(transfers)


def _impacts(shape,seed,ppm,strength,exposure):
    """Localized gravel spray with fine pits and a few irregular chips."""
    h,w = shape
    rng = _rng(seed,"coating grit")
    pattern = _noise(shape,seed,"sand lobes",27.,ppm)
    grain = _noise(shape,seed,"sand fine",.44,ppm)
    y = np.linspace(0,1,h,dtype='f')[:,None]
    flux = (.32+.74*pattern+.36*y**2)*(.86+.45*exposure)
    # Unresolved impacts mostly dull the outer film.
    haze = _sat(flux*strength*(.23+.72*grain))
    dots = _sat((grain-.967+.071*haze)*12.)*haze
    centers = np.zeros_like(haze)
    # Rare chips accompany groups of smaller strikes with a common heading.
    count = round(strength*w*h/(ppm*ppm*255.))
    for _ in range(count):
        x,y = int(rng.uniform(0,w)),int(rng.uniform(0,h))
        if rng.random()>.19+.78*flux[y,x]:
            continue
        radius = min(1.82,rng.lognormal(-.4,.61))*ppm
        for j in range(int(rng.integers(3,10))):
            a = x if not j else round(x+rng.normal(0.,3.8)*ppm)
            b = y if not j else round(y+rng.normal(0.,2.15)*ppm)
            r = radius if not j else radius*rng.uniform(.11,.46)
            axes = (max(1,round(r)),max(1,round(.7*r)))
            cv2.ellipse(centers,(a,b),axes,float(rng.uniform(-50,50)),0.,360.,
                        float(rng.uniform(.68,1.) if not j else rng.uniform(.3,.85)),-1)
    chips = _sat(centers*(.39+.84*grain+.27*pattern))
    rim = _sat(cv2.dilate(chips,np.ones((3,3),'uint8'))-chips)
    return _sat(chips+.68*dots),haze,rim


def _oxide(shape,seed,ppm,intensity,defects,edge):
    """Original v8 pale oxide. Keep archived recipes pixel-reproducible."""
    h,w = shape
    rng = _rng(seed,"coating breaches")
    points = np.zeros(shape,"uint8")
    n = max(3,round(16*(h+w)/ppm/640.))
    for _ in range(n):
        pos = int(rng.choice((0,h-1)))
        if rng.random()<.73:
            points[pos,int(rng.uniform(.02,.98)*w)] = 1
        else:
            points[int(rng.uniform(.02,.98)*h),int(rng.choice((0,w-1)))] = 1
    damaged = np.flatnonzero(defects>.53)
    if damaged.size:
        points.ravel()[rng.choice(damaged,min(len(damaged),n),replace=False)] = 1
    else:
        # Isolated old pinholes can exist even without a fresh scratch.
        points.ravel()[rng.integers(0,w*h,max(1,n//3))] = 1
    # Fine winding tracks grow outwards under the laminate. Use the same
    # germ points and paths for every age, revealing more of each with time.
    filaments = np.zeros_like(points)
    roots = np.argwhere(points)
    for y,x in roots:
        # A breach tends to spread beneath one side of the lifting film.
        heading = math.atan2(h*.5-y,w*.5-x) if x in (0,w-1) else rng.uniform(0.,math.tau)
        if y in (0,h-1):
            heading = math.copysign(math.pi*.5,h*.5-y)
        for _ in range(int(rng.integers(3,9))):
            theta = rng.normal(heading,.85)
            turn = np.cumsum(rng.normal(0.,.53,26))+theta
            stride = rng.uniform(.22,.74)*ppm
            coords = np.cumsum(np.stack((np.cos(turn),np.sin(turn)),axis=1)*stride,axis=0)
            path = np.rint(coords+[x,y]).astype('i')
            cv2.polylines(filaments,[path[:max(2,round(26*intensity))]],False,1,1)
    filaments = cv2.GaussianBlur(filaments.astype('f'),(3,3),.52)
    distance = cv2.distanceTransform(1-points,cv2.DIST_L2,5)/ppm
    scale = _noise(shape,seed,"oxide blooms",11.,ppm)
    strands = _noise(shape,seed,"oxide veins",2.4,ppm)
    fine = _noise(shape,seed,"oxide powder",.45,ppm)
    spread = 1.+intensity*14.
    front = .68*scale+.55*strands+.26*fine+.81*filaments-distance/spread
    paths = _ramp(defects,.20,.8)*(.66+.62*strands)
    lifted = _sat(_ramp(front,.12,.52)+paths+.43*edge*strands+filaments)*intensity**.61
    pitting = _ramp(front+.37*paths,.43,.86)
    pits = _sat((.42*pitting+.69*fine**3+.25*filaments)*lifted+.87*intensity*paths)
    return lifted,pits


def _rust_palette():
    # BGR diffuse albedo, from ochre flakes to deep umber cavities.
    stops = [(58,164,241),(30,124,224),(18,84,190),(21,54,143),(17,34,89),(10,18,42)]
    return np.stack([np.interp(np.linspace(0,1,256),np.linspace(0,1,len(stops)),channel)
                     for channel in zip(*stops)],axis=-1).round().astype("uint8")[:,None,:]


_RUST_BGR = _rust_palette()


def _rust(p,dim,seed,ppm,cuts,dull,chips,raised,edge_mm,grain,peeling=None):
    """Grow each breach separately in developed millimetres, before lighting.

    The age is a relative weathering stage. It reveals more of a fixed,
    porous front rather than resampling the underlying damage. Overlapping
    spots share one coating, never several stacked layers of opaque paint.
    """
    from .plate_mesh import dent_field, folded_corner, rim_breach
    shape = h,w = grain.shape
    u,v = np.broadcast_arrays((np.arange(w,dtype='f')[None,:]+.5)/w,
                              (np.arange(h,dtype='f')[:,None]+.5)/h)
    patches = _noise(shape,seed,"rust islands",12.,ppm)
    veins = _noise(shape,seed,"rust pores",1.9,ppm)
    texture = .49*patches+.31*veins+.2*grain
    oxide = np.zeros_like(grain)
    mature = np.zeros_like(grain)
    pits = np.zeros_like(grain)

    def grow(site,age,reach):
        # Millimetre-scale capillary spread starts only in the actual breach.
        # Sparse roots avoid covering the whole panel with a uniform tint.
        age *= .01
        core = _ramp(site,.04,.86)
        roots = (site*(.47+.93*texture)>.54).astype('uint8')
        spread = core
        if cv2.countNonZero(roots):
            distance = cv2.distanceTransform(1-roots,cv2.DIST_L2,5)
            front = 1.-distance/(ppm*(.12+reach*age**1.38))
            bloom = _ramp(front+1.62*(texture-.5),.29,.89)
            spread = np.maximum(core,bloom*(.46+.47*veins))
        coverage = _sat(spread*(.74+.68*texture))*min(1.,age**.54*1.28)
        np.maximum(oxide,coverage,out=oxide)
        # Older, dark material remains near the core. Fresh outer edges
        # retain their ochre colour even on an otherwise old scratch.
        local = age*(.28+.57*core)+.18*core+.04*spread
        np.maximum(mature,coverage*local,out=mature)
        holes = _ramp(.42*core+.28*veins+.39*grain+.3*age,.89,1.23)
        np.maximum(pits,coverage*holes*age,out=pits)

    if p.scratches and p.scratch_age:
        grow(_ramp(cuts,.065,.69),p.scratch_age,3.8)
    if p.wear and p.wear_age:
        # The dull film is much wider than the few places worn through.
        worn = dull*(.32+.68*raised)*(.48+.86*patches)
        grow(_ramp(worn,.43,1.12),p.wear_age,1.7)
    if p.sand_impacts and p.sand_age:
        grow(_ramp(chips,.21,.97),p.sand_age,1.65)
    if p.dent_mm and p.dent_count and p.dent_age:
        bowl = dent_field(u,v,dim,seed,p.dent_count)
        # Broken lacquer on stressed shoulders and occasional centre impacts.
        stress = 4.*bowl*(1.-bowl)+.55*bowl**6
        site=stress*_ramp(texture,.45,.83)*np.sqrt(p.dent_mm/8.) if peeling is None else peeling
        grow(site,p.dent_age,3.6)
    if p.fold_mm and p.fold_age:
        fold = folded_corner(u,v,*dim)
        crease = _ramp(fold,.003,.092)*(1.-.7*_ramp(fold,.14,.64))
        grow(crease*_ramp(texture,.25,.71)*np.sqrt(abs(p.fold_mm)/12.),p.fold_age,5.)
    if p.rim_damage and p.rim_age:
        breach = rim_breach(u,v)*_ramp(texture,.22,.71)
        grow(breach*np.sqrt(p.rim_damage*.01),p.rim_age,5.5)
    breaches = np.zeros_like(grain)
    if p.corrosion:
        edge = np.exp(-np.maximum(0.,edge_mm)/1.9)
        extent = p.corrosion*.01
        sites = _ramp(.72*patches+.28*veins,.82-.49*extent,1.-.42*extent)
        breaches = edge*sites*min(1.,extent*4.)
        if p.edge_age:
            grow(breaches,p.edge_age,7.)
    # Pigment varies at several scales, independently of opacity. Fresh
    # orange flakes and dark pits can coexist on the same mature breach.
    pigment = .48*(_noise(shape,seed,"rust pigment",4.1,ppm)-.5)
    pigment += .27*(veins-.5)+.18*(grain-.5)+.19*(patches-.5)
    stage = .76*mature/np.maximum(oxide,1.e-5)+.46*pits+pigment
    albedo = cv2.applyColorMap(np.rint(255.*_sat(stage)).astype("uint8"),_RUST_BGR)
    return oxide,albedo,pits,breaches


@dataclass(frozen=True)
class Coating:
    displacement: np.ndarray
    colour: np.ndarray
    coverage: np.ndarray
    rough: np.ndarray
    metal: np.ndarray
    slopes: np.ndarray
    seal_wear: np.ndarray | None = None

    def apply(self,source):
        shape = source.shape[:2]
        coverage = _resize(self.coverage,shape)
        # Filter premultiplied layers, so hairline cuts retain their area
        # and a bright edge never leaks across the letter boundary.
        color = source*(1.-coverage[...,None])+_resize(self.colour,shape)
        return color,_resize(self.rough,shape),_resize(self.metal,shape),_resize(self.slopes,shape)


def dent_peeling(dim,p,seed,ppm=3.):
    """Coating failure follows principal curvature of the seeded dent surface."""
    from .plate_mesh import dent_field
    w,h=(round(v*ppm) for v in dim)
    if not getattr(p,'dent_peeling',False) or not p.dent_mm or not p.dent_count:
        return np.zeros((h,w),'f')
    u,v=np.meshgrid((np.arange(w,dtype='f')+.5)/w,(np.arange(h,dtype='f')+.5)/h)
    height=-p.dent_mm*dent_field(u,v,dim,seed,p.dent_count)
    x=cv2.Sobel(height,cv2.CV_32F,1,0,scale=ppm/8.)
    y=cv2.Sobel(height,cv2.CV_32F,0,1,scale=ppm/8.)
    xx=cv2.Sobel(height,cv2.CV_32F,2,0,scale=ppm*ppm/4.)
    yy=cv2.Sobel(height,cv2.CV_32F,0,2,scale=ppm*ppm/4.)
    xy=cv2.Sobel(height,cv2.CV_32F,1,1,scale=ppm*ppm/4.)
    metric=1.+x*x+y*y
    mean=((1.+y*y)*xx-2.*x*y*xy+(1.+x*x)*yy)/(2.*metric**1.5)
    gaussian=(xx*yy-xy*xy)/(metric*metric)
    spread=np.sqrt(np.maximum(0.,mean*mean-gaussian))
    curvature=np.maximum(np.abs(mean+spread),np.abs(mean-spread))
    strain=_ramp(curvature,.018,.095)*_ramp(p.dent_mm,.5,3.)
    patches=_noise((h,w),seed,'dent paint flakes',1.8,ppm)
    return _ramp(strain*(.45+1.1*patches),.32,.82).astype('f')


def _seal_wear(rect, grid, height, ppm, seed, cuts, transfer, dull, impacts, haze, oxide, pits, grain):
    """Share the plate's contacts. Only adhesive strength varies independently.

    The three channels describe missing film, surface haze and a lifted lip.
    Lengths are in millimetres. Elasticity and adhesion are simulation values.
    """
    from .plate_seal import window, coverage
    area,uv=window(height.shape,rect,margin=5.)
    film=coverage(uv,rect,2.)
    edge=film-coverage(uv,rect,1.)
    score=cuts[area]
    # Tangential work on the smooth top film is a fraction of that on paint.
    # Sharp contact pressure is separate: low friction cannot prevent a cut.
    friction=.28
    rub=friction*(.65*dull[area]+.68*transfer[area]+.44*haze[area])
    scuff=_sat(rub+.10*score+.09*impacts[area])
    if not np.any((scuff+np.abs(height[area]))*film):
        return None
    sharp=_ramp(score-cv2.GaussianBlur(score,(0,0),.55*ppm),.02,.27)
    pressure=np.maximum(score*(.73+.27*sharp), .63*impacts[area])
    cut=_ramp(pressure*(.97+.16*edge),.28,.82)*film
    # The adhesive limits lifting to the immediate vicinity of an actual
    # breach. Oxide below the film can weaken this bond but cannot cut it.
    bond=_noise(score.shape,seed,'seal adhesion',1.7,ppm)
    release=.48*(1.-bond)+.20*grain[area]+.22*edge+.08*oxide[area]+.08*pits[area]
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    pull=cv2.dilate(cut,kernel)
    spread=_ramp(pull*(.31+release),.74,1.)
    loss=np.maximum(cut,spread)*film
    lip=cv2.GaussianBlur(cv2.dilate(loss,kernel)-loss,(0,0),.21*ppm)
    lip*=film*(1.-loss)*(.45+.55*release)
    local=height[area]
    bridged=cv2.GaussianBlur(local,(0,0),.62*ppm)
    local+=.73*(bridged-local)*film*(1.-loss)+.09*lip
    # Keep only the material grid after filtering narrow cuts by pixel area.
    channels=np.zeros((*grid,3),'f')
    scratch=np.zeros_like(height)
    for i,layer in enumerate((loss,scuff*film,lip)):
        scratch[area]=layer
        channels[...,i]=_resize(scratch,grid)
    return channels


def build(base, dim, grid, p, seed, *, seal_rect=None):
    from .render import catalog
    from ..training.plate_scene_profile import has_v8_effects, has_v9_damage, RUST_SITES
    rust = has_v9_damage(p) and any(getattr(p,k) and getattr(p,parent)
                                 and (k!="dent_age" or p.dent_count)
                                 for k,(parent,_) in RUST_SITES.items())
    peeling=getattr(p,'dent_peeling',False) and p.dent_mm and p.dent_count
    if not has_v8_effects(p) or not (peeling or rust or p.scratches or p.wear or p.sand_impacts or p.corrosion):
        return None
    ppm = 3.
    w,h = (round(mm*ppm) for mm in dim)
    shape = h,w
    # The generator's separate character masks exclude black border paint.
    masks = base.working_masks if base.working_masks is not None else base.masks
    ink = _resize(np.maximum.reduce(masks).astype('f')/255.,shape)
    y,x = np.ogrid[:h,:w]
    spec = base.reference.get("physical_profile") or catalog()["profiles"][base.reference["category"]]
    radius = float(spec["corner_radius_mm"])
    dx = (np.minimum(x,w-x-1).astype('f')+.5)/ppm
    dy = (np.minimum(y,h-y-1).astype('f')+.5)/ppm
    # Material ends at the rounded blank, not at the image rectangle.
    edge_mm = np.minimum(dx,dy)
    corner = np.hypot(np.maximum(0.,radius-dx),np.maximum(0.,radius-dy))
    edge_mm = np.where(edge_mm<radius,radius-corner,edge_mm)
    if p.rim_mm:
        from ..training.plate_scene_profile import CURRENT
        if p.material_version == CURRENT:
            from .plate_mesh import rim_coverage
            # The pigment on the crown wears through like the printed glyphs.
            ink = np.maximum(ink,rim_coverage(edge_mm,1./ppm))
    inside = _sat(.5+ppm*edge_mm)
    edge = np.exp(-np.maximum(0.,edge_mm)/4.5)
    shoulder = cv2.morphologyEx(ink,cv2.MORPH_GRADIENT,np.ones((9,9),'uint8'))
    raised = _sat(.48*ink+.65*shoulder+.91*edge)
    grain = _noise(shape,seed,"coating grain",.37,ppm)
    zero = np.zeros(shape,'f')
    cuts = transfer = pits = chips = haze = rim = oxide = zero
    if p.scratches:
        cuts,transfer = _tracks(shape,seed,ppm,.01*p.scratches,raised)
    if p.sand_impacts:
        chips,haze,rim = _impacts(shape,seed,ppm,.01*p.sand_impacts,raised)
    # Preserve the impacting grit before adding paint flakes and rust
    # breaches. Those are failures of the substrate, not of the foil.
    impacts=chips
    peel=dent_peeling(dim,p,seed,ppm) if peeling else None
    if peel is not None:chips=np.maximum(chips,peel)
    dull = zero
    if p.wear:
        cloud = _noise(shape,seed,"worn lacquer",18.,ppm)
        rough = _noise(shape,seed,"abraded peaks",2.4,ppm)
        dull = _sat(.01*p.wear*(.14+.46*cloud+.23*rough+.54*raised)*(.44+.78*grain)
                    *(.33+.89*cloud+.47*rough))
    if has_v9_damage(p) and (rust or p.corrosion):
        oxide,albedo,pits,breaches = _rust(p,dim,seed,ppm,cuts,dull,chips,raised,edge_mm,grain,peel)
        chips = np.maximum(chips,breaches)
    elif p.corrosion:
        defects = _sat(np.maximum(cuts,chips)+.26*dull*raised)
        oxide,pits = _oxide(shape,seed,ppm,.01*p.corrosion,defects,edge)
    # First expose the pale film beneath the lacquer. A deeper score
    # reaches metal and picks up dark residue in its trough.
    lacquer = .04+.043*ink
    depth = (.23*cuts+.21*chips+.11*dull*raised+.016*haze+.088*pits)
    primer = ink*_ramp(depth,.016,.072)
    bare = _ramp(depth,lacquer+.018,lacquer+.10)
    metal = bare*(1.-oxide)*(1.-pits)*inside
    grey = _sat(.37*transfer+.48*cuts+.38*dull+.29*haze+.38*rim)
    opacity = np.zeros_like(ink)
    paint = [np.zeros_like(ink) for _ in range(3)]
    def cover(mask,bgr,brightness):
        trans = 1.-mask
        opacity[:] = trans*opacity+mask
        tint = mask*brightness
        for channel,value in zip(paint,bgr):
            cv2.multiply(channel,trans,dst=channel)
            cv2.addWeighted(channel,1.,tint,value,0.,dst=channel)
    cover(grey,(106,111,113),.71+.46*grain)
    cover(primer,(217,224,225),.83+.18*grain)
    cover(bare,(102,108,109),.53+.66*grain)
    if p.corrosion and not has_v9_damage(p):
        cover(oxide,(186,191,191),.73+.54*grain)
        cover(pits,(40,48,54),.65+.72*grain)
    if p.sand_impacts:
        cover(rim*.35,(124,137,139),.66+.48*grain)
    if rust:
        # BGR albedo of an iron-rich deposit, from ochre at the fresh front
        # through reddish brown to dark pits. No additive glow in darkness.
        trans = 1.-oxide
        opacity[:] = trans*opacity+oxide
        tint = oxide*(.87+.20*grain)
        for i,channel in enumerate(paint):
            channel[:] = channel*trans+tint*albedo[...,i]
    rough = _sat(.69+.19*grey+.08*haze+.07*dull+.06*primer+.08*rim)
    rough += (.29+.13*grain-rough)*bare
    rough += (.88+.10*grain-rough)*_sat(oxide+pits)
    fraction = _sat(np.maximum(opacity,grey+.48*dull+.34*haze))
    # Geometry is displaced along the formed sheet. Leave only sub-grid
    # frequencies in the normal map so broad dents are not shaded twice.
    height = ((.029*rim+.066*oxide*(.29+grain)-depth)*inside).astype('f')
    seal_wear=None
    if p.plate_seal and seal_rect is not None:
        seal_wear=_seal_wear(seal_rect,grid,height,ppm,seed,cuts,transfer,dull,impacts,haze,oxide,pits,grain)
    displacement = _resize(height,grid)
    residual = height-_resize(displacement,shape)
    slopes = np.stack([cv2.Sobel(residual,cv2.CV_32F,a,b,scale=c*ppm/8.)
                       for a,b,c in ((1,0,-1.),(0,1,1.))],axis=2)
    fraction *= inside
    return Coating(displacement,cv2.merge([channel*inside for channel in paint]),opacity*inside,
                   np.stack((fraction,rough*fraction),axis=2),metal,slopes,seal_wear)
