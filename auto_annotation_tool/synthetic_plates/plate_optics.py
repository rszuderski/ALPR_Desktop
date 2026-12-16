"""Optics for procedural plates, in plate UV and camera coordinates respectively.

Image buffers are BGR. Coefficient sliders are relative, not measured powers.
The observer and the camera share the same seeded surface and lens operators.
"""
import math
from functools import lru_cache

import cv2
import numpy as np


def base_light(warmth,strength):
    """Relative chromaticity in linear RGB, independent of the local emitters."""
    bias = float(warmth)*2.-1.
    pole = (.32,.65,1.) if bias<0 else (1.,.57,.22)
    tint = tuple(1.-abs(bias)*(1.-channel) for channel in pole)
    # Shift the ambient white point as the fill takes over. A purely
    # additive tint disappears when all three sensor channels clip.
    blend = strength/(.175+.825*strength)
    return tint,blend


def emitters(p, shape, *, include_disabled=False):
    """Same three sources, radii, colours and targets as the light handles."""
    from ..training import dataset_augmentation as d
    from ..training.plate_scene_profile import has_v8_effects
    h, w = shape
    result = []
    for i in (1, 2, 3):
        power = d._active_headlight_strength(p, i)
        if power <= .001 and not include_disabled:
            continue
        sx, sy, tx, ty = d._headlight_default_geometry(i)
        def point(end, x, y, z, scale):
            xy = [getattr(p, d._headlight_field_name(i, end+"_"+k), val)
                  for k, val in zip("xy", (x, y))]
            if not all(0 <= v <= 1 for v in xy):
                xy = x, y
            return d._scene_headlight_point(p, i, end, h, w, default_norm=xy, default_z=z, scale=scale)
        source = point("source", sx, sy, .95, 1.55)
        target = point("target", tx, ty, 0., 1.)
        cone = getattr(p, f"traffic_headlight_{i}_cone")
        radius = getattr(p, f"traffic_headlight_{i}_source_radius")
        warmth = getattr(p,f"traffic_headlight_{i}_warmth",-.1)
        default = .35 if has_v8_effects(p) and warmth<0 else None
        result.append((source, target, d._profile_headlight_rgb(p, i, default), power, cone, radius))
    return result


def _normal(v):
    return v / np.maximum(1e-6, np.sqrt(np.sum(v*v, axis=-1, keepdims=True)))


def _dot(a, b):
    return np.clip(np.sum(a*b, axis=-1), 0., 1.)


def _slope(height):
    return np.stack([cv2.Sobel(height, cv2.CV_32F, dx, dy, scale=-.125)
                     for dx, dy in ((1, 0), (0, 1))], axis=-1)


def surface(source, p, seed, scale, ink, *, damage=None, seal=None, seal_light=None):
    """Build the material once in unbent UV. Height gradients are dimensionless."""
    from .plate_scene import _noise, _blur, _rng
    from ..training.plate_scene_profile import formed_scene
    h, w = source.shape[:2]
    def noise(key, pitch):
        return _noise((h, w), seed, key, pitch, scale)

    # The direction of a scratch and the crystals do not depend on camera pose.
    wear = np.zeros((h, w), np.float32)
    if damage is None and p.wear:
        wear = np.clip((noise("wear", 8)-.56)*3, 0, 1)*(.01*p.wear)
    if damage is None and p.scratches:
        marks = np.zeros_like(wear)
        rng = _rng(seed, "scratches")
        for _ in range(round(1.3*p.scratches)):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            dx, dy = rng.uniform(-15, 15)*scale, rng.uniform(-6, 6)*scale
            cv2.line(marks, (int(x), int(y)), (int(x+dx), int(y+dy)),
                     float(rng.uniform(.25, .95)), max(1, scale//2))
        wear = np.maximum(wear, _blur(marks, .23*scale))

    color = source.astype(np.float32)
    if damage is not None:
        color, finish, metal, grooves = damage.apply(color)
    elif p.scratches or p.wear:
        color += (np.float32([143, 150, 153])-color)*(.72*wear[..., None])
    gloss = p.gloss*.01
    if formed_scene(p):
        rough_dry = .71-.56*(gloss*(1.-ink)+.01*p.ink_gloss*ink)
    else:
        rough_dry = .59-.28*gloss
    if damage is not None:
        rough_dry = rough_dry*(1.-finish[...,0])+finish[...,1]
    if seal is not None:
        from .plate_seal import paint
        if damage is None:
            metal = np.zeros_like(wear)
        else:
            # damage.apply may have returned the original cached metal map.
            metal = metal.copy()
        seal_area, foil = paint(color,rough_dry,metal,seal,
                                damage.seal_wear if damage is not None else None,seal_light)
    wet = p.wet_plate*.01
    # Water seals micro-pits and darkens the diffuse substrate. Ice has its
    # own top interface. Frost is an optically thick, rough scattering layer.
    height = -wear*.15
    if wet:
        height += wet*.25*noise("water", 3) if formed_scene(p) else wet*(.25*noise("water", 3)+.09*ink*p.dark_relief_strength)
        color *= 1.-.092*wet
    refracted = np.zeros_like(wear)
    ice = np.zeros_like(wear)
    attenuation = np.zeros_like(wear)
    if p.plate_ice:
        amount = p.plate_ice*.01
        ice = np.clip((noise("plate ice", 18)*.77+noise("plate flow", 4)*.23-1.+amount)*4., 0, 1)
        thickness = _blur(ice*(.5+noise("plate thickness", 7))*scale*2., scale*.46)
        height += thickness*(.36/scale)
        slope = _slope(thickness)
        # Snell, air to ice, small displacement to the underlying plate.
        shift = slope*((1.-1./1.31)*thickness)[..., None]
        y, x = np.indices((h, w), np.float32)
        warped = cv2.remap(color, x-shift[..., 0], y-shift[..., 1], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        bubbles = noise("plate air", 1.3)*(.32*amount)
        color += (warped+(227.-warped)*bubbles[..., None]-color)*ice[..., None]
        refracted[(ice > 0) & (np.sum(shift**2, axis=2) > 0)] = 1.
        attenuation = bubbles*ice
    frost = np.zeros_like(wear)
    if p.plate_frost:
        grains = noise("plate grains", .8)
        branches = np.abs(noise("plate branches", 6)-.5)
        coverage = np.clip((noise("plate frost", 19)+.13*grains-.36*branches-1.+.01*p.plate_frost)*4, 0, 1)
        frost = coverage*(.22+.73*grains)
        height += .36*frost
        diffuse = _blur(color, 1.05*scale)
        color += (diffuse+(249.-diffuse)*(.55+.35*grains[..., None])-color)*frost[..., None]
        attenuation += (1.-attenuation)*frost
    film = wet+(1.-wet)*ice
    # Keep the enamel and the printed lacquer independent. A continuous
    # water film, frost or deposited soil overrides the buried interface.
    rough = rough_dry*(1.-film)+(.17+.14*ice)*film
    rough += (.91-rough)*frost+.12*wear
    # Encode tangent perturbation and roughness for the existing GL mesh.
    slopes = _slope(height*scale)
    field = np.dstack((slopes[..., 0], -slopes[..., 1], np.clip(rough, .14, 1.)))
    if damage is not None or seal is not None:
        dry = (1.-frost)*(1.-film)
        if damage is not None:
            field[...,:2] += grooves*dry[...,None]
        if seal is not None:
            # Through clear water the underlying foil still returns light.
            dry[seal_area] += .66*foil*film[seal_area]*(1.-frost[seal_area])
        field = np.dstack((field,metal*dry))
    return np.clip(color, 0, 255).astype('uint8'), field, attenuation, refracted


def shade(rgb, normal, position, eye, rough, lights, ambient, gloss, coat, *, direct=True):
    """GGX normal distribution, Smith masking, Schlick dielectric reflection.

    Coordinates here are in plate widths with +Y up, independent of image size.
    Integrate a finite source approximately by widening its specular lobe.
    """
    base = np.square(rgb*(1./255))
    view = _normal(eye)
    nv = np.maximum(.001, _dot(normal, view))
    sky = _normal(np.float32([.32, .41, 1.]))
    level = np.clip(1.+.55*(_dot(normal, sky)-sky[2]), .34, 1.2)
    result = base*level[..., None]
    f0 = .021 if coat else .04
    strength = max(.08, gloss, coat)
    sources = [(sky, None, (1., .98, .93), .42+.5*ambient, 1., .16), *lights]
    for src, dst, tint, energy, cone, radius in sources:
        if energy <= .001:
            continue
        if dst is None:
            direction, irradiance = src, energy
        else:
            delta = np.asarray(src, 'f')-position
            direction = _normal(delta)
            axis = _normal(np.asarray(src, 'f')-np.asarray(dst, 'f'))
            offset = position-np.asarray(dst, 'f')
            lateral = offset-np.sum(offset*axis, axis=-1, keepdims=True)*axis
            width = max(.012, cone+radius*.25)
            beam = np.exp(-np.sum(lateral*lateral, axis=-1)/(width*width))*_dot(direction, axis)
            irradiance = energy*beam/np.maximum(.3, np.sum(delta*delta, axis=-1)+radius*radius)
        half = _normal(direction+view)
        nl, nh, vh = _dot(normal, direction), _dot(normal, half), _dot(view, half)
        a2 = np.maximum(.0005, rough**4+radius**2*.28)
        dist = a2 / (np.pi*(nh*nh*(a2-1.)+1.)**2)
        vis = .5/np.maximum(.0001, nl*np.sqrt(a2+(1.-a2)*nv*nv)+nv*np.sqrt(a2+(1.-a2)*nl*nl))
        f = f0+(1.-f0)*(1.-vh)**5
        specular = np.minimum(4., dist*vis*f*nl)*strength
        energy_rgb = np.asarray(tint, 'f')
        if dst is not None and direct:
            result += base*((1.-f)*nl*irradiance*.54)[..., None]*energy_rgb
        result += (irradiance*specular)[..., None]*energy_rgb
    return np.sqrt(np.maximum(0., result))*255.


def _beads(shape, p, seed, scale):
    """Thin plano-convex beads. Trace sensor rays backwards, anchored to glass."""
    from .plate_scene import _rng
    from ..training.plate_scene_profile import formed_scene, has_v8_effects
    if has_v8_effects(p):
        from .glass_water import lenses
        return lenses(shape,.01*p.camera_drops,seed)
    h, w = shape
    rng = _rng(seed, "lens")
    mask = np.zeros((h, w), np.float32)
    dx, dy = np.zeros_like(mask), np.zeros_like(mask)
    normal = np.zeros((h,w,3), np.float32)
    # Work in the small support of each bead. Larger drops displace smaller
    # ones where their projected footprints touch, without averaging normals.
    glass = formed_scene(p)
    for _ in range(round(1+p.camera_drops*(2.15 if glass else 1.35))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        if glass:
            a = (.62+2.55*rng.random()**2)*scale
            b = a*rng.uniform(.92,1.93)
        else:
            a = rng.uniform(1.6, 7.8)*scale
            b = a*rng.uniform(.86, 1.35)
        box = np.s_[max(0, int(cy-b)):min(h, math.ceil(cy+b)), max(0, int(cx-a)):min(w, math.ceil(cx+a))]
        yy, xx = np.indices(mask[box].shape, np.float32)
        x, y = (xx+box[1].start-cx)/a, (yy+box[0].start-cy)/b
        if glass:
            # Contact-line pinning and gravity break the circular silhouette.
            x = x*(1.15-.27*y)+.12*np.sin(4.*y+cx)
            y = y*(1.08+.08*np.cos(5.*x+cy))
        r2 = x*x+y*y
        edge = np.clip((1.-r2)*(1.55 if glass else a*.85), 0, 1)
        hit = (edge > 0) & (edge >= mask[box])
        if not hit.any():
            continue
        z = np.sqrt(np.maximum(.001, 1.-(.37 if glass else .88)*r2))
        # sin(theta_t)=sin(theta_i)/n. The outgoing direction turns inward,
        # towards the optical axis of this droplet. Finite support avoids seams.
        cos_t = np.sqrt(np.maximum(0., 1.-(1.-z*z)/(1.333**2)))
        deflection = (cos_t-z/1.333)/np.maximum(.22, (1.-z*z)/1.333+z*cos_t)
        factor = (-1.48 if glass else -1.86)*deflection
        dx[box][hit] = (factor*x*a)[hit]
        dy[box][hit] = (factor*y*b)[hit]
        slope = .608 if glass else .938
        normal[box][hit] = cv2.merge((slope*x, -slope*y, z))[hit]
        mask[box][hit] = edge[hit]
    y, x = np.indices((h, w), np.float32)
    maps = cv2.convertMaps(x+dx, y+dy, cv2.CV_16SC2)
    hit = mask > 0
    return maps, mask, normal, hit, (dx != 0) | (dy != 0)


def _glints(normal, hit, lights, profile):
    from ..training.plate_scene_profile import formed_scene, has_v8_effects
    n = normal[hit]
    glow = 156.*(.0204+.9796*(1.-n[:,2])**5)
    sources = [(np.float32([.34, .48, .81]), np.ones(3,'f'), .32)]
    current = has_v8_effects(profile)
    if current:
        tint,mix = base_light(profile.night_light_warmth,profile.night_light_strength)
        sky = (1.-profile.night_strength)**2*.27+.15*profile.night_light_strength
        sources = [(sources[0][0],1.-mix+mix*np.float32(tint[::-1]),sky)]
        glow *= sky
    for src, dst, rgb, power, _, _ in lights:
        if power > .001:
            sources.append((_normal(np.asarray(src,'f')-np.asarray(dst,'f')), np.asarray(rgb[::-1],'f'), power))
    result = np.zeros_like(normal)
    sparkle = np.zeros_like(n)
    for direction, tint, power in sources:
        half = _normal(direction+np.float32([0, 0, 1]))
        nh = _dot(n, half)
        sparkle += (nh**68*power)[:,None]*tint
    if current:
        # A smooth film should stay transparent even under a bright lamp.
        # The curved shoulders pick up the strongest directional glints.
        weight = (.11+.89*np.clip((1.-n[:,2])*32.,0.,1.))[:,None]
        result[hit] = (1.-np.exp(-sparkle*1.7))*weight*84.+glow[:,None]
    else:
        result[hit] = sparkle*265+glow[:,None]
    if formed_scene(profile) and not current:
        result *= .24
    return result


def drops(color, p, seed, scale, lights):
    maps, mask, normal, hit, offset = _beads(color.shape[:2], p, seed, scale)
    through = cv2.remap(color, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    from ..training.plate_scene_profile import has_v8_effects
    if has_v8_effects(p):
        from .glass_water import focus
        through = focus(through,normal,scale)
    glint = _glints(normal, hit, lights, p)
    return color + (through*.93+glint-color)*mask[..., None], mask, offset


def preview_drops(image, p, seed, scale, lights, cache):
    """Keep a single glass layer per observer. Navigation changes only its rays."""
    key = image.shape[:2], seed, scale, p.camera_drops,p.scene_version
    if cache.get("key") != key:
        cache.clear()
        maps, mask, normal, hit, _ = _beads(image.shape[:2], p, seed, scale)
        cache.update(key=key, maps=maps, mask=mask, inverse=1.-mask, normal=normal, hit=hit)
    direction = (p.night_strength,p.night_light_strength,p.night_light_warmth,
                 tuple((tuple(np.asarray(src)-dst), tuple(rgb), power)
                       for src,dst,rgb,power,_,_ in lights if power > .001))
    if cache.get("direction") != direction:
        glint = _glints(cache["normal"], cache["hit"], lights, p)
        cache.update(direction=direction, glint=cv2.convertScaleAbs(glint))
    through = cv2.remap(image, *cache["maps"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    from ..training.plate_scene_profile import has_v8_effects
    if has_v8_effects(p):
        from .glass_water import focus
        through = focus(through,cache["normal"],scale)
    gleam = cv2.addWeighted(through, .93, cache["glint"], 1., 0)
    return cv2.blendLinear(image, gleam, cache["inverse"], cache["mask"])


@lru_cache(maxsize=24)
def _aperture(r, star):
    """Six-blade pupil, direct (defocus) or squared Fourier magnitude (diffraction)."""
    if star:
        # Over-sample the six straight edges to resolve their diffraction arms.
        n = r*2+1
        radius = max(3., r*.43)
    else:
        n, radius = r*2+1, float(r)
    a = np.arange(6)*math.pi/3.+.15
    corners = np.rint(np.column_stack((np.cos(a), np.sin(a)))*radius+r).astype('i')
    mask = cv2.fillConvexPoly(np.zeros((n, n), np.float32), corners, 1.)
    if star:
        mask = np.fft.fftshift(np.abs(np.fft.fft2(mask))**2).astype('f')
        mask[r-1:r+2, r-1:r+2] = 0.
    return mask/max(1e-8, float(mask.sum()))


def _highlights(image, lights, scale):
    """Locate a reflected hotspot close to each projected lamp target.

    Diffuse white alone must not emit a flare. In the absence of an explicit
    lamp, only isolated clipped highlights against darker surroundings qualify.
    """
    h, w = image.shape[:2]
    lum = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    side = max(3, round(7*scale)) | 1
    local = cv2.subtract(lum, cv2.blur(lum, (side, side)))
    sources = []
    for _, dst, rgb, energy, cone, radius in lights:
        if energy <= .001:
            continue
        tx, ty = (.5+dst[0])*w, h*.5-dst[1]*w
        area = max(4., min(.23, .11*cone+.34*radius)*w)
        x0, y0 = max(0, int(tx-area)), max(0, int(ty-area))
        x1, y1 = min(w, int(tx+area)+1), min(h, int(ty+area)+1)
        if x1 <= x0 or y1 <= y0:
            continue
        luma = lum[y0:y1,x0:x1].astype('f')
        yy, xx = np.ogrid[y0:y1,x0:x1]
        weight = np.maximum(0., 1.-((xx-tx)**2+(yy-ty)**2)/(area*area))
        response = (luma/255.)**3*weight*(.58+local[y0:y1,x0:x1]/190.)
        y, x = np.unravel_index(response.argmax(), response.shape)
        amplitude = min(1.5, 1.65*energy*response[y,x])
        if amplitude > .002:
            sources.append((int(x+x0), int(y+y0), amplitude*np.float32(rgb[::-1])))
    if not sources:
        # Reject diffuse white lettering, the EU stars and the bright border.
        # A clipped isolated point has a dark annulus even at small radii.
        score = cv2.bitwise_and(local, cv2.compare(lum, 235, cv2.CMP_GE))
        _, peak, _, (x,y) = cv2.minMaxLoc(score)
        if peak > 155:
            r = side
            top, left = max(0,y-r), max(0,x-r)
            halo = lum[top:y+r+1, left:x+r+1]
            row, col = np.ogrid[top:top+halo.shape[0], left:left+halo.shape[1]]
            ring = halo[(row-y)**2+(col-x)**2 > (r*.55)**2]
            if ring.size and np.percentile(ring,90) < 140:
                sources.append((x, y, image[y,x].astype('f')*(peak/65025.)))
    return sources


@lru_cache(maxsize=24)
def _diffraction(radius):
    # Fourier transform of the iris. Sample the far field logarithmically
    # in intensity to retain the weak diffraction arms of saturated sources.
    psf = _aperture(192, True)
    y, x = (np.indices((radius*2+1, radius*2+1), 'f')-radius)/radius
    diffraction = np.zeros_like(y)
    for wavelength in (.83, .91, 1., 1.09, 1.17):
        diffraction += cv2.remap(psf,192+x*(89/wavelength),192+y*(89/wavelength),cv2.INTER_LINEAR)
    intensity = np.log1p(3600.*diffraction)
    intensity *= np.maximum(0.,1.-np.hypot(x,y))
    return intensity/intensity.max()


def disperse(image, strength):
    """Shared lateral dispersion; the green reference channel stays fixed."""
    h, w = image.shape[:2]
    colors=[]
    for plane, dispersion in zip(cv2.split(image),(1.,0.,-.84)):
        if not dispersion:
            colors.append(plane)
            continue
        mag=1.+.00012*strength*dispersion
        transform=np.float32([[mag,0,(1.-mag)*(w-1)*.5],[0,mag,(1.-mag)*(h-1)*.5]])
        colors.append(cv2.warpAffine(plane,transform,(w,h),borderMode=cv2.BORDER_REPLICATE))
    return cv2.merge(colors)


def lens(image, p, lights, scale, *, image_sources=(), disperse_lights=False):
    """Screen-space approximation of a coated lens, pupil and lit atmosphere."""
    h, w = image.shape[:2]
    if p.prism and not disperse_lights:
        image=disperse(image,p.prism)
    if not any((p.lens_flare, p.interference, p.bokeh, p.starburst, p.crepuscular)):
        return disperse(image,p.prism) if p.prism and disperse_lights else image

    scale = max(.5, min(float(scale), w/150.))
    spots = _highlights(image, lights, scale)
    for x,y,power in image_sources:
        if all((x-u)**2+(y-v)**2>=(6*scale)**2 for u,v,_ in spots):
            spots.append((x,y,power))
    if not spots:
        return disperse(image,p.prism) if p.prism and disperse_lights else image

    # Integrate scattered radiance on a bounded field. Keep the unscattered
    # image and all silhouettes at full resolution, even at high magnification.
    k = min(1., 384./w, 192./h)
    ww, hh = max(2, round(w*k)), max(2, round(h*k))
    cx, cy = (ww-1)*.5, (hh-1)*.5
    scale *= k
    energy = np.zeros((hh, ww, 3), 'f')

    def spot(x, y, power, kernel):
        height, width = kernel.shape[:2]
        x, y = round(x)-width//2, round(y)-height//2
        left, top = max(x,0), max(y,0)
        right, bottom = min(x+width,ww), min(y+height,hh)
        if left < right and top < bottom:
            patch = kernel[top-y:bottom-y, left-x:right-x]
            energy[top:bottom,left:right] += power*(patch[...,None] if patch.ndim==2 else patch)

    if p.crepuscular:
        # Visibility integrated back towards each bright source. The image
        # supplies the occluders, not fabricated depth beyond their edges.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        visible = cv2.resize(gray,(ww,hh),interpolation=cv2.INTER_AREA).astype('f')/255.
        yy, xx = np.indices((hh,ww),'f')
    for sx, sy, power in spots:
        x, y = (sx+.5)*ww/w-.5, (sy+.5)*hh/h-.5
        if p.starburst:
            radius = max(14, round(56*scale))
            spot(x, y, power*(.024*p.starburst), _diffraction(radius))
        if p.bokeh:
            r = max(2, round((2.+.095*p.bokeh)*scale))
            pupil = _aperture(r, False)
            # Defocus spreads point flux over the six-blade pupil.
            disk = cv2.GaussianBlur(pupil, (0,0), max(.35,.07*r))
            spot(x,y, power*(.0032*p.bokeh)/pupil.max(), disk)
        if p.lens_flare or p.interference:
            if p.lens_flare:
                r = max(4, round(32*scale))
                v, u = np.indices((r*2+1, r*2+1),'f')-r
                distance = np.hypot(u,v)
                spot(x,y,power*(.01*p.lens_flare),np.exp(-.18*distance/scale)*np.maximum(0.,1.-distance/r))
            for factor, weight, radius in ((-.62,.32,13), (-.22,.42,6), (.37,.23,18)):
                r = max(3, round(radius*scale))
                v, u = (np.indices((r*2+1, r*2+1),'f')-r)/r
                r2 = u*u+v*v
                edge = np.clip((1.-r2)*9., 0, 1)
                halo = edge*(.24+.76*np.exp(-((r2-.8)*7.)**2))
                ghost = (.01*p.lens_flare)*halo[...,None]
                if p.interference:
                    # Round trip in a nominal dielectric coating, sampled at
                    # 460, 540 and 620 nm. This is not a camera calibration.
                    cos_t = np.sqrt(1.-r2/(1.+r2)/1.38**2)
                    phase = (4*math.pi*1.38*720.)*cos_t[...,None]/np.float32([460,540,620])
                    ghost = ghost+(.01*p.interference)*edge[...,None]*(.5+.5*np.cos(phase))
                spot(cx+(x-cx)*factor,cy+(y-cy)*factor,power*weight,ghost)
        if p.crepuscular:
            rays = np.zeros_like(visible)
            for i in range(1,17):
                t = i/17.
                rays += cv2.remap(visible, xx+(x-xx)*t, yy+(y-yy)*t,
                                  cv2.INTER_LINEAR)*(1.-.6*t)
            radius = np.hypot(xx-x, yy-y)/max(1., scale)
            field = np.maximum(0., rays/11.-.13)**2*np.exp(-.022*radius)
            energy += field[...,None]*power*(.0035*p.crepuscular)
    # Combine in approximate linear light. Convert only once to the sensor.
    if (ww,hh) != (w,h):
        energy = cv2.resize(energy,(w,h),interpolation=cv2.INTER_LINEAR)
    result=cv2.convertScaleAbs(cv2.sqrt(cv2.add(cv2.multiply(image,image,dtype=cv2.CV_32F),energy*65025.)))
    return disperse(result,p.prism) if p.prism and disperse_lights else result
