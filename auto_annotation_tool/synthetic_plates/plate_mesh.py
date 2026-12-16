"""Indexed, millimetre-space plate and contact geometry.

Coordinates are local to the physical plate. +X right, +Y down and +Z towards
the camera. Texture coordinates always refer to the unbent rectified material.
"""
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np


@lru_cache(maxsize=12)
def triangles(rows, cols):
    a = np.arange(rows*cols, dtype=np.int32).reshape(rows,cols)[:-1,:-1].ravel()
    ids = np.stack((a,a+1,a+cols,a+1,a+cols+1,a+cols),axis=1).reshape(-1,3)
    ids.setflags(write=False)
    return ids


def _arc(axis, span, sag):
    # Parameterized by arc length. Solve for the half-angle that gives
    # the specified central deflection without changing the developed length.
    if abs(sag)<1e-5*span:
        return axis, sag*(1.-(2.*axis/span)**2)
    theta = 4*abs(sag)/span
    for _ in range(5):
        theta = 2*abs(sag)/span * theta**2/(1.-np.cos(theta))
    radius = span/(2*theta)
    return radius*np.sin(axis/radius), np.sign(sag)*radius*(np.cos(axis/radius)-np.cos(theta))


def _normalize(vectors):
    return vectors/np.maximum(np.linalg.norm(vectors,axis=-1,keepdims=True),1e-9)


def _axis(n, length, *, pressed=False):
    edges = (np.arange(.25,10.25,.25) if pressed else
             np.array([.5,1,1.5,2,2.5,3,4,5,6,8,10,12],float))/length
    coords = np.unique(np.round(np.r_[np.linspace(0,1,n+1),edges,1-edges],7))
    return coords[np.r_[True, np.diff(coords)>.0001]]


def strap_centers(p, height, width, v):
    if p.strap_count == 0:
        return []
    x = p.strap_x*.01*width
    if p.strap_count==2:
        # Keep the second band on the opposite half, separated even at 50%.
        center = width*.5
        x = min(x,center-16) if x<=center else max(x,center+16)
    slope = (v-.5)*height*np.tan(np.deg2rad(p.strap_angle))
    return [x+slope] if p.strap_count==1 else [x+slope,width-x+slope]


@dataclass(frozen=True)
class Mesh:
    uv: np.ndarray
    positions: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    rim_height: np.ndarray | None = None

    def project(self, dimensions, distance=3.5, *, check_faces=False):
        width,height = dimensions
        x,y,z = self.positions.transpose(2,0,1)
        # Finite distance, slightly off-axis. The reference plane is rectified.
        def project_at(depth):
            s = 1./(1.-depth/(distance*width))
            return np.stack((.5+(x+.10*depth)*s/width,.5+(y-.08*depth)*s/height,depth),axis=-1)
        points = project_at(z)
        if check_faces:
            # At close range the far flank of the pressed rim can face away
            # from the camera. Validate the entire underlying sheet (including
            # bends, dents and glyphs), then depth-test the actual flanks.
            sheet = points if self.rim_height is None else project_at(z-self.rim_height)
            a,b,c = sheet.reshape(-1,3)[self.faces].transpose(1,0,2)
            ab,ac = b-a,c-a
            if (not np.isfinite(points).all() or not np.isfinite(sheet).all()
                    or np.any(ab[:,0]*ac[:,1]<=ab[:,1]*ac[:,0])):
                raise ValueError("Odwrócony trójkąt powierzchni. Zmniejsz ugięcie.")
        return points

    def at(self,u,v,*,with_rim=False):
        """Piecewise barycentric interpolation on the very same indexed faces."""
        xs,ys = self.uv[0,:,0], self.uv[:,0,1]
        i = np.clip(np.searchsorted(xs,u)-1,0,len(xs)-2)
        j = np.clip(np.searchsorted(ys,v)-1,0,len(ys)-2)
        a = (u-xs[i])/(xs[i+1]-xs[i])
        b = (v-ys[j])/(ys[j+1]-ys[j])
        switch = a+b>1
        face = 2*(j*(len(xs)-1)+i)+switch.astype(int)
        weights = np.stack((np.where(switch,1-b,1-a-b),np.where(switch,a+b-1,a),
                            np.where(switch,1-a,b)),axis=-1)
        ids = self.faces[face]
        xyz = (self.positions.reshape(-1,3)[ids]*weights[...,None]).sum(axis=-2)
        if not with_rim:
            return xyz
        rim = None if self.rim_height is None else (self.rim_height.ravel()[ids]*weights).sum(axis=-1)
        return xyz,rim

    def raster(self, dimensions, shape, *, check_faces=False, projected=None, distance=3.5):
        """Rasterize in small tiles of faces. Resolve the closest fragment per pixel."""
        h,w = shape
        proj = (self.project(dimensions,distance,check_faces=check_faces)
                if projected is None else projected.copy()).reshape(-1,3)
        proj[:,:2] = proj[:,:2]*[w,h]-.5
        uv = self.uv.reshape(-1,2)
        ns = self.normals.reshape(-1,3)
        depth = np.full(h*w,-np.inf,np.float32)
        st = np.zeros((h*w,2),np.float32)
        normals = np.zeros((h*w,3),np.float32)
        normals[:,2]=1.
        for start in range(0,len(self.faces),512):
            group = self.faces[start:start+512]
            p = proj[group]
            aa,bb,cc = p[:,0],p[:,1],p[:,2]
            ba,ca = bb-aa,cc-aa
            det = ba[:,0]*ca[:,1]-ba[:,1]*ca[:,0]
            if projected is not None and check_faces and (not np.isfinite(p).all() or np.any(det<=0)):
                raise ValueError("Odwrócony trójkąt powierzchni. Zmniejsz ugięcie.")
            lo = np.maximum(0,np.ceil(p[:,:,:2].min(axis=1))).astype(np.int32)
            hi = np.minimum([w-1,h-1],np.floor(p[:,:,:2].max(axis=1))).astype(np.int32)
            sizes = np.maximum(hi-lo+1,0)
            counts = sizes[:,0]*sizes[:,1]
            counts[abs(det)<1e-10]=0
            ends = np.cumsum(counts)
            # Bound temporary barycentric arrays even for HQ and narrow straps.
            for offset in range(0,int(ends[-1]),32768):
                index = np.arange(offset,min(offset+32768,int(ends[-1])))
                f = np.searchsorted(ends,index,side="right")
                local = index-(ends-counts)[f]
                x = lo[f,0]+local%sizes[f,0]
                y = lo[f,1]+local//sizes[f,0]
                rx,ry = x-aa[f,0],y-aa[f,1]
                l = (rx*ca[f,1]-ry*ca[f,0])/det[f]
                m = (ba[f,0]*ry-ba[f,1]*rx)/det[f]
                hit = (l>=-1e-7)&(m>=-1e-7)&(l+m<=1.0000001)
                f,l,m = f[hit],l[hit],m[hit]
                idx = (y[hit]*w+x[hit]).astype(np.int32)
                z = (aa[f,2]+l*ba[f,2]+m*ca[f,2]).astype(np.float32)
                np.maximum.at(depth,idx,z)
                visible = depth[idx]==z
                idx = idx[visible]
                ids = group[f[visible]]
                weights = np.column_stack((1-l-m,l,m))[visible]
                st[idx] = np.einsum("ni,nij->nj",weights,uv[ids])
                normals[idx] = np.einsum("ni,nij->nj",weights,ns[ids])
        return st.reshape(h,w,2), depth.reshape(h,w), _normalize(normals.reshape(h,w,3))


_SHAPE_KEYS = ("bend_mm", "vertical_mm", "asymmetry", "rim_mm", "rim_damage", "fold_mm",
               "dent_mm", "dent_count", "ripple_mm", "strap_count", "strap_x", "strap_angle", "pressure_mm", "strap_width")


def rim_breach(u,v):
    return np.exp(-((u-.22)/.064)**2-(v/.09)**2)


# Polish blank, annex 12 figures 1–2. The 7 mm dimension covers both
# shoulders and the 4 mm painted crown; it is not the centre of a line.
RIM_SPAN = 7.
RIM_INK = 4.
RIM_SHOULDER = (RIM_SPAN-RIM_INK)/2.
CORNER_RADIUS = 10.


def edge_distance(u,v,dimensions,radius=CORNER_RADIUS):
    """Signed mm from the rounded outer contour, positive inside the blank."""
    dx = np.minimum(u,1.-u)*dimensions[0]
    dy = np.minimum(v,1.-v)*dimensions[1]
    edge = np.minimum(dx,dy)
    return np.where(edge<radius,radius-np.hypot(np.maximum(0.,radius-dx),
                                               np.maximum(0.,radius-dy)),edge)


def _rim_height(edge, height):
    # Constant-width flat land. The sloping flanks have short die radii
    # at both transitions, without a second ridge at a mitred corner.
    t = np.clip(np.minimum(edge,RIM_SPAN-edge)/RIM_SHOULDER,0.,1.)
    r = .2
    toe = np.minimum(t,1.-t)
    rise = np.where(toe<r,toe**2/(2*r),toe-r*.5)/(1.-r)
    return height*np.where(t<=.5,rise,1.-rise)


def rim_coverage(edge,pitch):
    """Fraction of a material pixel covered by the ink on the flat crown."""
    return np.clip(.5+(np.minimum(edge,RIM_SPAN-edge)-RIM_SHOULDER)/pitch,0.,1.)


def folded_corner(u,v,width,height):
    return np.maximum(0.,1.-((1.-u)*width+v*height)/42.)**2


@lru_cache(maxsize=12)
def dent_sites(dimensions, seed):
    """A stable sequence of spaced impacts, in mm. Depth never moves a centre."""
    from .plate_scene import _rng
    from ..training.plate_scene_profile import DENT_COUNT
    rng = _rng(seed,"sheet dents")
    width,height = dimensions
    span = min(39.,.163*np.sqrt(width*height))
    margin = .65*span
    spacing = .84*np.sqrt(width*height/DENT_COUNT.maximum)
    sites = []
    for _ in range(int(DENT_COUNT.maximum)):
        x,y = rng.uniform(margin, (width-margin,height-margin), (96,2)).T
        if sites:
            nearest = np.minimum.reduce([(x-u)**2+(y-v)**2 for u,v,*_ in sites])
            # Accept the first well separated site. Always choosing the
            # farthest would systematically put the next dents in corners.
            i = np.argmax(np.minimum(nearest,spacing**2))
        else:
            i = 0
        theta = rng.uniform(0.,np.pi)
        sites.append((x[i],y[i],span*rng.uniform(.85,1.12),span*rng.uniform(.59,.84),
                      np.cos(theta),np.sin(theta)))
    return tuple(sites)


def dent_field(u,v,dimensions,seed,count):
    """Compact elliptical bowls. Overlapping shoulders cannot add extra depth."""
    width,height = dimensions
    x,y = u[0]*width,v[:,0]*height
    field = np.zeros_like(u)
    for cx,cy,a,b,c,s in dent_sites(dimensions,seed)[:count]:
        i,j = np.searchsorted(x,[cx-a,cx+a])
        k,l = np.searchsorted(y,[cy-a,cy+a])
        dx,dy = x[None,i:j]-cx,y[k:l,None]-cy
        r2 = ((dx*c+dy*s)/a)**2+((dy*c-dx*s)/b)**2
        patch = field[k:l,i:j]
        np.maximum(patch,np.maximum(0.,1.-r2)**3,out=patch)
    return field


@lru_cache(maxsize=3)
def sheet_skylight(dimensions, shape, seed, count, depth, rim, damage):
    """Relative change in diffuse skylight on the pressed metal, in sheet UV."""
    h,w = shape
    px,py = w/dimensions[0],h/dimensions[1]
    u,v = np.meshgrid((np.arange(w,dtype='f')+.5)/w,(np.arange(h,dtype='f')+.5)/h)
    z = -depth*dent_field(u,v,dimensions,seed,count) if count and depth else np.zeros(shape,'f')
    if rim:
        z += _rim_height(edge_distance(u,v,dimensions),rim)*(1.-damage*.01*rim_breach(u,v))
    # +Y points down the sheet. For a broad sky above and to the left,
    # the upper inside wall faces away from the sky, the lower one towards it.
    dx = cv2.Sobel(z,cv2.CV_32F,1,0,scale=px/8.)
    dy = cv2.Sobel(z,cv2.CV_32F,0,1,scale=py/8.)
    cosine = (1.+.50*dx+1.65*dy)/np.sqrt(1.+dx*dx+dy*dy)

    # Estimate the portion of the hemisphere hidden by the shoulders.
    # Integrate sin²(horizon elevation) around the bowl, with distances in mm.
    # The direct lamp rays already use the full metal and deposit geometry.
    blocked = np.zeros_like(z)
    if depth and count:
        span = min(39.,.163*np.sqrt(np.prod(dimensions)))
        pad = int(np.ceil(span*max(px,py)))
        padded = np.pad(z,pad,mode='edge')
        for angle in np.arange(8)*np.pi/4:
            horizon = np.zeros_like(z)
            for step in (.24,.48,.72,1.):
                x = round(np.cos(angle)*span*step*px)
                y = round(np.sin(angle)*span*step*py)
                obstacle = padded[pad+y:pad+y+h,pad+x:pad+x+w]
                np.maximum(horizon,(obstacle-z)*float(1./np.hypot(x/px,y/py)),out=horizon)
            blocked += horizon**2/(1.+horizon**2)
    gain = (.36+.64*np.maximum(0.,cosine))*(1.-blocked/8.)
    delta = np.where(z!=0.,gain-1.,0.).astype('f')
    delta.setflags(write=False)
    return delta


def dent_seed(p,seed):
    from ..training.plate_scene_profile import has_v9_damage
    return seed if p.dent_mm and p.dent_count and has_v9_damage(p) else None


def plate_mesh(dimensions, p, resolution=64, *, seed=0):
    # This cache is strictly for the untextured shape. No image, random
    # draw, projected mask, GL resource or evaluation can leak across jobs.
    parameters = tuple(getattr(p, key) for key in _SHAPE_KEYS)
    return _shape(p.material_version, tuple(dimensions), parameters, resolution, dent_seed(p,seed))


@lru_cache(maxsize=3)
def _shape(version, dimensions, parameters, resolution, seed):
    from ..training.plate_scene_profile import CURRENT
    p = SimpleNamespace(**dict(zip(_SHAPE_KEYS, parameters)))
    width,height = dimensions
    pressed = version==CURRENT and p.rim_mm>0.
    if seed is not None:
        # Sample the bottom of every bowl exactly, even on the smallest format.
        resolution = max(resolution,round(width/2.5))
        def axis(n,span,coordinate):
            centres = [site[coordinate]/span for site in dent_sites(dimensions,seed)[:p.dent_count]]
            original = _axis(n,span,pressed=pressed)
            for value in centres:
                original = original[np.abs(original-value)>.0001]
            return np.unique(np.r_[original,centres])
        u,v = np.meshgrid(axis(resolution,width,0),axis(round(height/width*resolution),height,1))
    else:
        u,v = np.meshgrid(_axis(resolution,width,pressed=pressed),
                          _axis(max(16,round(height/width*resolution)),height,pressed=pressed))
    x0,y0 = (u-.5)*width,(v-.5)*height
    x,z = _arc(x0,width,p.bend_mm)
    y,zy = _arc(y0,height,p.vertical_mm)
    z = z*(1.+p.asymmetry*.006*(2*u-1))+zy
    if pressed:
        rim = _rim_height(edge_distance(u,v,dimensions),p.rim_mm)
    else:
        edge = np.minimum(np.minimum(u,1-u)*width,np.minimum(v,1-v)*height)
        rim = p.rim_mm*np.exp(-((edge-2.6)/1.9)**2)
    damage = rim_breach(u,v)*p.rim_damage*.01
    rim *= 1.-damage
    z += rim-damage*1.6
    z += p.fold_mm*folded_corner(u,v,width,height)
    if seed is not None:
        z -= p.dent_mm*dent_field(u,v,dimensions,seed,p.dent_count)
    elif p.dent_mm and p.dent_count:
        z -= p.dent_mm*np.exp(-((x0-.17*width)/23.)**2-((y0-.18*height)/18.)**2)
    z += p.ripple_mm*np.sin(6*np.pi*u)*np.sin(2*np.pi*v)
    for center in strap_centers(p,height,width,v):
        z -= p.pressure_mm*np.exp(-((u*width-center)/(p.strap_width+6))**2)*(.55+.45*np.cos(2*np.pi*v))
    uv = np.stack((u,v),axis=-1)
    xyz = np.stack((x,y,z),axis=-1)
    dy,dx = np.gradient(xyz,v[:,0],u[0],axis=(0,1))
    normals = _normalize(np.cross(dx, dy))
    for array in (uv, xyz, normals, rim):
        array.setflags(write=False)
    return Mesh(uv, xyz, normals, triangles(*u.shape), rim if pressed else None)


def strap_meshes(base, dimensions, p):
    width,height = dimensions
    at = np.unique(np.r_[base.uv[:,0,1],np.linspace(0,1,65)])
    for center in strap_centers(p,height,width,at):
        if center.min() < p.strap_width or center.max() > width-p.strap_width:
            raise ValueError("Opaska wychodzi poza powierzchnię tablicy. Zmień kąt lub położenie.")
        # Closed side faces, chamfered strap, raised locking head and free tail.
        for part in ("band","head","tail"):
            if part=="tail" and p.strap_tail<=0:
                continue
            if part=="band":
                t = at
                span = p.strap_width
            else:
                start = .12
                length = p.strap_tail if part=="tail" else 9.
                t = np.linspace(start,start+length/height,max(10,int(length)+1))
                span = p.strap_width*(1.55 if part=="head" else .85)
            a,v = np.meshgrid(np.array([-.5,-.498,-.4,0.,.4,.498,.5]),t)
            u = (np.interp(v,at,center)+a*span)/width
            f = (v-v.min())/(v.max()-v.min())
            crown = np.interp(abs(a),[0,.4,.498,.5],[1.,.98,.8,.0])
            z = .08+p.strap_height*crown
            if part=="head":
                z += p.strap_height+p.strap_head*crown*np.minimum(1,np.minimum(f,1.-f)*10)
            elif part=="tail":
                u += f**2*p.strap_tail*.23/width
                z += p.strap_height+p.strap_head+f*p.strap_tail*.13
            if u.min()<0 or u.max()>1:
                raise ValueError("Końcówka poza tablicą. Zmniejsz długość lub kąt.")
            xyz = base.at(u,v)
            xyz[:,:,2] += z
            dy,dx = np.gradient(xyz,axis=(0,1))
            yield part,Mesh(np.stack((a+.5,f),axis=-1),xyz,_normalize(np.cross(dx,dy)),triangles(*u.shape))


def deposits(base, dimensions, heights):
    """Raise clumps above the local plate rather than offsetting a 2D silhouette."""
    width,height = dimensions
    u,v = np.meshgrid(np.unique(np.r_[base.uv[0,:,0],np.linspace(0,1,161)]),
                      np.unique(np.r_[base.uv[:,0,1],np.linspace(0,1,max(48,round(160*height/width)))]))
    xyz = base.at(u,v)
    h,w = heights.shape
    z = cv2.remap(heights,(u*w-.5).astype("f"),(v*h-.5).astype("f"),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    xyz[:,:,2] += z
    dy,dx = np.gradient(xyz,v[:,0],u[0],axis=(0,1))
    faces = triangles(*u.shape)
    active = np.any(z.ravel()[faces]>.001,axis=1)
    return Mesh(np.stack((u,v),axis=-1),xyz,_normalize(np.cross(dx,dy)),faces[active])
