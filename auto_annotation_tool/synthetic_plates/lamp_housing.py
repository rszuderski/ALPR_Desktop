"""Directional transmission of a lamp housing, shared by surface and volume.

These are procedural emitter profiles, not measured photometric/IES data.
They modulate the existing finite source, inverse-square falloff and BRDF.
"""
import hashlib
import numpy as np


class Lamp(tuple):
    """Keep the established six-value light contract and attach emission data."""
    def __new__(cls, values, fixture):
        result=super().__new__(cls,values)
        result.fixture=tuple(fixture)
        return result

    def __getnewargs__(self):return tuple(self),self.fixture


def decorate(values,profile,index,slot,seed):
    kind={'legacy':0.,'bulb':1.,'led':2.}[getattr(profile,f'lamp{index}_housing','legacy')]
    dirt=getattr(profile,f'lamp{index}_dirt',0.)*.01
    damage=getattr(profile,f'lamp{index}_damage',0.)*.01
    if not (kind or dirt or damage):return values
    digest=hashlib.sha256(f'{seed}:housing:{index}:{slot}'.encode('ascii')).digest()
    phase=int.from_bytes(digest[:4],'little')/2**32*6.2831853
    return Lamp(values,(kind,dirt,damage,phase))


def physical(profile):
    return any(getattr(profile,f'lamp{i}_housing','legacy')!='legacy'
               or getattr(profile,f'lamp{i}_dirt',0.) or getattr(profile,f'lamp{i}_damage',0.) for i in (1,2))


def packed(lights,count=10):
    result=np.zeros((count,4),'f')
    for i,light in enumerate(lights):result[i]=getattr(light,'fixture',(0.,0.,0.,0.))
    return result


def _smooth(value):
    x=np.clip(value,0.,1.)
    return x*x*(3.-2.*x)


def characteristic(profile,index,seed=None,resolution=81,geometry='car_single'):
    """Relative angular intensity about the lamp axis, not plate illuminance."""
    angles=np.linspace(-80.,80.,resolution,dtype='f')
    x,y=np.meshgrid(np.tan(np.deg2rad(angles)),np.tan(np.deg2rad(angles)))
    reach=np.sqrt(1.+x*x+y*y)
    x,y,z=x/reach,y/reach,-1./reach
    cone=np.tan(np.deg2rad(getattr(profile,f'lamp{index}_angle')*.5))
    width=np.maximum(.001,-z*cone)
    ratio=(x*x+y*y)/(width*width)
    spot=np.clip((1.22-ratio)/.86,0,1)
    spot*=spot*(3.-2.*spot)*np.exp(-1.28*ratio)
    value=((0.,0.,0.),(0.,0.,-1.),(1.,1.,1.),1.,float(cone),0.)
    from ..training.plate_scene_profile import lamp_layout
    layout=lamp_layout(profile,geometry)
    slots=(index-1,) if layout in ('pair','bolts') else tuple(range({'frame':7,'mini':4}.get(layout,1))) if index==1 else ()
    transmission=sum(response(decorate(value,profile,index,slot,profile.seed if seed is None else seed),x,y,z,width)
                     for slot in slots)/max(1,len(slots))
    strength=getattr(profile,f'lamp{index}_power') if getattr(profile,f'lamp{index}_enabled') else 0.
    colour=sum(w*getattr(profile,f'lamp{index}_{c}')/255. for w,c in zip((.2126,.7152,.0722),('red','green','blue')))
    return angles,(spot*transmission*strength*colour).astype('f')


def response(light,dx,dy,dz,width):
    values=getattr(light,'fixture',None)
    if values is None:return 1.
    kind,dirt,damage,phase=values
    axis=np.float32(light[1])-light[0]
    axis/=max(1.e-7,float(np.linalg.norm(axis)))
    right=np.float32([1,0,0])-axis*axis[0]
    if np.linalg.norm(right)<.001:right=np.float32([0,1,0])-axis*axis[1]
    right/=max(1.e-7,float(np.linalg.norm(right)))
    up=np.cross(right,axis)
    u=(dx*right[0]+dy*right[1]+dz*right[2])/width
    v=(dx*up[0]+dy*up[1]+dz*up[2])/width
    # The source body and diffuser define an asymmetric angular aperture.
    # Its structure stays fixed when brightness, view or dirt strength changes.
    if kind==1:
        radius=(u+.13*v)**2+((v+.09)*1.16)**2
        shape=_smooth((1.17-radius)/.31)
        shape*=.86+.09*np.cos(3.1*u+phase*.18)+.05*np.sin(5.3*v+phase)
    elif kind==2:
        shape=_smooth((1.03-np.abs(u+.07*v))/.19)*_smooth((.80-np.abs(v+.04))/.19)
        shape*=.68+.26*np.cos(4.5*u+.2*np.sin(phase))**2+.06*np.cos(8.*v+phase)
    else:shape=np.ones_like(u)
    a=np.exp(-((u-.39*np.sin(phase))/.24)**2-((v-.30*np.cos(phase))/.31)**2)
    b=np.exp(-((u+.42*np.cos(phase*1.7))/.37)**2-((v+.28*np.sin(phase*1.3))/.17)**2)
    smear=np.exp(-((v+.22*u-.18*np.sin(phase))/.105)**2)
    # Beer-Lambert transmission: increasing dirt never creates light.
    transmission=np.exp(-dirt*(.48+2.7*a+2.1*b+.74*smear))
    broken=_smooth((u+.38*v+.34*np.sin(phase)+.27)/.43)
    transmission*=(1.-damage**4)*(1.-damage*(.18+.82*broken))
    return np.clip(shape*transmission,0.,1.).astype('f')


GLSL = """
uniform vec4 fixture[10];
float housingSquare(float x){return x*x;}
float housingSmooth(float x){x=clamp(x,0.,1.);return x*x*(3.-2.*x);}
float housingResponse(int k,vec3 ray,vec3 axis,float width){
    vec4 f=fixture[k];
    if(f.x==0. && f.y==0. && f.z==0.)return 1.;
    vec3 right=vec3(1.,0.,0.)-axis*axis.x;
    if(length(right)<.001)right=vec3(0.,1.,0.)-axis*axis.y;
    right=normalize(right);
    vec3 up=cross(right,axis);
    float u=dot(ray,right)/width,v=dot(ray,up)/width,phase=f.w;
    float shape=1.;
    if(f.x==1.){
        float radius=housingSquare(u+.13*v)+housingSquare((v+.09)*1.16);
        shape=housingSmooth((1.17-radius)/.31);
        shape*=.86+.09*cos(3.1*u+phase*.18)+.05*sin(5.3*v+phase);
    }else if(f.x==2.){
        shape=housingSmooth((1.03-abs(u+.07*v))/.19)*housingSmooth((.80-abs(v+.04))/.19);
        shape*=.68+.26*housingSquare(cos(4.5*u+.2*sin(phase)))+.06*cos(8.*v+phase);
    }
    float a=exp(-housingSquare((u-.39*sin(phase))/.24)-housingSquare((v-.30*cos(phase))/.31));
    float b=exp(-housingSquare((u+.42*cos(phase*1.7))/.37)-housingSquare((v+.28*sin(phase*1.3))/.17));
    float smear=exp(-housingSquare((v+.22*u-.18*sin(phase))/.105));
    float tr=exp(-f.y*(.48+2.7*a+2.1*b+.74*smear));
    float broken=housingSmooth((u+.38*v+.34*sin(phase)+.27)/.43);
    tr*=(1.-pow(f.z,4.))*(1.-f.z*(.18+.82*broken));
    return clamp(shape*tr,0.,1.);
}
"""
