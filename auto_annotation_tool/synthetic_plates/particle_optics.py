"""Single-scattering water-droplet footprint; matched NumPy and GLSL math.

A thin spherical-cap approximation integrates the exposed particle footprint.
It is not a full multiple-scattering or wave-optics simulation.
"""
import numpy as np

INDEX=1.333
ETA=1./INDEX
F0=((INDEX-1.)/(INDEX+1.))**2
WATER_TRANSMISSION=.997


def water(dx,dy,sigma):
    nz=np.sqrt(np.clip(1.-(dx*dx+dy*dy)/9.,.04,1.))
    inside=np.sqrt(1.-ETA*ETA*(1.-nz*nz))
    shift=(ETA*nz-inside)*(2.*sigma*nz)/np.maximum(.2,inside)/3.
    reflection=F0+(1.-F0)*(1.-nz)**5
    transmission=(1.-reflection)*WATER_TRANSMISSION
    return dx*shift,dy*shift,reflection,transmission


GLSL=f"""
vec4 waterOptics(vec2 d,float sigma){{
    float nz=sqrt(clamp(1.-dot(d,d)/9.,.04,1.));
    float inside=sqrt(1.-{ETA:.12f}*{ETA:.12f}*(1.-nz*nz));
    float shift=({ETA:.12f}*nz-inside)*(2.*sigma*nz)/max(.2,inside)/3.;
    float fresnel={F0:.12f}+(1.-{F0:.12f})*pow(1.-nz,5.);
    return vec4(d*shift,fresnel,(1.-fresnel)*{WATER_TRANSMISSION});
}}
"""
