"""Retained volume pass for the 3D observer. One final readback per frame."""
import numpy as np

from . import plate_air
from .plate_scene import _capture_distance
from .lamp_housing import GLSL as HOUSING, packed as housing_packed
from .particle_optics import GLSL as WATER


_VERTEX = """#version 330
out vec2 uv;
void main(){
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
"""

_LIGHTING = HOUSING+"""
float incident(int k, vec3 coord) {
    vec3 size=vec3(textureSize(airDepth,0));
    vec3 grid=vec3(size.xy,size.z/float(airLayers));
    vec3 at=coord*(grid-1.);
    if(photoLighting)at.xy=roundEven(at.xy*32.)/32.;
    at+=vec3(.5,.5,.5+float(k)*grid.z);
    return exp(-textureLod(airDepth,at/size,0.).r);
}
float photoShadow(vec3 point,vec3 src){
    if(!photoOccluders)return 1.;
    float visibility=1.;
    float times[5]=float[]( .12,.28,.46,.66,.85 );
    vec2 dims=vec2(textureSize(sceneDepth,0));
    for(int i=0;i<5;i++){
        vec3 p=mix(point,src,times[i]);
        float mag=1./max(.05,1.-p.z/distanceLimit);
        vec2 uv=vec2((p.x+.1*p.z)*mag+.5,.5-(p.y+.08*p.z)*mag/photoAspect);
        vec2 pixel=roundEven((uv*dims-.5)*32.)/32.;
        uv=(pixel+.5)/dims;
        float surface=-2.;
        if(all(greaterThanEqual(uv,vec2(0.)))&&all(lessThanEqual(uv,vec2(1.))))
            surface=(1.-texture(sceneDepth,uv).r)*extent;
        visibility=min(visibility,clamp(1.-(surface-p.z-.025)*10.,.15,1.));
    }
    return visibility;
}
vec3 lighting(vec3 point,vec3 coord,float g,vec3 ray){
    vec3 light=vec3(sky);
    if(gain<=0.)return light;
    for(int k=0;k<airLayers;k++){
        if(source[k].w<=.001)continue;
        float radius=lamp[k].w;
        vec3 axis=normalize(target[k].xyz-source[k].xyz);
        vec3 d=point-source[k].xyz;
        float along=dot(d,axis);
        if(along<=0.)continue;
        float r2=dot(d,d);
        float width=max(.001,along*target[k].w+radius*.42);
        float ratio=max(0.,r2-along*along)/(width*width);
        if(ratio>=1.22)continue;
        float spot=clamp((1.22-ratio)/.86,0.,1.);
        spot*=spot*(3.-2.*spot)*exp(-1.28*ratio);
        spot*=housingResponse(k,d,axis,width);
        float falloff=(k>=3?.075:2.45)/max(k>=3?.017:.22,r2+radius*radius);
        float cosine=dot(d,ray)*inversesqrt(max(1.e-7,r2));
        float phase=(1.-g*g)/pow(max(.001,1.+g*g-2.*g*cosine),1.5);
        float beam=min(9.,spot*source[k].w*falloff)*incident(k,coord)*phase;
        if(photoLighting)beam*=photoShadow(point,source[k].xyz);
        light+=lamp[k].rgb*beam*gain*(k>=3?1.9:.72);
    }
    return light;
}
"""

_PHOTO_LIGHT = """#version 330
in vec2 uv;
out vec4 result;
uniform sampler3D material, extinction, airDepth;
uniform sampler2D sceneDepth;
uniform vec4 source[10],target[10],lamp[10];
uniform int airLayers;
uniform float extent,distanceLimit,gain,photoAspect;
uniform vec3 sky;
uniform bool photoLighting,photoOccluders;
"""+_LIGHTING+"""
void main(){
    ivec3 dims=textureSize(material,0);
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    ivec3 id=ivec3(pixel.x,pixel.y%dims.y,pixel.y/dims.y);
    vec3 coord=vec3(id)/vec3(dims-1);
    vec3 point=vec3(coord.x*2.-1.,coord.y*1.56-.78,coord.z*extent);
    vec3 eye=normalize(vec3(-.10*distanceLimit,-.08*distanceLimit,distanceLimit)-point);
    vec4 colour=texelFetch(material,id,0);
    result=vec4(colour.rgb*lighting(point,coord,colour.a,eye),texelFetch(extinction,id,0).r);
}
"""

_PHOTO_DEPTH = """#version 330
out float result;
uniform sampler3D extinction;
uniform vec4 source[10];
uniform vec3 dimensions;
uniform float extent;
float sampleSigma(vec3 point){
    if(point.z<0. || point.z>extent)return 0.;
    vec3 dims=vec3(textureSize(extinction,0));
    vec3 at=vec3((point.x+1.)*(dims.x-1.)*.5,(point.y+.78)*(dims.y-1.)/1.56,
                 clamp(point.z*(dims.z-1.)/extent,0.,dims.z-1.001));
    at.xy=roundEven(at.xy*32.)/32.;
    vec3 uv=(vec3(at.xy,floor(at.z))+.5)/dims;
    float low=textureLod(extinction,uv,0.).r;
    float high=textureLod(extinction,uv+vec3(0.,0.,1./dims.z),0.).r;
    return mix(low,high,fract(at.z));
}
void main(){
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    int rows=int(dimensions.y),layers=int(dimensions.z);
    int k=pixel.y/(rows*layers);
    if(source[k].w<=.001){result=0.;return;}
    vec3 id=vec3(pixel.x,pixel.y%rows,(pixel.y/rows)%layers);
    vec3 coord=id/(dimensions-1.);
    vec3 point=vec3(coord.x*2.-1.,coord.y*1.56-.78,coord.z*extent);
    vec3 delta=source[k].xyz-point;
    vec3 span=mix(point-vec3(-1.,-.78,0.),vec3(1.,.78,extent)-point,greaterThan(delta,vec3(0.)));
    vec3 fraction=span/max(abs(delta),vec3(1.e-7));
    float reach=max(0.,min(1.,min(fraction.x,min(fraction.y,fraction.z))));
    float distance=length(delta)*reach;
    int steps=source[k].z<.36?6:12;
    float depth=0.;
    for(int i=0;i<steps;i++)depth+=sampleSigma(point+delta*((float(i)+.5)/float(steps))*reach);
    result=depth*distance/float(steps);
}
"""

_VOLUME = """#version 330
in vec2 uv;
out vec4 result;
uniform sampler3D field, airDepth;
uniform sampler2D details, sceneDepth;
uniform vec3 sourceRGB[3], density;
uniform vec4 source[10], target[10], lamp[10];
uniform int airLayers;
uniform float extent, distanceLimit, gain;
uniform vec3 sky;
uniform vec3 horizontal, vertical, eye;
uniform vec4 screen;
uniform bool photoMode;
uniform float photoAspect;
uniform bool photoLighting,photoOccluders;
uniform sampler2D photoRadiance;
uniform vec3 photoDimensions;

vec4 photoTransport(){
    // Same perspective camera and 1/32-texel phases as MT's CPU reference.
    // The existing MZ volume shader traces the camera ray; the retained field
    // contains the shared light-path integration, including relative shadows.
    vec3 dims=photoDimensions;
    vec2 p=vec2(uv.x-.5,(.5-uv.y)*photoAspect);
    vec2 direction=p/distanceLimit+vec2(.10,.08);
    float rayLength=sqrt(1.+dot(direction,direction));
    float far=texture(sceneDepth,uv).r;
    vec4 sum=vec4(0.,0.,0.,1.);
    for(int i=0;i<int(dims.z);++i){
        float z=extent*(1.-float(i)/(dims.z-1.));
        vec2 at=vec2((1.+p.x-direction.x*z)*(dims.x-1.)*.5,
                     (.78+p.y-direction.y*z)*(dims.y-1.)/1.56);
        at=roundEven(at*32.)/32.;
        vec4 layer=textureLod(photoRadiance,vec2((at.x+.5)/dims.x,
            (at.y+.5+(dims.z-float(i)-1.)*dims.y)/(dims.y*dims.z)),0.);
        float depth=clamp(far*dims.z-float(i),0.,1.)*(extent/dims.z)*rayLength;
        float through=exp(-layer.a*depth);
        sum.rgb+=sum.a*(1.-through)*layer.rgb;
        sum.a*=through;
    }
    return sum;
}

"""+_LIGHTING+"""
void main(){
    if(photoMode){result=photoTransport();return;}
    vec2 pos=uv*screen.xy-screen.zw;
    vec3 origin=horizontal*pos.x-vertical*pos.y;
    // Clip the ray to the actual volume and the frontmost rendered triangle.
    // The existing reversed depth transform is 0.5 + dot(world,eye)/4.
    vec3 inv=1./mix(vec3(1.e-7),eye,greaterThan(abs(eye),vec3(1.e-7)));
    vec3 a=(vec3(-1.,-.78,0.)-origin)*inv;
    vec3 b=(vec3(1.,.78,extent)-origin)*inv;
    vec3 lo=min(a,b),hi=max(a,b);
    float t0=max(max(max(lo.x,lo.y),lo.z),texture(sceneDepth,uv).r*4.-2.);
    float t1=min(min(min(hi.x,hi.y),hi.z),distanceLimit);
    result=vec4(0.,0.,0.,1.);
    if(t0>=t1)return;
    vec3 dims=vec3(textureSize(field,0));
    vec2 wh=vec2(textureSize(details,0));
    float path=t1-t0;
    int count=int(clamp(ceil(path*57.),28.,112.));
    float stepSize=path/float(count);
    float offset=.12+.76*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    for(int i=0;i<count;i++){
        vec3 point=origin+eye*(t0+stepSize*(float(i)+offset));
        vec3 coord=vec3(.5+.5*point.x,.5+point.y/1.56,point.z/extent);
        vec3 mass=textureLod(field,(coord*(dims-1.)+.5)/dims,0.).rgb*density;
        vec2 st=(point.xy+point.z*vec2(.13,.09)+1.)*.5;
        st=1.-abs(mod(st,2.)-1.);
        vec3 fine=textureLod(details,(st*(wh-1.)+.5)/wh,0.).rgb;
        mass*=clamp(1.+.69*fine,.12,2.1);
        float sigma=dot(mass,vec3(1.));
        if(sigma<1.e-6)continue;
        vec3 blend=mass/sigma;
        float g=dot(blend,vec3(.45,.32,.21));
        vec3 albedo=sourceRGB[0]*blend.r+sourceRGB[1]*blend.g+sourceRGB[2]*blend.b;
        float tr=exp(-sigma*stepSize);
        result.rgb=result.rgb*tr+albedo*lighting(point,coord,g,eye)*(1.-tr);
        result.a*=tr;
    }
}
"""

_COMBINE = """#version 330
in vec2 uv;
out vec4 result;
uniform sampler2D surface, air, sceneDepth;
uniform bool reverseSide;
uniform bool photoQuantized;
void main(){
    vec4 medium=texture(air,uv);
    vec3 rgb=texture(surface,uv).rgb;
    if(reverseSide && texture(sceneDepth,uv).r>0.)medium=vec4(0.,0.,0.,1.);
    vec3 value=sqrt(max(vec3(0.),rgb*rgb*medium.a+medium.rgb));
    if(photoQuantized)value=roundEven(clamp(value,0.,1.)*255.)/255.;
    result=vec4(value,1.);
}
"""


_FALLING_VERTEX = """#version 330
uniform vec2 viewport;
in vec4 pathXY;
in vec4 particle;
in vec4 colour;
out vec2 relative;
flat out vec2 stroke;
flat out vec4 flake;
flat out vec4 radiance;
void main(){
    vec2 quad[6]=vec2[](vec2(-1,-1),vec2(1,-1),vec2(1,1),
                        vec2(1,1),vec2(-1,1),vec2(-1,-1));
    relative=quad[gl_VertexID]*(abs(pathXY.zw)*.5+3.*particle.x);
    vec2 center=pathXY.xy+relative;
    gl_Position=vec4(2.*center/viewport-1.,0.,1.);
    stroke=pathXY.zw; flake=particle; radiance=colour;
}
"""
_FALLING_FRAGMENT = """#version 330
uniform sampler2D sceneDepth;
uniform sampler2D cameraSource;
uniform bool physical;
in vec2 relative;
flat in vec2 stroke;
flat in vec4 flake;
flat in vec4 radiance;
out vec4 result;
"""+WATER+"""
vec3 particleLinearSample(vec2 pixel){
    ivec2 hi=textureSize(cameraSource,0)-ivec2(1);
    ivec2 at=ivec2(floor(pixel));
    vec2 f=fract(pixel);
    vec3 a=texelFetch(cameraSource,clamp(at,ivec2(0),hi),0).rgb;
    vec3 b=texelFetch(cameraSource,clamp(at+ivec2(1,0),ivec2(0),hi),0).rgb;
    vec3 c=texelFetch(cameraSource,clamp(at+ivec2(0,1),ivec2(0),hi),0).rgb;
    vec3 d=texelFetch(cameraSource,clamp(at+ivec2(1,1),ivec2(0),hi),0).rgb;
    return mix(mix(a*a,b*b,f.x),mix(c*c,d*d,f.x),f.y);
}
void main(){
    float z=texelFetch(sceneDepth,ivec2(gl_FragCoord.xy),0).r*4.-2.;
    if(flake.z<z)discard;
    float t=clamp(dot(relative,stroke)/max(.0001,dot(stroke,stroke)),-.5,.5);
    vec2 d=(relative-t*stroke)/flake.x;
    float d2=dot(d,d);
    if(flake.w>.5 && d2>.000001){
        float a=atan(d.y,d.x)+radiance.a*6.28;
        d2*=1.+.23*cos(2.*a)+.11*sin(3.*a+radiance.a*19.);
    }
    vec3 rgb=radiance.rgb;
    if(physical){
        rgb*=rgb;
        if(flake.w<.5){
            vec4 optics=waterOptics(d,flake.x);
            vec2 pixel=roundEven((gl_FragCoord.xy-vec2(.5)+optics.xy)*32.)/32.;
            rgb=particleLinearSample(pixel)*optics.w+rgb*optics.z;
        }
    }
    result=vec4(rgb,flake.y*exp(-.5*d2));
}
"""

_PARTICLE_LINEAR = """#version 330
uniform sampler2D cameraSource;
uniform bool linearize;
in vec2 uv;
out vec4 result;
void main(){
    vec3 rgb=texture(cameraSource,uv).rgb;
    result=vec4(linearize?rgb*rgb:sqrt(max(rgb,vec3(0.))),1.);
}
"""


def _particle_target(owner,size):
    """One retained GPU buffer; no readback or per-particle framebuffer copies."""
    obj=owner.objects
    target=owner.ctx.fbo
    if 'particle_linear' not in obj:
        program=owner._make('particle_linear',0,lambda:owner.ctx.program(
            vertex_shader=_VERTEX,fragment_shader=_PARTICLE_LINEAR))
        program['cameraSource'].value=9
        owner._make('particle_linear_tri',0,lambda:owner.ctx.vertex_array(program,[]))
    if obj.get('particle_linear_rgb') is None or obj['particle_linear_rgb'].size!=size:
        owner._drop('particle_linear_fbo')
        rgb=owner._make('particle_linear_rgb',size[0]*size[1]*12,
                        lambda:owner.ctx.texture(size,3,dtype='f4'))
        rgb.filter=owner.gl.LINEAR,owner.gl.LINEAR
        rgb.repeat_x=rgb.repeat_y=False
        owner._make('particle_linear_fbo',0,lambda:owner.ctx.framebuffer([rgb]))
    source=target.color_attachments[0]
    source.filter=owner.gl.LINEAR,owner.gl.LINEAR
    source.repeat_x=source.repeat_y=False
    source.use(9)
    obj['particle_linear_fbo'].use()
    owner.ctx.disable(owner.gl.BLEND)
    obj['particle_linear']['linearize'].value=True
    obj['particle_linear_tri'].render(vertices=3)
    return target


def _finish_particles(owner,target):
    owner.objects['particle_linear_rgb'].use(9)
    target.use()
    owner.objects['particle_linear']['linearize'].value=False
    owner.objects['particle_linear_tri'].render(vertices=3)


def draw_particles(owner, particles, size,*,physical=False):
    """The same instanced shader and buffers serve the MZ and MT cameras."""
    from . import precipitation
    if not len(particles):
        return
    obj = owner.objects
    if "flakes" not in obj:
        program = owner._make("flakes",0,lambda:owner.ctx.program(
            vertex_shader=_FALLING_VERTEX,fragment_shader=_FALLING_FRAGMENT))
        program["sceneDepth"].value = 7
        program['cameraSource'].value=9
        capacity = precipitation.CAPACITY*12*4
        buf = owner._make("instances",capacity,lambda:owner.ctx.buffer(reserve=capacity,dynamic=True))
        owner._make("particle_vao",0,lambda:owner.ctx.vertex_array(program,
                    [(buf,"4f 4f 4f /i","pathXY","particle","colour")]))
    obj["flakes"]["viewport"].value = size
    obj['flakes']['physical'].value=physical
    owner._upload(obj["instances"],particles)
    target=_particle_target(owner,size) if physical else None
    owner.ctx.enable(owner.gl.BLEND)
    owner.ctx.blend_func = owner.gl.SRC_ALPHA,owner.gl.ONE_MINUS_SRC_ALPHA
    try:
        obj["particle_vao"].render(owner.gl.TRIANGLES,vertices=6,instances=len(particles))
    finally:
        owner.ctx.disable(owner.gl.BLEND)
        if target is not None:_finish_particles(owner,target)
    owner.scene.stats["particle_draws"] = owner.scene.stats.get("particle_draws",0)+1


def photo_particles(owner, image, particles, scene_z, *, physical=False):
    """Adapt the MZ pass to a photo/depth plane, without a plate mesh."""
    size = image.shape[1::-1]
    obj = owner.objects
    if obj.get("photo_rgb") is None or obj["photo_rgb"].size != size:
        owner._drop("photo_fbo")
        rgb = owner._make("photo_rgb",size[0]*size[1]*12,
                         lambda:owner.ctx.texture(size,3,dtype="f4"))
        depth = owner._make("photo_depth",size[0]*size[1]*4,
                           lambda:owner.ctx.texture(size,1,dtype="f4"))
        depth.filter = owner.gl.NEAREST,owner.gl.NEAREST
        depth.repeat_x = depth.repeat_y = False
        owner._make("photo_fbo",0,lambda:owner.ctx.framebuffer([rgb]))
    owner._upload(obj["photo_rgb"],image[:,:,::-1].astype('f')/255.)
    owner._upload(obj["photo_depth"],scene_z*.25+.5)
    obj["photo_fbo"].use()
    obj["photo_depth"].use(7)
    draw_particles(owner,particles,size,physical=physical)
    rgb = owner.gpu._read(obj["photo_rgb"])
    return np.ascontiguousarray(np.rint(rgb[:,:,::-1]*255.).clip(0,255).astype('uint8'))


class AirPass:
    """Use the same bounded buffers and GL owner as the sheet pass."""
    def __init__(self, owner):
        self.owner = owner
        self.key = None
        self.view_size = None
        for name,fragment,samplers in (
                ("scatter",_VOLUME,{"field":5,"airDepth":4,"details":6,"sceneDepth":7,"photoRadiance":8}),
                ("compose",_COMBINE,{"surface":0,"air":1,"sceneDepth":7})):
            program = owner._make(name,0,lambda:owner.ctx.program(vertex_shader=_VERTEX,fragment_shader=fragment))
            for key,unit in samplers.items():
                program[key].value = unit
            owner._make(name+"_tri",0,lambda:owner.ctx.vertex_array(program,[]))

    def _textures(self, key):
        if self.key==key:
            return
        owner = self.owner
        kinds = ("fog","dust","smoke")
        arrays = list(plate_air._components(key))
        for slot,index in (("volume",1),("wisps",2)):
            shape = arrays[0][index].shape
            data = np.zeros((*shape,3),dtype='f2')
            for item in arrays:
                data[...,kinds.index(item[0])] = item[index]
            texture = owner.objects.get(slot)
            if texture is None:
                create = owner.ctx.texture3d if index==1 else owner.ctx.texture
                texture = owner._make(slot,data.nbytes,lambda:create(shape[::-1],3,dtype="f2"))
                texture.filter = owner.gl.LINEAR,owner.gl.LINEAR
                texture.repeat_x = texture.repeat_y = False
                if index==1:
                    texture.repeat_z = False
            owner._upload(texture,data)
        self.key = key

    def photo_depths(self,sigma,lights):
        """Trace MZ's existing source-to-volume segments on the GL owner."""
        owner=self.owner;obj=owner.objects
        if not lights:return ()
        if 'photo_extinction' not in obj:
            dims=sigma.shape[::-1]
            tex=owner._make('photo_extinction',sigma.nbytes,lambda:owner.ctx.texture3d(dims,1,dtype='f4'))
            tex.filter=owner.gl.LINEAR,owner.gl.LINEAR
            tex.repeat_x=tex.repeat_y=tex.repeat_z=False
        if getattr(self,'depth_sigma',None) is not sigma:
            owner._upload(obj['photo_extinction'],sigma)
            self.depth_sigma=sigma
        nz,ny,nx=plate_air.LIGHT_GRID
        size=(nx,ny*nz*len(lights))
        if obj.get('photo_depth_atlas') is None or obj['photo_depth_atlas'].size!=size:
            owner._drop('photo_depth_fbo')
            tex=owner._make('photo_depth_atlas',size[0]*size[1]*4,lambda:owner.ctx.texture(size,1,dtype='f4'))
            owner._make('photo_depth_fbo',0,lambda:owner.ctx.framebuffer([tex]))
        if 'photo_depth_program' not in obj:
            pr=owner._make('photo_depth_program',0,lambda:owner.ctx.program(vertex_shader=_VERTEX,fragment_shader=_PHOTO_DEPTH))
            pr['extinction'].value=6
            owner._make('photo_depth_tri',0,lambda:owner.ctx.vertex_array(pr,[]))
        pr=obj['photo_depth_program']
        pr['dimensions'].value=(nx,ny,nz)
        pr['extent'].value=plate_air._DEPTH
        sources=np.zeros((10,4),'f')
        for i,row in enumerate(lights):sources[i]=(*row[0],row[3])
        pr['source'].write(sources)
        obj['photo_extinction'].use(6)
        obj['photo_depth_fbo'].use()
        obj['photo_depth_tri'].render(vertices=3)
        data=owner.gpu._read(obj['photo_depth_atlas']).reshape(len(lights),nz,ny,nx)
        return tuple(layer if light[3]>.001 else None for layer,light in zip(data,lights))

    def photo(self,image,material,depths,lights,sky,gain,far,distance,particles,scene_z):
        """Use the retained MZ transport/composition shaders for an MT camera."""
        owner=self.owner
        obj=owner.objects
        size=image.shape[1::-1]
        small=far.shape[::-1]
        def texture(name,dims,channels,data=None):
            old=obj.get(name)
            if old is None or old.size!=dims:
                create=owner.ctx.texture3d if len(dims)==3 else owner.ctx.texture
                old=owner._make(name,int(np.prod(dims))*channels*4,
                    lambda:create(dims,channels,dtype='f4'))
                old.filter=owner.gl.LINEAR,owner.gl.LINEAR
                old.repeat_x=old.repeat_y=False
                if len(dims)==3:old.repeat_z=False
            if data is not None:owner._upload(old,data)
            return old
        if getattr(self,'photo_size',None)!=(size,small):
            owner._drop('photo_fbo');owner._drop('photo_scatter_fbo')
            texture('photo_rgb',size,3)
            texture('photo_scattered',small,4)
            owner._make('photo_fbo',0,lambda:owner.ctx.framebuffer([obj['photo_rgb']]))
            owner._make('photo_scatter_fbo',0,lambda:owner.ctx.framebuffer([obj['photo_scattered']]))
            self.photo_size=size,small
        colour,sigma,*_=material
        dims=colour.shape[2::-1]
        if getattr(self,'photo_material',None) is not material:
            texture('photo_material',dims,4,colour[:,:,:,[2,1,0,3]])
            texture('photo_extinction',dims,1,sigma)
            self.photo_material=material
        texture('photo_far',small,1,far)
        owner._texture('photo_source',image[:,:,::-1])
        if 'photo_light' not in obj:
            light=owner._make('photo_light',0,lambda:owner.ctx.program(vertex_shader=_VERTEX,fragment_shader=_PHOTO_LIGHT))
            for name,slot in dict(material=5,extinction=6,airDepth=4,sceneDepth=7).items():
                light[name].value=slot
            owner._make('photo_light_tri',0,lambda:owner.ctx.vertex_array(light,[]))
            lit=texture('photo_lit',(dims[0],dims[1]*dims[2]),4)
            owner._make('photo_light_fbo',0,lambda:owner.ctx.framebuffer([lit]))
        owner._incident(depths)
        light=obj['photo_light']
        light['airLayers'].value=len(lights)
        light['photoLighting'].value=True
        light['photoOccluders'].value=bool(far.min()<1.)
        light['extent'].value=plate_air._DEPTH
        light['distanceLimit'].value=distance
        light['photoAspect'].value=image.shape[0]/image.shape[1]
        light['sky'].value=tuple(sky[::-1])
        light['gain'].value=gain
        for i,key in enumerate(('source','target','lamp')):
            packed=np.zeros((10,4),'f')
            for j,row in enumerate(lights):packed[j]=(*row[i],row[i+3])
            light[key].write(packed)
        light['fixture'].write(housing_packed(lights))
        obj['photo_material'].use(5)
        obj['photo_extinction'].use(6)
        obj['photo_far'].use(7)
        obj['photo_light_fbo'].use()
        obj['photo_light_tri'].render(vertices=3)
        pr=obj['scatter']
        pr['photoMode'].value=True
        pr['photoDimensions'].value=dims
        pr['photoAspect'].value=image.shape[0]/image.shape[1]
        pr['distanceLimit'].value=distance
        pr['extent'].value=plate_air._DEPTH
        obj['photo_lit'].use(8)
        obj['photo_far'].use(7)
        obj['photo_scatter_fbo'].use()
        obj['scatter_tri'].render(vertices=3)
        pr['photoMode'].value=False
        obj['photo_fbo'].use()
        obj['compose']['reverseSide'].value=False
        obj['compose']['photoQuantized'].value=True
        obj['photo_source'].use(0)
        obj['photo_scattered'].use(1)
        obj['compose_tri'].render(vertices=3)
        texture('photo_depth',size,1,scene_z*.25+.5).use(7)
        obj['photo_depth'].filter=owner.gl.NEAREST,owner.gl.NEAREST
        draw_particles(owner,particles,size)
        pixels=owner.gpu._read(obj['photo_rgb'])
        return np.ascontiguousarray(np.rint(pixels[:,:,::-1]*255.).clip(0,255).astype('uint8'))

    def _targets(self, size):
        if self.view_size==size:
            return
        owner = self.owner
        self.view_size = None
        factor = min(1.,456./max(size))
        small = tuple(max(2,round(factor*v)) for v in size)
        for key,dims,channels,fmt,bytes_per_pixel in (
                ("scattered",small,4,"f2",8),("composed",size,3,"f1",3)):
            owner._drop(key+"_fbo")
            texture = owner._make(key,bytes_per_pixel*dims[0]*dims[1],
                                  lambda:owner.ctx.texture(dims,channels,dtype=fmt))
            texture.repeat_x = texture.repeat_y = False
            texture.filter = owner.gl.LINEAR,owner.gl.LINEAR
            owner._make(key+"_fbo",0,lambda:owner.ctx.framebuffer([texture]))
        self.view_size = size

    def _precipitation(self,frame):
        from . import precipitation
        if not precipitation.active(frame.profile):
            return
        owner = self.owner
        scene = owner.scene
        particles = precipitation.projected(frame.profile,frame.seed,scene.dim,frame.view.size,
                                             scene.lights,view=frame.view)
        from .lamp_housing import physical
        draw_particles(owner,particles,frame.view.size,physical=physical(frame.profile))

    def draw(self,frame):
        s = self.owner.scene
        p = frame.profile
        view = frame.view
        medium = plate_air._medium(p,frame.seed,s.dim[1]/s.dim[0])
        self._textures(medium)
        self._targets(view.size)
        obj = self.owner.objects
        pr = obj["scatter"]
        pr["photoMode"].value = False
        pr["photoLighting"].value = False
        pr["photoOccluders"].value = False
        pr["extent"].value = plate_air._DEPTH
        pr["distanceLimit"].value = _capture_distance(p)
        pr["screen"].value = tuple(v/view.scale for v in (*view.size,*view.center))
        pr["horizontal"].value = tuple(view.rotation[0])
        pr["vertical"].value = tuple(view.rotation[2])
        pr["eye"].value = tuple(-v for v in view.rotation[1])
        sky,pr["gain"].value = plate_air.exposure(p)
        pr["sky"].value = tuple(sky[::-1])
        pr["density"].value = tuple(.038*d for d in (p.air_fog+medium[-1],p.air_dust,p.air_smoke))
        pr["sourceRGB"].write(np.float32([rgb[::-1] for rgb,_ in plate_air.appearance(p).values()]))
        pr["airLayers"].value = len(self.owner.air_layers)
        for name in ("source","target","lamp","fixture"):
            pr[name].write(self.owner.packed[name])
        obj["scattered_fbo"].use()
        obj["volume"].use(5)
        obj["wisps"].use(6)
        obj["depth"].use(7)
        obj["scatter_tri"].render(vertices=3)
        obj["composed_fbo"].use()
        obj["compose"]["reverseSide"].value = bool(view.rotation[1][2]>1.e-5)
        obj["compose"]["photoQuantized"].value = False
        obj["rgb"].use(0)
        obj["scattered"].use(1)
        obj["compose_tri"].render(vertices=3)
        self._precipitation(frame)
        s.stats["volume_passes"] = s.stats.get("volume_passes",0)+1
        return obj["composed"]
