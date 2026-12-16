"""Indexed observer pass on the existing OpenGL 3.3 owner, one read per frame."""
import time

import cv2
import numpy as np

from .gpu import MAX_BYTES
from .scene_view import perimeter, world
from .lamp_housing import GLSL as HOUSING, packed as housing_packed
from .plate_seal import GLSL as SEAL

VERT = """#version 330
in vec3 pos;
in vec2 uv;
in vec3 normal;
uniform vec4 rows[3];
uniform int part;
out vec2 st;
out vec3 local;
out vec3 n;
void main(){
    vec4 p=vec4(pos,1.);
    gl_Position=vec4(dot(rows[0],p),dot(rows[1],p),dot(rows[2],p),1.);
    if(part==6)gl_Position.z+=.00009;
    st=uv; local=pos; n=normal;
}
"""

FRAG = """#version 330
uniform sampler2D material, symbols, coating;
uniform vec3 film;
uniform sampler2D heights;
uniform sampler3D airDepth;
uniform int airLayers;
uniform float airExtent;
uniform vec4 blockers, windowMM;
uniform float strapRoughness;
const int lightCount=10; // R1-R3 and up to seven points along the LED frame
uniform vec4 source[lightCount], target[lightCount], lamp[lightCount];
uniform vec4 properties;
uniform vec4 baseLight;
uniform vec3 flags;
uniform vec3 eye;
uniform int part;
in vec2 st;
in vec3 local, n;
out vec4 frag;
"""+HOUSING+SEAL+"""
float shadow(vec3 lampPos,float radius){
    // Identical metric height map and sampling pitch to FormedPlate.
    // Rays are traced on the existing context, with no CPU readback.
    float unit=blockers.x;
    vec3 units=vec3(unit,-unit,unit);
    vec3 receiver=local*units;
    float rise=blockers.y-receiver.z;
    if(rise<.001)return 1.;
    vec3 ray=lampPos*units-receiver;
    float horizontal=max(.001,length(ray.xy));
    vec3 stepRay=ray/horizontal;
    float feather=radius*unit/max(1.,length(ray));
    vec2 grid=vec2(textureSize(heights,0));
    vec2 origin=((receiver.xy-windowMM.xy)*windowMM.zw+.5)/grid;
    vec2 stepUV=stepRay.xy*windowMM.zw/grid;
    float blocked=0.;
    for(float t=.56;t<horizontal && t*stepRay.z<rise;t+=blockers.z){
        vec2 uv=origin+t*stepUV;
        if(any(lessThan(uv,vec2(0.)))||any(greaterThan(uv,vec2(1.))))break;
        vec2 z=textureLod(heights,uv,0.).rg;
        float test=receiver.z+.07+stepRay.z*t;
        float penumbra=.12+t*feather;
        float occult=(z.r-test)/penumbra;
        if(blockers.w>.5){
            float opacity=1.-exp(-.32*max(0.,z.r-z.g));
            occult=max((z.g-test)/penumbra,clamp(occult,0.,1.)*opacity);
        }
        blocked=max(blocked,occult);
        if(blocked>=1.)return 0.;
    }
    return 1.-blocked;
}
vec3 directLight(vec3 base,vec3 normal,float rough,float metal){
    // Same units, spot falloff, dielectric response and exposure as plate_relief.shade.
    float night=-properties.x-1.;
    if(eye.z<-.00001)return vec3(.353,.380,.404)*(1.-.85*night);
    vec3 nrm=normalize(normal);
    float nv=clamp(dot(nrm,eye),0.,1.);
    vec3 sky=normalize(vec3(.32,.41,1.));
    float ambient=(.006+.994*pow(1.-night,2.7))*(1.-.5*(1.-nrm.z));
    float fill=film.y*(.24+.48*max(0.,dot(nrm,sky)));
    // Missing alpha on an undamaged RG/RGB height texture reads as 1.
    vec4 sheet=texture(heights,st);
    float labelCoverage=part==0?sealCoverage(st)*sheet.a:0.;
    if(labelCoverage>0. && metal>0.){
        float ink=texture(sealPattern,(st-sealRect.xy)/sealRect.zw+.5).a*labelCoverage*clamp(metal/.97,0.,1.);
        base=mix(base,vec3(17.,36.,100.)/255.,ink);
        rough=mix(rough,.46,ink);metal*=1.-.98*ink;
    }
    vec3 tint=vec3(1.)+vec3(.68,0.,-.72)*(properties.w-.5);
    vec3 result=base*base*(ambient+fill*tint);
    if(baseLight.a>=0.){
        vec3 white=mix(vec3(1.),baseLight.rgb,baseLight.a);
        result=base*base*(ambient*white+fill*(1.-.78*ambient)*baseLight.rgb);
    }
    // The optional third channel stores the diffuse sky change in sheet UV.
    // RG textures return zero for B. Straps have their own surface and UVs.
    if(part==0)result*=1.+sheet.b;
    float foil=labelCoverage*clamp(metal,0.,1.);
    if(foil>0.){
        vec3 environmentHalf=normalize(sky+eye);
        vec3 environmentTint=sealTint(st,sky+eye,nrm);
        result*=vec3(1.)+.6*foil*(environmentTint-vec3(1.));
        float environment=(.06*ambient+.08*fill)*pow(max(0.,dot(nrm,environmentHalf)),12.);
        result+=environment*foil*environmentTint;
    }
    for(int k=0;k<lightCount;++k){
        if(source[k].w<=.001)continue;
        vec3 ray=source[k].xyz-local;
        vec3 axis=normalize(source[k].xyz-target[k].xyz);
        vec3 l=normalize(ray);
        float axial=dot(ray,axis);
        if(axial<=0.)continue;
        vec3 ortho=ray-axial*axis;
        float radius=lamp[k].w;
        float width=max(.001,axial*target[k].w+radius*.42);
        float ratio=dot(ortho,ortho)/(width*width);
        float spot=clamp((1.22-ratio)/.86,0.,1.);
        spot*=spot*(3.-2.*spot)*exp(-1.28*ratio);
        spot*=housingResponse(k,-ray,-axis,width);
        float nl=clamp(dot(nrm,l),0.,1.);
        if(spot*nl<.000001)continue;
        vec3 h=normalize(l+eye+vec3(0.,0.,1.e-7));
        float nh=clamp(dot(nrm,h),0.,1.);
        float f0=.035+.57*metal;
        float f=f0+(1.-f0)*pow(1.-clamp(dot(eye,h),0.,1.),5.);
        float a=max(.001,rough*rough*rough*rough+.24*radius*radius);
        float b=nh*nh*(a-1.)+1.;
        float d=a/(3.141593*b*b);
        float v=.5/max(.001,nl*sqrt(a+(1.-a)*nv*nv)+nv*sqrt(a+(1.-a)*nl*nl));
        float spec=min(3.,d*v*f)*(.12+(1.-rough)*(1.-rough));
        float bevel=part==0?clamp((1.-nrm.z)*.88,0.,.37):0.;
        vec3 reflectance=base*base*(1.-f)+spec+bevel+.009;
        if(foil>0.)reflectance+=spec*foil*(sealTint(st,l+eye,nrm)-vec3(1.));
        float falloff=(k>=3?.075:2.45)/max(k>=3?.017:.22,dot(ray,ray)+radius*radius);
        float visible=shadow(source[k].xyz,radius);
        if (airLayers>0) {
            vec3 size=vec3(textureSize(airDepth,0));
            vec3 grid=vec3(size.xy,size.z/float(airLayers));
            vec3 uvw=clamp(vec3(local.x*.5+.5,local.y/1.56+.5,local.z/airExtent),0.,1.);
            vec3 at=uvw*(grid-1.)+vec3(.5,.5,.5+float(k)*grid.z);
            visible*=exp(-texture(airDepth,at/size).r);
        }
        result+=reflectance*lamp[k].rgb*source[k].w*(1.+night*1.65)*spot*nl*falloff*visible;
    }
    return sqrt(max(result,vec3(0.)));
}
float reflectance(vec3 n,vec3 l,float rough,float radius,float f0){
    vec3 h=normalize(l+eye+vec3(0.,0.,1.e-7));
    float nv=max(.001,dot(n,eye)), nl=max(0.,dot(n,l));
    float nh=clamp(dot(n,h),0.,1.), vh=clamp(dot(eye,h),0.,1.);
    float a=max(.0005,rough*rough*rough*rough+.28*radius*radius);
    float k=1.+nh*nh*(a-1.);
    float d=a/(3.141593*k*k);
    float vis=.5/max(.0001,nl*sqrt(a+(1.-a)*nv*nv)+nv*sqrt(a+(1.-a)*nl*nl));
    return min(4.,d*vis*nl*(f0+(1.-f0)*pow(1.-vh,5.)));
}
void main(){
    if(part==6){frag=vec4(.26,.75,.56,1.);return;}
    vec3 surface=normalize(n);
    vec3 info=texture(symbols,st).rgb;
    vec2 d=1./vec2(textureSize(symbols,0));
    vec2 slope=vec2(texture(symbols,st-vec2(d.x,0)).r-texture(symbols,st+vec2(d.x,0)).r,
                    texture(symbols,st+vec2(0,d.y)).r-texture(symbols,st-vec2(0,d.y)).r);
    bool front=dot(surface,eye)>-.00001;
    bool formed=properties.x<-.5;
    if(formed && part==2 && (dot(surface,eye)<=0. || eye.z<0.))discard;
    if(formed)front=eye.z>=-.00001;
    vec3 base=texture(material,st).rgb;
    float gloss=max(.08,max(properties.y,properties.z));
    float rough=.59;
    float metal=0.;
    if(part==0){
        if(!formed)surface=normalize(surface+properties.x*vec3(slope,0.));
        if(front && film.x>.5){
            vec4 layer=texture(coating,st);
            if(film.x>1.5)metal=layer.w;
            surface=normalize(surface+vec3((layer.xy*255.-128.)/127.,0.));
            rough=layer.z;
        }
        if(!front)base=vec3(.39,.415,.44);
        else if(flags.x<.5)base=vec3(.074,.115,.15);
    }
    else if(part<3){base=part==1?vec3(.065):vec3(.87,.86,.81);gloss=.62;rough=.29;}
    else if(part==3){base=vec3(.34,.23,.13);gloss=properties.w;}
    else {base=part==4?vec3(.93,.95,.97):vec3(.65,.70,.73);gloss=part==4?.04:.8;}
    vec3 sky=normalize(vec3(.32,.41,1.));
    float f0=part==0 && properties.z>0.?.021:.04;
    vec3 color=base*base*clamp(1.+.55*(max(0.,dot(surface,sky))-sky.z),.34,1.2);
    color+=vec3(1.,.98,.93)*(.42+.5*film.y)*gloss*reflectance(surface,sky,rough,.16,f0);
    if(!formed)for(int k=0;k<3;++k){
        if(source[k].w<=0.)continue;
        vec3 delta=source[k].xyz-local;
        vec3 dir=normalize(delta+vec3(0.,0.,1.e-6));
        vec3 axis=normalize(source[k].xyz-target[k].xyz+vec3(0.,0.,1.e-6));
        vec3 offset=local-target[k].xyz;
        float z=dot(offset,axis);
        float radius=max(.012,target[k].w+lamp[k].w*.25);
        float beam=exp(-dot(offset-z*axis,offset-z*axis)/(radius*radius))*max(dot(dir,axis),0.);
        float diffuse=max(0.,dot(surface,dir));
        float spec=reflectance(surface,dir,rough,lamp[k].w,f0);
        vec3 light=lamp[k].rgb*source[k].w*beam/max(.3,dot(delta,delta)+lamp[k].w*lamp[k].w);
        color+=light*(diffuse*.54*(1.-f0)*base*base+spec*gloss);
    }
    color=formed?directLight(base,surface,part==0?rough:strapRoughness,metal):sqrt(max(color,vec3(0.)));
    if(part==0 && front){
        if(flags.y>.5)color=mix(color,vec3(.25,.89,.54),clamp(info.g*.92+length(slope)*.3,0.,1.));
        if(flags.z>.5)color=mix(color,vec3(.08,.81,.78),smoothstep(.12,.78,info.g)*.76);
    }
    frag=vec4(color,part==2?1.-exp(-.32*film.z/max(.3,dot(surface,eye))):1.);
}
"""


class SurfaceView:
    def __init__(self, scene):
        gpu = scene.backend
        gpu._check()
        self.gpu, self.scene, self.gl = gpu, scene, gpu.gl
        self.ctx = gpu.ctx
        self.program = self.ctx.program(vertex_shader=VERT,fragment_shader=FRAG)
        self.program['material'].value = 0
        self.program['symbols'].value = 1
        self.program['coating'].value = 2
        self.program['heights'].value = 3
        self.program['airDepth'].value = 4
        self.program['sealPattern'].value = 5
        self.air_layers = ()
        self.packed = {}
        self.air_pass = None
        self.blocker_model = None
        self.texture_key = None
        self.objects = {}
        self.sizes = {}
        self.mesh_keys = {}
        self.shape = self.ink = None

    def _drop(self, name):
        obj = self.objects.pop(name, None)
        if obj is not None:
            obj.release()
            self.gpu.allocated_bytes -= self.sizes.pop(name)

    def _make(self, name, size, factory):
        self._drop(name)
        gpu = self.gpu
        if gpu.allocated_bytes + size > MAX_BYTES:
            raise MemoryError("Limit buforów GPU 96 MiB. Zmniejsz obszar lub supersampling.")
        obj = factory()
        self.objects[name] = obj
        self.sizes[name] = size
        gpu.allocated_bytes += size
        gpu.peak_bytes = max(gpu.peak_bytes, gpu.allocated_bytes)
        return obj

    def _upload(self, obj, data):
        obj.write(np.ascontiguousarray(data))
        self.scene.stats['uploads'] += 1
        self.scene.stats['upload_bytes'] += data.nbytes

    def _texture(self, name, data):
        size = data.shape[1::-1]
        texture = self.objects.get(name)
        channels = data.shape[2]
        if texture is None or texture.size != size or texture.components != channels:
            texture = self._make(name, data.nbytes, lambda: self.ctx.texture(size,channels))
        texture.repeat_x = texture.repeat_y = False
        texture.filter = self.gl.LINEAR, self.gl.LINEAR
        self._upload(texture, data)

    def _target(self, size):
        if self.shape == size:
            return
        self.shape = None
        self._drop('fbo')
        pixels = size[0]*size[1]
        rgb = self._make('rgb',pixels*3,lambda:self.ctx.texture(size,3))
        depth = self._make('depth',pixels*4,lambda:self.ctx.depth_texture(size))
        depth.compare_func = ""
        depth.filter = self.gl.NEAREST,self.gl.NEAREST
        self._make('fbo',0,lambda:self.ctx.framebuffer([rgb],depth))
        self.shape = size

    def _geometry(self, slot, obj):
        if self.mesh_keys.get(slot) is obj:
            return
        pos = world(obj,self.scene.dim)
        data = np.column_stack((pos.reshape(-1,3), obj.uv.reshape(-1,2),
                                obj.normals.reshape(-1,3)*[1.,-1.,1.])).astype("f")
        old = self.mesh_keys.pop(slot, None)
        def buffer(key, array):
            if key not in self.objects or self.sizes[key] < array.nbytes:
                self._make(key, array.nbytes, lambda:self.ctx.buffer(reserve=array.nbytes))
            self._upload(self.objects[key],array)
        def vao(label):
            self._make((slot,label),0,lambda:self.ctx.vertex_array(
                self.program, [(self.objects[slot,'vbo'],'3f 2f 3f','pos','uv','normal')],
                self.objects[slot,label+'Indices'], index_element_size=4))
        buffer((slot,'vbo'),data)
        if old is None or old.faces is not obj.faces:
            buffer((slot,'drawIndices'),obj.faces)
            self.scene.stats['indices'] += 1
            vao('draw')
            if slot == 0:
                ids = np.arange(obj.uv.shape[0]*obj.uv.shape[1],dtype=np.int32).reshape(obj.uv.shape[:2])
                border = perimeter(ids)
                lines = []
                for a in (ids,ids.T):
                    for row in a[np.linspace(0,len(a)-1,min(len(a),19),dtype=int)]:
                        lines.append(np.column_stack((row[:-1],row[1:])))
                wires = np.concatenate(lines)
                buffer((slot,'borderIndices'),border)
                buffer((slot,'wireIndices'),wires)
                self.counts = len(border), wires.size
                vao('border')
                vao('wire')
        self.mesh_keys[slot] = obj

    def _incident(self, layers):
        from .plate_air import LIGHT_GRID, _DEPTH
        if not any(d is not None for d in layers):
            layers = ()
        if len(layers)!=len(self.air_layers):
            self._drop('air')
        self.program['airLayers'].value = len(layers)
        self.program['airExtent'].value = _DEPTH
        if layers:
            nz,ny,nx = LIGHT_GRID
            size = nx,ny,nz*len(layers)
            texture = self.objects.get('air')
            if texture is None:
                texture = self._make('air',nx*ny*size[2]*2,lambda:self.ctx.texture3d(size,1,dtype='f2'))
                texture.filter = self.gl.LINEAR,self.gl.LINEAR
                texture.repeat_x = texture.repeat_y = texture.repeat_z = False
            if len(layers)!=len(self.air_layers) or any(a is not b for a,b in zip(layers,self.air_layers)):
                data = np.zeros((len(layers),nz,ny,nx),dtype='f2')
                for i,depth in enumerate(layers):
                    if depth is not None:
                        data[i] = depth
                self._upload(texture,data)
            texture.use(4)
        self.air_layers = layers

    def draw(self, frame):
        gpu = self.gpu
        gpu._check()
        now = time.perf_counter
        started = now()
        s = self.scene
        self._target(frame.view.size)
        self._incident(s.light_depths)
        if self.texture_key != s.finish:
            self._texture('material',cv2.cvtColor(s.texture, cv2.COLOR_BGR2RGB))
            if s.coating is not None:
                data = s.coating*255.
                data[...,:2] = s.coating[...,:2]*127.+128.
                self._texture('coating', np.rint(data.clip(0,255)).astype('uint8'))
            else:
                self._drop('coating')
            self.texture_key = s.finish
            s.stats['source_uploads'] += 1
        if self.ink is not s.ink:
            self._texture('symbols',s.ink)
            self.ink = s.ink
        items = [('plate',s.mesh), *s.straps, *s.layers]
        if s.model is not None and self.blocker_model is not s.model:
            planes = [s.model.highest,s.model.sheet_depth]
            if s.model.sky_delta is not None:
                planes.append(s.model.sky_delta)
            if s.model.seal_intact is not None:
                if s.model.sky_delta is None:
                    planes.append(np.zeros_like(s.model.sheet_depth))
                planes.append(s.model.seal_intact)
            data = cv2.merge(planes)
            size = data.shape[1::-1]
            depth = self.objects.get("heights")
            if depth is None or depth.size != size or depth.components != len(planes):
                depth = self._make("heights",data.nbytes,lambda:self.ctx.texture(size,len(planes),dtype="f4"))
                depth.repeat_x = depth.repeat_y = False
                depth.filter = self.gl.LINEAR,self.gl.LINEAR
            self._upload(depth,data)
            self.blocker_model = s.model
        for slot in tuple(self.mesh_keys):
            if slot >= len(items):
                self.mesh_keys.pop(slot)
                for key in list(self.objects):
                    if isinstance(key,tuple) and key[0]==slot:
                        self._drop(key)
        for i,(_,mesh) in enumerate(items):
            self._geometry(i,mesh)
        prepared = now()
        self.objects['fbo'].use()
        self.objects['fbo'].clear(11/255,18/255,24/255,depth=0.)
        self.objects['material'].use(0)
        self.objects['symbols'].use(1)
        self.objects.get('coating', self.objects['symbols']).use(2)
        p = frame.profile
        pr = self.program
        pr['sealRect'].value=s.model.seal_rect if s.model is not None and p.plate_seal and s.model.seal_rect else (0.,0.,0.,0.)
        if p.plate_seal and s.model is not None and getattr(self,'seal_key',None)!=s.model.seal_serial:
            from .plate_seal import label_texture
            self._texture('sealPattern',label_texture(s.model.seal_serial))
            self.seal_key=s.model.seal_serial
        self.objects.get('sealPattern',self.objects['symbols']).use(5)
        self.objects.get("heights",self.objects["symbols"]).use(3)
        if s.model is not None:
            from .plate_relief import strap_roughness
            pr["strapRoughness"].value = strap_roughness(p)
            pr["windowMM"].value = (*s.model.minimum,*s.model.step)
            pr["blockers"].value = (s.dim[0],s.model.crest,s.model.stride,float(s.model.transparent))
        pr['rows'].write(frame.view.rows())
        pr['eye'].value = tuple(-x for x in frame.view.rotation[1])
        pr['flags'].value = (float(frame.textured),float(frame.wire),float(frame.annotations))
        from ..training.plate_scene_profile import has_v8_effects
        from .plate_optics import base_light
        color,mix = base_light(p.night_light_warmth,p.night_light_strength)
        pr['baseLight'].value = (*color,mix if has_v8_effects(p) else -1.)
        pr['properties'].value = (-1.-p.night_strength if s.model else p.dark_relief_strength, .01*p.gloss,
                                  .01*max(p.wet_plate,p.plate_ice,p.plate_frost),
                                  p.night_light_warmth if s.model else .01*p.mud_water)
        channels = 0 if s.coating is None else s.coating.shape[2]-2
        pr['film'].value = (channels,p.night_light_strength,p.strap_height)
        for i,key in enumerate(('source','target','lamp')):
            packed = np.zeros((pr[key].array_length,4),'f')
            for j,row in enumerate(s.lights):
                packed[j] = (*row[i],row[i+3])
            pr[key].write(packed)
            self.packed[key] = packed
        pr['fixture'].write(housing_packed(s.lights))
        self.packed['fixture']=housing_packed(s.lights)
        kinds = dict(plate=0,band=1 if p.strap_material=='black' else 2,mud=3,snow=4,slush=5)
        self.ctx.disable(self.gl.CULL_FACE)
        self.ctx.enable(self.gl.DEPTH_TEST)
        self.ctx.depth_func = '>='
        try:
            for i,(kind,mesh) in enumerate(items):
                pr['part'].value = kinds[kind]
                if kinds[kind] == 2:
                    self.ctx.enable(self.gl.BLEND)
                    self.ctx.blend_func = self.gl.SRC_ALPHA,self.gl.ONE_MINUS_SRC_ALPHA
                self.objects[i,'draw'].render(self.gl.TRIANGLES,vertices=mesh.faces.size)
                if kinds[kind] == 2:
                    self.ctx.disable(self.gl.BLEND)
            # Even an exactly edge-on, zero-thickness plate has a perimeter.
            pr['part'].value = 6
            self.objects[0,'border'].render(self.gl.LINE_LOOP,vertices=self.counts[0])
            if frame.wire or not frame.textured:
                self.objects[0,'wire'].render(self.gl.LINES,vertices=self.counts[1])
        finally:
            self.ctx.disable(self.gl.BLEND | self.gl.DEPTH_TEST)
            self.ctx.depth_func = '<'
        output = self.objects['rgb']
        if s.gpu_air and frame.textured:
            if self.air_pass is None:
                from .gpu_air import AirPass
                self.air_pass = AirPass(self)
            output = self.air_pass.draw(frame)
        issued = now()
        pixels = gpu._read(output)
        ended = now()
        s.stats['reads'] += 1
        s.stats['read_bytes'] += pixels.nbytes
        s.stats.update(upload_ms=(prepared-started)*1000,issue_ms=(issued-prepared)*1000,
                       read_ms=(ended-issued)*1000)
        return pixels

    def close(self):
        self.gpu._check()
        self.air_layers = ()
        self.air_pass = None
        self.blocker_model = None
        for key in list(self.objects)[::-1]:
            self._drop(key)
        self.program.release()
        self.mesh_keys.clear()
