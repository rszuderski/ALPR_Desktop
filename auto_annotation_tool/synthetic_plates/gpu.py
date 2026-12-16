"""Bounded, thread-owned OpenGL rasterizer and offscreen viewport (no Tk/CUDA).

Source paths use even/odd fill, including holes. All images use a top-down
logical pixel grid: OpenGL row zero is deliberately logical row zero too.
Readbacks therefore need no flip. No model or class-ID interpolation occurs.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib.metadata
import threading
import time
import numpy as np
import cv2

VERSION = 'pl_opengl_v1'
MAX_BYTES = 96 * 1024**2

VERTEX = '''#version 330
in vec2 vertex;
uniform vec2 size;
void main() { gl_Position=vec4((vertex+vec2(.5))/size*2.-1.,0.,1.); }
'''
TRI_VERTEX = '''#version 330
in vec2 vertex;
uniform vec2 size;
uniform mat3 forward_map;
void main() {
    vec3 q=forward_map*vec3(vertex,1.);
    gl_Position=vec4((q.xy/q.z+vec2(.5))/size*2.-1.,0.,1.);
}
'''
TRI_FRAGMENT = '''#version 330
uniform vec3 ink;
layout(location=0) out vec4 color;
layout(location=1) out vec4 mask;
void main() { color=vec4(ink,1.); mask=vec4(1.); }
'''


def triangulate(paths):
    """Even/odd rings: separate islands, holes, and islands inside holes."""
    import mapbox_earcut
    rings=[np.asarray(p,dtype='float32') for p in paths if len(p)>=3]
    areas=[abs(cv2.contourArea(p)) for p in rings];parents=[]
    for i,ring in enumerate(rings):
        containers=[j for j,other in enumerate(rings) if areas[j]>areas[i] and cv2.pointPolygonTest(other,tuple(map(float,ring[0])),False)>0]
        parents.append(min(containers,key=lambda j:areas[j]) if containers else None)
    def depth(i):return 0 if parents[i] is None else 1+depth(parents[i])
    triangles=[]
    for i,ring in enumerate(rings):
        if depth(i)%2:continue
        group=[ring]+[rings[j] for j in range(len(rings)) if parents[j]==i]
        vertices=np.concatenate(group);ends=np.cumsum([len(p) for p in group],dtype=np.uint32)
        indices=mapbox_earcut.triangulate_float32(vertices,ends)
        triangles.extend(vertices[indices])
    return np.asarray(triangles,dtype='f4').reshape(-1,2)
PATH = '''#version 330
uniform sampler2D edges;
uniform int first_edge;
uniform int edge_count;
uniform mat3 inverse_map;
uniform vec3 ink;
uniform int coverage_samples;
layout(location=0) out vec4 color;
layout(location=1) out vec4 mask;
bool contains(vec2 p) {
    bool inside=false;
    for (int i=0;i<edge_count;i++) {
        vec4 e=texelFetch(edges,ivec2(first_edge+i,0),0);
        if ((e.y>p.y)!=(e.w>p.y)) {
            float hit=e.x+(p.y-e.y)*(e.z-e.x)/(e.w-e.y);
            if (p.x<hit) inside=!inside;
        }
    }
    return inside;
}
void main() {
    float c=0.;
    for (int y=0;y<coverage_samples;y++) for (int x=0;x<coverage_samples;x++) {
        vec2 p=gl_FragCoord.xy-vec2(.5)+(vec2(x,y)+.5)/float(coverage_samples)-.5;
        vec3 q=inverse_map*vec3(p,1.);
        c+=contains(q.xy/q.z)?1.:0.;
    }
    c/=float(coverage_samples*coverage_samples);
    if(c==0.) discard;
    color=vec4(ink*c,c); mask=vec4(c);
}
'''
REDUCE = '''#version 330
uniform sampler2D source;
uniform int factor;
out vec4 color;
void main() {
    ivec2 origin=ivec2(gl_FragCoord.xy)*factor;
    vec4 sum=vec4(0.);
    for(int y=0;y<factor;y++) for(int x=0;x<factor;x++)
        sum+=texelFetch(source,origin+ivec2(x,y),0);
    color=sum/float(factor*factor);
}
'''
VIEW = '''#version 330
uniform sampler2D source;
uniform vec2 origin;
uniform float zoom;
uniform bool pixels;
uniform vec3 background;
out vec4 color;
void main() {
    vec2 p=(gl_FragCoord.xy-origin)/zoom;
    vec2 extent=vec2(textureSize(source,0));
    if(any(lessThan(p,vec2(0.)))||any(greaterThanEqual(p,extent))) { color=vec4(background,1.);return; }
    color=pixels?texelFetch(source,ivec2(p),0):texture(source,p/extent);
}
'''
WARP = '''#version 330
uniform sampler2D source;
uniform mat3 inverse_map;
uniform float source_scale;
uniform vec2 logical_size;
uniform float curve;
uniform vec4 border;
out vec4 color;
vec4 get_pixel(ivec2 p) {
    ivec2 n=textureSize(source,0);
    return any(lessThan(p,ivec2(0)))||any(greaterThanEqual(p,n))?border:texelFetch(source,p,0);
}
void main() {
    vec3 q=inverse_map*vec3(gl_FragCoord.xy-vec2(.5),1.);
    vec2 p=q.xy/q.z;
    if(curve>.001) {
        float gain=clamp(curve/2.,0.,1.);
        vec2 c=(logical_size-1.)*.5;
        float nx=(p.x-c.x)/max(1.,c.x);
        float bulge=clamp(1.-nx*nx,0.,1.);
        float sx=1.+bulge*(.020+.055*gain)*gain;
        float sy=1.+bulge*(.045+.105*gain)*gain;
        float roll=nx*abs(nx)*(.010+.026*gain)*logical_size.x*gain;
        p=vec2(c.x+((p.x-c.x)-roll)/sx,c.y+(p.y-c.y)/sy);
    }
    p=p*source_scale+(source_scale-1.)*.5;
    // Same 1/32 interpolation phases as OpenCV's INTER_LINEAR tables.
    p=floor(p*32.+.5)/32.; ivec2 lo=ivec2(floor(p));vec2 f=fract(p);
    color=mix(mix(get_pixel(lo),get_pixel(lo+ivec2(1,0)),f.x),
              mix(get_pixel(lo+ivec2(0,1)),get_pixel(lo+ivec2(1,1)),f.x),f.y);
}
'''


def hardware_renderer(vendor, renderer):
    name=(vendor+' '+renderer).lower()
    return not any(x in name for x in ('llvmpipe','softpipe','software','swiftshader','gdi generic','microsoft basic'))


class OpenGLRenderer:
    """One context per worker lifetime; fixed budget, reusable textures/programs."""
    kind='gpu'

    def __init__(self):
        # On hybrid Windows hosts WGL can select the integrated device before
        # CUDA is loaded. Give Optimus the same hint as the main Tk process.
        # This only loads the system driver. No CUDA context or OS preference.
        import sys
        if sys.platform == "win32":
            import ctypes
            try:
                self._driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
            except OSError:
                self._driver = None
        import moderngl
        self.gl=moderngl;self.owner=threading.get_ident();self.targets={};self.scenes=OrderedDict()
        self.closed=False;self.allocated_bytes=0;self.peak_bytes=0;self.timings={};self.multisample=None
        start=time.perf_counter();self.ctx=moderngl.create_standalone_context(require=330)
        info=self.ctx.info
        if not hardware_renderer(info['GL_VENDOR'],info['GL_RENDERER']):
            self.ctx.release();raise RuntimeError('OpenGL działa programowo. Dostępny jest renderer CPU.')
        self.description=dict(kind='gpu',name=info['GL_RENDERER'],vendor=info['GL_VENDOR'],
            version=VERSION,api=info['GL_VERSION'],library=moderngl.__version__,
            mask_sampling='per-character coverage; never class IDs',effects='CPU native material + OpenGL rain optics and geometry')
        self.description['dependencies']={name:importlib.metadata.version(name) for name in ('moderngl','glcontext','mapbox-earcut')}
        if 'nvidia' in info['GL_VENDOR'].lower():
            from ..training.resource_monitor import sample_system_gpu_memory
            for device in sample_system_gpu_memory().get('devices',[]):
                if device.get('available') and device['name'].lower() in info['GL_RENDERER'].lower() and device['free_mib']<352:
                    self.ctx.release();raise MemoryError('Za mało wolnego VRAM na bufory i rezerwę. Wybierz CPU lub zakończ trening.')
        self.max_texture=min(16384,info['GL_MAX_TEXTURE_SIZE'])
        self.programs={name:self.ctx.program(vertex_shader=VERTEX,fragment_shader=frag)
                       for name,frag in [('path',PATH),('reduce',REDUCE),('view',VIEW),('warp',WARP)]}
        self.vbo=self.ctx.buffer(reserve=4*2*4)
        self.vaos={name:self.ctx.vertex_array(prog,[(self.vbo,'2f','vertex')]) for name,prog in self.programs.items()}
        self.tri_program=self.ctx.program(vertex_shader=TRI_VERTEX,fragment_shader=TRI_FRAGMENT)
        self.timings['context_ms']=(time.perf_counter()-start)*1000

    def _check(self):
        if self.closed or threading.get_ident()!=self.owner:raise RuntimeError('Kontekst GPU wymaga własnego aktywnego wątku.')
        if getattr(self,'training_active',lambda:False)():raise RuntimeError('Trwa trening. Generator GPU wstrzymany; wybierz CPU albo zakończ trening.')

    def _target(self,name,size,components=3,dtype='f1'):
        self._check();size=tuple(map(int,size));key=(size,components,dtype)
        old=self.targets.get(name)
        if old and old[0]==key:return old[1],old[2]
        if min(size)<1 or max(size)>self.max_texture or size[0]*size[1]>8_388_608:
            raise ValueError('Za duży bufor GPU. Zmniejsz obszar lub supersampling.')
        required=size[0]*size[1]*components*(4 if dtype=='f4' else 1)
        old_size=old[3] if old else 0
        if self.allocated_bytes-old_size+required>MAX_BYTES:
            raise MemoryError('Limit buforów GPU 96 MiB. Zmniejsz obszar lub supersampling.')
        if old:
            old[2].release();old[1].release();self.allocated_bytes-=old_size;self.targets.pop(name)
        texture=self.ctx.texture(size,components,dtype=dtype)
        texture.filter=(self.gl.LINEAR,self.gl.LINEAR);texture.repeat_x=False;texture.repeat_y=False
        fbo=self.ctx.framebuffer([texture]);self.targets[name]=(key,texture,fbo,required)
        self.allocated_bytes+=required;self.peak_bytes=max(self.peak_bytes,self.allocated_bytes)
        return texture,fbo

    def _quad(self,program,size,bounds=None):
        w,h=size;x1,y1,x2,y2=bounds if bounds is not None else (-.5,-.5,w-.5,h-.5)
        self.programs[program]['size'].value=(float(w),float(h))
        self.vbo.write(np.array([[x1,y1],[x2,y1],[x1,y2],[x2,y2]],dtype='f4').tobytes())
        self.vaos[program].render(self.gl.TRIANGLE_STRIP)

    def _read(self, texture, *, framebuffer=None, viewport=None, attachment=0):
        """One owned NumPy allocation. Read only the occupied region of small meshes."""
        start = time.perf_counter()
        width, height = texture.size if viewport is None else viewport[2:]
        result = np.empty((height, width, texture.components),
                          dtype=np.float32 if texture.dtype == 'f4' else np.uint8)
        if viewport is None:
            texture.read_into(result, alignment=1)
        else:
            framebuffer.read_into(result, viewport=viewport, components=texture.components,
                                  attachment=attachment, dtype=texture.dtype, alignment=1)
        self.timings["readbacks"] = self.timings.get("readbacks", 0) + 1
        self.timings["readback_bytes"] = self.timings.get("readback_bytes", 0) + result.nbytes
        self.timings['readback_ms']=self.timings.get('readback_ms',0)+(time.perf_counter()-start)*1000
        return result[:,:,0] if texture.components==1 else result

    def _scene(self,sample):
        from .render import _paint_vector_scene
        ref=sample.reference
        key=(ref['text'],ref['category'],ref.get('geometry_id'),ref.get('glyph_version'),ref.get('eu_symbol',{}).get('version'))
        if key in self.scenes:self.scenes.move_to_end(key);return self.scenes[key]
        commands=[];edges=[];triangles=[]
        def paint(contours,color=None,*,millimetres=False,offset=(0,0),coverage=False):
            paths=[(np.asarray(p,dtype=float)+offset)*(4 if millimetres else 1) for p in contours]
            first=len(edges)
            for path in paths:edges.extend(np.column_stack((path,np.roll(path,-1,axis=0))).tolist())
            start=len(triangles)
            if not coverage:triangles.extend(triangulate(paths))
            commands.append(dict(first=first,count=len(edges)-first,points=np.concatenate(paths),color=color,coverage=coverage,glyph=None,
                tri_first=start,tri_count=len(triangles)-start))
            return len(commands)-1
        indices=_paint_vector_scene(sample,paint)
        for i,index in enumerate(indices):commands[index]['glyph']=i
        if len(edges)>self.max_texture:raise ValueError('Za dużo krawędzi w scenie GPU.')
        data=np.asarray(edges,dtype='f4');texture=self.ctx.texture((len(edges),1),4,data.tobytes(),dtype='f4')
        vbo=self.ctx.buffer(np.asarray(triangles,dtype='f4').tobytes())
        vao=self.ctx.vertex_array(self.tri_program,[(vbo,'2f','vertex')])
        self.scenes[key]=(texture,commands,vbo,vao)
        while len(self.scenes)>3:
            old=self.scenes.popitem(last=False)[1]
            for resource in (old[3],old[2],old[0]):resource.release()
        return self.scenes[key]

    def vector(self,sample,size,matrix,*,masks=True,target='vector',background=(0,0,0),antialias=False):
        """Rasterize source paths directly onto this grid; no source bitmap."""
        self._check();start=time.perf_counter();size=tuple(map(int,size))
        texture,fbo=self._target(target,size);resolve=fbo
        if antialias and not masks:
            samples=min(4,self.ctx.max_samples)
            key=(size,samples)
            if self.multisample is None or self.multisample[0]!=key:
                old=self.multisample;required=size[0]*size[1]*4*samples
                if self.allocated_bytes-(old[3] if old else 0)+required>MAX_BYTES:raise MemoryError('Za duży podgląd GPU z antyaliasingiem.')
                if old:old[2].release();old[1].release();self.allocated_bytes-=old[3]
                rb=self.ctx.renderbuffer(size,components=3,samples=samples)
                mf=self.ctx.framebuffer([rb]);self.multisample=(key,rb,mf,required)
                self.allocated_bytes+=required;self.peak_bytes=max(self.peak_bytes,self.allocated_bytes)
            fbo=self.multisample[2]
        fbo.use();fbo.clear(*(v/255 for v in background))
        edges,commands,_,tri_vao=self._scene(sample);edges.use(0)
        p=self.programs['path'];p['edges'].value=0
        p['inverse_map'].write(np.linalg.inv(matrix).astype('f4').T.tobytes())
        tri=self.tri_program;tri['size'].value=tuple(map(float,size));tri['forward_map'].write(np.asarray(matrix,dtype='f4').T.tobytes())
        self.ctx.enable(self.gl.BLEND);self.ctx.blend_func=self.gl.ONE,self.gl.ONE_MINUS_SRC_ALPHA
        mask_textures=[]
        for cmd in commands:
            glyph=cmd['glyph'];attached=None
            if masks and glyph is not None:
                mask,mfbo=self._target('mask'+str(glyph),size,1);mfbo.use();mfbo.clear(0)
                attached=self.ctx.framebuffer([texture,mask]);attached.use();mask_textures.append(mask)
            else:fbo.use()
            if cmd['coverage']:
                points=np.column_stack((cmd['points'],np.ones(len(cmd['points']))))@np.asarray(matrix).T
                points=points[:,:2]/points[:,2,None];lo=points.min(0)-1;hi=points.max(0)+1
                p['first_edge'].value=cmd['first'];p['edge_count'].value=cmd['count']
                p['ink'].value=tuple(float(v)/255 for v in cmd['color']);p['coverage_samples'].value=4
                self._quad('path',size,(*lo,*hi))
            else:
                tri['ink'].value=tuple(float(v)/255 for v in cmd['color'])
                tri_vao.render(self.gl.TRIANGLES,vertices=cmd['tri_count'],first=cmd['tri_first'])
            if attached:attached.release()
        self.ctx.disable(self.gl.BLEND)
        if fbo is not resolve:self.ctx.copy_framebuffer(resolve,fbo)
        self.ctx.finish()
        self.timings['vector_ms']=(time.perf_counter()-start)*1000
        return texture,mask_textures

    def reduce(self,source,factor,*,name='reduced'):
        factor=int(factor)
        if factor==1:return source
        texture,fbo=self._target(name,(source.width//factor,source.height//factor),source.components,source.dtype)
        fbo.use();source.use(0);p=self.programs['reduce'];p['source'].value=0;p['factor'].value=factor
        self._quad('reduce',texture.size);return texture

    def raster_mesh(self, mesh, dimensions, shape, *, check_faces=False, distance=3.5):
        self._check()
        if not hasattr(self, "_mesh_pass"):
            from .gpu_mesh import MeshPass
            self._mesh_pass = MeshPass(self)
        return self._mesh_pass.draw(mesh, dimensions, shape, check_faces, distance)

    def lens(self, *args):
        from .gpu_lens import render
        return render(self, *args)

    def photo_particles(self, image, rows, scene_z, *, physical=False):
        self._check()
        if not hasattr(self, '_photo_pass'):
            from types import SimpleNamespace
            from .gpu_view import SurfaceView
            self._photo_pass = SurfaceView(SimpleNamespace(backend=self,
                stats=dict(uploads=0,upload_bytes=0)))
        from .gpu_air import photo_particles
        return photo_particles(self._photo_pass,image,rows,scene_z,physical=physical)

    def photo_volume(self, image, material, depths, lights, sky, gain, far, distance, rows, scene_z):
        self._check()
        if not hasattr(self, '_photo_pass'):
            from types import SimpleNamespace
            from .gpu_view import SurfaceView
            self._photo_pass = SurfaceView(SimpleNamespace(backend=self,
                stats=dict(uploads=0,upload_bytes=0)))
        if self._photo_pass.air_pass is None:
            from .gpu_air import AirPass
            self._photo_pass.air_pass = AirPass(self._photo_pass)
        return self._photo_pass.air_pass.photo(image,material,depths,lights,sky,gain,far,distance,rows,scene_z)

    def photo_depths(self,sigma,lights):
        self._check()
        if not hasattr(self,'_photo_pass'):
            from types import SimpleNamespace
            from .gpu_view import SurfaceView
            self._photo_pass=SurfaceView(SimpleNamespace(backend=self,stats=dict(uploads=0,upload_bytes=0)))
        if self._photo_pass.air_pass is None:
            from .gpu_air import AirPass
            self._photo_pass.air_pass=AirPass(self._photo_pass)
        return self._photo_pass.air_pass.photo_depths(sigma,lights)

    def clean(self,sample,scale):
        self.timings['readback_ms']=0
        w,h=sample.reference['image_preparation']['output_size']
        lift=np.array([[scale,0,(scale-1)/2],[0,scale,(scale-1)/2],[0,0,1.]])
        texture,masks=self.vector(sample,(w*scale,h*scale),lift@np.asarray(sample.reference['image_preparation']['source_to_crop']))
        high=self._read(texture);high_masks=[self._read(m) for m in masks]
        low=self._read(self.reduce(texture,scale));low_masks=[self._read(self.reduce(m,scale,name='reduced_mask')) for m in masks]
        return low,low_masks,high,high_masks

    def warp(self,array,geometry,output_size,*,scale=1,border=0):
        """Shared recorded homography + existing inverse cylindrical sample field."""
        array=np.ascontiguousarray(array);c=1 if array.ndim==2 else array.shape[2]
        dtype='f4' if array.dtype==np.float32 else 'f1'
        source,_=self._target('warp_source',array.shape[1::-1],c,dtype);source.write(array.tobytes(),alignment=1)
        texture,fbo=self._target('warp_output',output_size,c,dtype);fbo.use();source.use(0)
        w,h=geometry['output_size'];ow,oh=output_size
        lift=np.array([[ow/w,0,(ow/w-1)/2],[0,oh/h,(oh/h-1)/2],[0,0,1.]])
        p=self.programs['warp'];p['source'].value=0
        p['inverse_map'].write(np.linalg.inv(lift@np.asarray(geometry['matrix'])).astype('f4').T.tobytes())
        p['source_scale'].value=float(scale);p['logical_size'].value=tuple(map(float,geometry['input_size']))
        p['curve'].value=float(geometry.get('deferred_curve_strength',0))
        color=[float(border)]*4 if np.isscalar(border) else list(border)+[0]
        p['border'].value=tuple(v/(255 if dtype=='f1' else 1) for v in color)
        self._quad('warp',output_size);return self._read(texture)

    def viewport(self,sample,size,origin,zoom,*,mode='smooth',physical=False,background=(34,39,35)):
        """GPU viewport into a bounded buffer; Tk only copies this final raster."""
        start=time.perf_counter();self.timings['readback_ms']=0
        if mode=='vector':
            if sample.reference.get('geometry'):raise ValueError('Widok wektorowy pokazuje czysty wzorzec. Efekt oglądaj w trybach MZ.')
            base=np.eye(3) if physical else np.asarray(sample.reference['image_preparation']['source_to_crop'])
            matrix=np.array([[zoom,0,origin[0]+(zoom-1)/2],[0,zoom,origin[1]+(zoom-1)/2],[0,0,1.]])@base
            # Hardware multisample coverage, at viewport resolution. No MZ
            # bitmap enlargement and no extra full-size source/readback.
            texture,_=self.vector(sample,size,matrix,masks=False,target='view_vector',background=background,antialias=True)
            result=self._read(texture)
        else:
            source,_=self._target('view_source',sample.image.shape[1::-1]);source.write(sample.image.tobytes(),alignment=1)
            texture,fbo=self._target('view',size);fbo.use();source.use(0)
            p=self.programs['view'];p['source'].value=0;p['origin'].value=tuple(map(float,origin));p['zoom'].value=float(zoom)
            p['pixels'].value=mode=='pixels';p['background'].value=tuple(v/255 for v in background)
            self._quad('view',size);result=self._read(texture)
        self.timings['viewport_ms']=(time.perf_counter()-start)*1000
        return result

    def close(self):
        if self.closed:return
        if threading.get_ident()!=self.owner:raise RuntimeError('Zwolnij GPU w jego własnym wątku.')
        if hasattr(self, "_mesh_pass"):
            self._mesh_pass.close()
        if hasattr(self, "_photo_pass"):
            self._photo_pass.close()
        for _,texture,fbo,_ in self.targets.values():fbo.release();texture.release()
        for texture,_,vbo,vao in self.scenes.values():vao.release();vbo.release();texture.release()
        if self.multisample:self.multisample[2].release();self.multisample[1].release()
        for vao in self.vaos.values():vao.release()
        for program in self.programs.values():program.release()
        self.tri_program.release();self.vbo.release();self.ctx.release();self.closed=True;self.allocated_bytes=0
