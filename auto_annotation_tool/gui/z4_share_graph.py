"""Small analytic ring pass on the generator's own GL worker and texture pool."""
import math

from PIL import Image, ImageDraw

FRAGMENT = """#version 330
out vec4 outColor;
uniform vec3 paper;
uniform vec4 rear;
uniform vec4 front;
uniform vec3 categories[3];
uniform vec3 variants[5];
uniform vec3 totals;
uniform float local[5];
uniform float phase;
const float tau=6.28318530718;

vec3 layer(vec3 base, vec4 circle, bool child) {
    vec2 delta = gl_FragCoord.xy-circle.xy;
    float radius = circle.z;
    float distancePx=length(delta);
    if (radius<1. || distancePx>radius+1.) return base;
    float turn = fract((atan(delta.y,delta.x)-circle.w)/tau);
    float start=0.;
    vec3 fill=paper;
    for (int i=0; i<(child?5:3); ++i) {
        float end=child?local[i]:totals[i];
        if (turn<end) {
            vec3 ink=child?variants[i]:categories[i];
            float edge=min(turn-start,end-turn)*tau*distancePx;
            float line=end-start>.999999 ? 1. : smoothstep(0.,1.4,edge);
            fill=mix(paper,ink,line);
            break;
        }
        start=end;
    }
    if (!child) {
        float grey=dot(fill,vec3(.2126,.7152,.0722));
        fill=mix(fill,mix(vec3(grey),paper,.79),phase);
    }
    float outer=1.-smoothstep(radius-.8,radius+.45,distancePx);
    float inner=smoothstep(radius*.54-.65,radius*.54+.65,distancePx);
    return mix(base,mix(paper,fill,inner),outer*(child?phase:1.));
}
void main() {
    vec3 back=layer(paper,rear,false);
    outColor=vec4(layer(back,front,true),1.);
}
"""


def _ends(values,count):
    acc=0
    result=[]
    for n in values:
        acc+=n
        result.append(acc/10000.)
    return tuple(result+[1.]*(count-len(result)))


def draw(backend,size,bg,colors,back,front,global_values,local_values,phase):
    """Pure display task. Never call Tk or alter the procedural source here."""
    if backend is None or backend.kind=='cpu':
        return _software(size,bg,colors,back,front,global_values,local_values,phase)
    from ..synthetic_plates.gpu import VERTEX
    backend._check()
    key='pz1_shares'
    if key not in backend.programs:
        program=backend.ctx.program(vertex_shader=VERTEX,fragment_shader=FRAGMENT)
        backend.programs[key]=program
        backend.vaos[key]=backend.ctx.vertex_array(program,[(backend.vbo,'2f','vertex')])
    program=backend.programs[key]
    texture,framebuffer=backend._target(key,size)
    framebuffer.use()
    backend.ctx.disable(backend.gl.DEPTH_TEST | backend.gl.BLEND | backend.gl.CULL_FACE)
    backend.ctx.viewport=(0,0,*size)
    def rgb(t):
        return tuple(v/255. for v in t)
    program['paper'].value=rgb(bg)
    program['rear'].value=back
    program['front'].value=front
    program['categories'].value=[rgb(t) for t in colors[:3]]
    program['variants'].value=[rgb(t) for t in colors[:5]]
    program['totals'].value=_ends(global_values,3)
    program['local'].value=_ends(local_values,5)
    program['phase'].value=phase
    backend._quad(key,size)
    return Image.fromarray(backend._read(texture))


def _software(size,bg,colors,back,front,global_values,local_values,phase):
    # Honor an explicit CPU selection and the brief period before GL is ready.
    image=Image.new("RGB",size,bg)
    def layer(img,circle,values,fade):
        x,y,r,origin=circle
        if r<1:return
        pen=ImageDraw.Draw(img)
        start=math.degrees(origin)
        for value,color in zip(values,colors):
            if not value:continue
            end=start+360*value/10000
            grey=sum(color)/3
            fill=tuple(round(c*(1-fade)+fade*(.21*grey+.79*b)) for c,b in zip(color,bg))
            pen.pieslice((x-r,y-r,x+r,y+r),start,end,fill=fill,outline=bg if value<10000 else None)
            start=end
        r*=.54
        pen.ellipse((x-r,y-r,x+r,y+r),fill=bg)
    layer(image,back,global_values,phase)
    if phase:
        other=image.copy()
        layer(other,front,local_values,0.)
        image=Image.blend(image,other,phase)
    return image
