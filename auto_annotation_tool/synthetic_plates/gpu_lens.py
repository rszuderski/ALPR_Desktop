"""GL 3.3 optical stage of the existing procedural rain model.

The CPU supplies the *same* percentile-normalized front/back surfaces, the
photometric light field, and OpenCV's native Gaussian kernels. Three passes
trace the two interfaces, blur the two ray colors, and combine the glints.
All intermediate attachments live in the generator's bounded target pool.
"""
import math
import cv2
import numpy as np

COMMON = """#version 330
ivec2 mirror101(ivec2 p, ivec2 dim) {
    ivec2 end = dim - 1;
    return end - abs((abs(p) % (2 * end)) - end);
}
// Match OpenCV INTER_LINEAR's 5-bit coordinate table, including ties.
vec4 sample32(sampler2D tex, vec2 p, ivec2 dim, int layer) {
    vec2 q = roundEven(p * 32.0) / 32.0;
    ivec2 i = ivec2(floor(q)), off = ivec2(0, layer * dim.y);
    vec2 f = fract(q);
    vec4 a = texelFetch(tex, mirror101(i, dim) + off, 0);
    vec4 b = texelFetch(tex, mirror101(i + ivec2(1,0), dim) + off, 0);
    vec4 c = texelFetch(tex, mirror101(i + ivec2(0,1), dim) + off, 0);
    vec4 d = texelFetch(tex, mirror101(i + ivec2(1), dim) + off, 0);
    return mix(mix(a,b,f.x), mix(c,d,f.x), f.y);
}
vec3 byteSample(sampler2D tex, vec2 p) {
    return floor(sample32(tex, p, textureSize(tex,0), 0).rgb * 255.0 + .50002);
}
"""
RAYS = COMMON + """
uniform sampler2D image0, normals, back, surface, environment0, field, bounce;
uniform float lensPower, alpha, power, span, attenuation;
uniform vec2 direction;
uniform vec3 light;
layout(location=0) out vec4 baseColor;
layout(location=1) out vec4 primary;
layout(location=2) out vec4 reflected;
layout(location=3) out vec4 weights;

vec3 bend(vec3 i, vec3 n, float eta) {
    float dp = dot(i,n), c = clamp(-dp,-1.,1.);
    float k = 1. - eta*eta*(1.-c*c);
    vec3 ray = k < 0. ? i - 2.*dp*n : eta*i + (eta*c-sqrt(k))*n;
    return ray / (length(ray)+1e-6);
}
void main() {
    ivec2 ip = ivec2(gl_FragCoord.xy), dim = textureSize(image0,0);
    vec2 p = vec2(ip);
    vec4 n = texelFetch(normals,ip,0), s = texelFetch(surface,ip,0);
    float t = s.x, rim = s.y, lens = s.z, gate = texelFetch(field,ip,0).w;
    float visibility = .48 + .52*alpha;
    float gain = clamp(.16 + t*(.84+.36*lensPower), 0., 1.);
    float d = 1.6 + 22.*lensPower;
    vec3 insideRay = bend(vec3(0,0,1), -n.xyz, 1./1.333);
    vec2 offset = (insideRay.xy/max(abs(insideRay.z),.12)) * (d*(.34+1.45*t)*gain);
    vec3 outRay = bend(insideRay, sample32(back,p+offset,dim,0).xyz, 1.333);
    vec2 shift = offset + (outRay.xy/max(abs(outRay.z),.12)) * (d*(.42+1.08*t)*gain);
    float chroma = .018+.026*lensPower;
    primary = vec4(byteSample(image0,p+shift),1.);
    vec3 distorted = vec3(byteSample(image0,p+shift*(1.+chroma)).r, primary.g,
                          byteSample(image0,p+shift*(1.-chroma)).b);
    float glass = clamp((t*(.026+.255*alpha)+t*lensPower*(.085+.295*alpha))*visibility,0.,.68);
    vec3 value = mix(round(texelFetch(image0,ip,0).rgb*255.),distorted,glass);
    float nl = clamp(dot(n.xyz,light),0.,1.);
    vec3 h = light + vec3(0,0,1);
    float nh = clamp(dot(n.xyz,h)/(length(h)+1e-6),0.,1.);
    float fresnel = clamp(.02+.98*pow(max(0.,1.-n.z),5.),0.,1.);
    float front = clamp(nl*.74+fresnel*.38,0.,1.);
    vec3 env = byteSample(environment0,p-n.xy*d*.52*gain);
    vec3 micro = byteSample(image0,p+n.xy*d*(.82+.72*lensPower)*gain);
    vec3 plate = vec3(0.);
    if (power > .001 && lensPower > .001) {
        vec3 total = vec3(0.), peak = vec3(0.);
        float sum = 0.;
        const float ratios[6] = float[6](0.,.18,.36,.58,.82,1.);
        for (int j=0; j<6; ++j) {
            float r = ratios[j], distance0 = 1.+span*r, a = distance0/attenuation;
            vec2 samplePoint = p-direction*distance0;
            float w = (1.-.08*r)*(.42+.58*sample32(field,samplePoint,dim,0).w)/(1.+a*a);
            vec3 src = sample32(bounce,samplePoint,dim,j).rgb;
            total += src*w;
            peak = max(peak,src*min(w*2.35,1.));
            sum += w;
        }
        plate = clamp(total/max(sum,1e-6)*.52+peak*.92,0.,255.);
        env = mix(env,plate,.44);
        micro = mix(micro,plate,.46);
    }
    reflected = vec4(env,1.);
    float angle = clamp(fresnel*.66+rim*.30+pow(nh,15.+18.*lensPower)*.48+(1.-nl)*.16,0.,1.);
    value = mix(value,env,clamp(angle*t*(.10+.65*lensPower)*visibility*(.44+.56*gate),0.,.80));
    value = mix(value,micro,clamp((rim*.42+fresnel*.30+n.w*.22)*t*lensPower*(.16+.52*alpha)*visibility*(.54+.46*gate),0.,.64));
    if (power > .001 && lensPower > .001)
        value = mix(value,plate,clamp((t*.22+rim*.20+n.w*.12)*lensPower*power*visibility*(.28+.72*gate),0.,.36));
    baseColor = vec4(value,front);
    float spec = clamp((pow(nh,12.+24.*lensPower)*1.18+front*.26+n.w*.12)*rim*lens*lensPower*(.22+.86*power)*gate,0.,.95);
    float direct = clamp(gate*lens*lensPower*(.10+.72*power)*(.42+.58*front),0.,.42);
    weights = vec4(spec,s.w,texelFetch(back,ip,0).w,direct);
}
"""
BLUR = COMMON + """
uniform sampler2D rayA, rayB;
uniform vec2 kernel[10];
uniform int radius;
void convolve(ivec2 axis, out vec3 a, out vec3 b) {
    ivec2 p=ivec2(gl_FragCoord.xy), dim=textureSize(rayA,0);
    a=texelFetch(rayA,p,0).rgb*kernel[0].x;
    b=texelFetch(rayB,p,0).rgb*kernel[0].y;
    for(int i=1;i<=radius;++i) {
        ivec2 l=mirror101(p-i*axis,dim), r=mirror101(p+i*axis,dim);
        a+=(texelFetch(rayA,l,0).rgb+texelFetch(rayA,r,0).rgb)*kernel[i].x;
        b+=(texelFetch(rayB,l,0).rgb+texelFetch(rayB,r,0).rgb)*kernel[i].y;
    }
}
"""
HORIZONTAL = BLUR + """
layout(location=0) out vec3 a;
layout(location=1) out vec3 b;
void main(){ convolve(ivec2(1,0),a,b); }
"""
COMPOSE = BLUR + """
uniform sampler2D material, weights0, field;
uniform float power, lensPower;
out vec3 result;
void main() {
    vec3 a,b;
    convolve(ivec2(0,1),a,b);
    ivec2 p=ivec2(gl_FragCoord.xy);
    vec4 value=texelFetch(material,p,0);
    vec4 w=texelFetch(weights0,p,0);
    vec4 source=texelFetch(field,p,0);
    vec3 ref=clamp(b*(1.+.08*value.w)+source.rgb*(.025+.080*power)*source.w,0.,255.);
    vec3 thru=clamp(a+source.rgb*w.w,0.,255.);
    vec3 glint=clamp(ref*(.74-.12*power)+source.rgb*(.18+.16*power)*source.w,0.,255.);
    vec3 color=mix(value.rgb,glint,w.x*(.68+.28*lensPower));
    color=mix(color,mix(ref,thru,.18),w.y*.58);
    color=mix(color,min(thru+ref*(.10+.08*power),vec3(255.)),w.z*.48);
    result=floor(clamp(color,0.,255.))/255.;
}
"""


def _kernel(lens):
    # OpenCV's automatic diameter for float images.
    weights = np.zeros((10, 2), np.float32)
    for column, sigma in enumerate((.65 + .95*lens, .80 + 1.20*lens)):
        size = int(round(8*sigma + 1)) | 1
        weights[:size//2+1, column] = cv2.getGaussianKernel(size, sigma, cv2.CV_32F).ravel()[size//2:]
    return weights, size//2


def render(gpu, image, lens, lens_power, alpha, normal, back, energy, thickness, context):
    from .gpu import VERTEX
    gpu._check()
    for name, shader in (("lens_rays", RAYS), ("lens_blur", HORIZONTAL), ("lens_join", COMPOSE)):
        if name not in gpu.programs:
            p = gpu.ctx.program(vertex_shader=VERTEX, fragment_shader=shader)
            gpu.programs[name] = p
            gpu.vaos[name] = gpu.ctx.vertex_array(p, [(gpu.vbo, "2f", "vertex")])

    h, w = lens.shape
    size = (w, h)
    c = context or {}
    power = float(np.clip(c.get("strength", 0), 0, 1))
    direction = np.array([c.get("x", -.32), c.get("y", -.72)], np.float64)
    direction /= math.hypot(*direction) or 1.
    z = float(np.clip(c.get("source_z", 1.45), .035, 4))
    light = np.array([*direction, .55+.35*power])
    light /= np.linalg.norm(light)
    field = np.empty((h,w,4), np.float32)
    field[..., :3] = c.get("color_bgr", (0,0,0))
    if c.get("color_field") is not None:
        field[..., :3] = .82*np.clip(c["color_field"],0,255) + .18*field[..., :3]
    gate = field[..., 3]
    gate[:] = 1. if c.get("light_gate") is None else .22+.78*np.clip(c["light_gate"],0,1)

    # Reuse the CPU reference's 99th percentile, fixed-point warp and boundary rule.
    rim = cv2.morphologyEx(lens, cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8))
    rim = cv2.GaussianBlur(np.clip(rim,0,1),(0,0),.34)
    x,y,nz = normal
    nl = np.clip(x*float(light[0])+y*float(light[1])+nz*float(light[2]),0,1)
    response = (1.-nl)*(.32+.68*(.020+.98*(1.-nz)**5))
    internal = np.clip((response*.64+energy*.18)*rim*lens*lens_power*(.12+.58*power),0,.62)
    shift = max(1, round((1.4+4.8*lens_power)*(.65+.55*power)))
    def offset(src, factor):
        dx,dy = direction*shift*factor
        return cv2.warpAffine(src,np.float32([[1,0,dx],[0,1,dy]]),size,flags=cv2.INTER_LINEAR)
    internal = offset(internal*(.38+.62*gate),1)
    caustic = np.abs(cv2.Laplacian(lens,cv2.CV_32F,ksize=3))
    level = np.percentile(caustic,99.)
    if level > .0001:
        blurred = cv2.GaussianBlur(offset(np.clip(caustic/float(level),0,1),1.35),(0,0),
                                   sigmaX=.48+.52*lens_power,sigmaY=.42+.46*lens_power)
        caustic = np.clip(blurred*lens_power*(.06+.32*power)*(.32+.68*gate),0,.38)
    else:
        caustic.fill(0)
    env = cv2.GaussianBlur(image,(0,0),sigmaX=1.7+2.6*lens_power,sigmaY=1.2+2.*lens_power)
    def upload(key, data):
        data = np.ascontiguousarray(data)
        tex,_ = gpu._target("lens_"+key,data.shape[1::-1],data.shape[2],"f4" if data.dtype==np.float32 else "f1")
        tex.write(data,alignment=1)
        return tex
    def draw(name, inputs, outputs, uniforms):
        program = gpu.programs[name]
        for unit,(key, texture) in enumerate(inputs.items()):
            texture.use(unit)
            program[key].value = unit
        for key,value in uniforms.items():
            if key == "kernel":
                program[key].write(value)
            else:
                program[key].value = value
        targets=[gpu._target("lens_"+key,size,channels,dtype) for key,channels,dtype in outputs]
        fbo = targets[0][1] if len(targets)==1 else gpu.ctx.framebuffer([row[0] for row in targets])
        try:
            fbo.use()
            gpu._quad(name,size)
        finally:
            if len(targets)>1:
                fbo.release()
        return [row[0] for row in targets]

    base = upload("image",image)
    colors = upload("source",field)
    bounce = base
    if power > .001 and lens_power > .001:
        blurred = np.empty((6*h,w,3),np.float32)
        floating = image.astype("float32")
        for i,r in enumerate((0,.18,.36,.58,.82,1.)):
            cv2.GaussianBlur(floating,(0,0),.35+.42*r+.32*lens_power,dst=blurred[i*h:(i+1)*h])
        bounce = upload("bounce",blurred)
    result,a,b,weights = draw("lens_rays",dict(
        image0=base, environment0=upload("env",env), field=colors, bounce=bounce,
        normals=upload("normal",cv2.merge((*normal,energy))),
        back=upload("back",cv2.merge((*back,caustic))),
        surface=upload("surface",cv2.merge((thickness,rim,lens,internal)))),
        [(key,4,"f4") for key in ("base","primary","reflected","weights")],
        dict(lensPower=lens_power,alpha=alpha,power=power,light=tuple(light),direction=tuple(direction),
             span=(3.+32.*lens_power)*(.55+.80*power)*min(2.65,max(.68,1.18/z)),
             attenuation=max(12.,22.+44.*z)))
    kernel,radius = _kernel(lens_power)
    a,b = draw("lens_blur",dict(rayA=a,rayB=b),[("a",3,"f4"),("b",3,"f4")],dict(kernel=kernel,radius=radius))
    output, = draw("lens_join",dict(rayA=a,rayB=b,material=result,weights0=weights,field=colors),
                   [("output",3,"f1")],dict(kernel=kernel,radius=radius,power=power,lensPower=lens_power))
    return gpu._read(output)
