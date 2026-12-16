"""Indexed OpenGL 3.3 surface rasterization for procedural scenes."""
import numpy as np


VERTEX = """#version 330
in vec3 pos;
in vec2 uv;
in vec3 normal;
out vec2 texcoord;
out vec3 local_normal;
out float mm;
void main(){
    gl_Position=vec4(pos.xy*2.-1.,pos.z/128.,1.);
    texcoord=uv;
    local_normal=normal;
    mm=pos.z;
}
"""
FRAGMENT = """#version 330
in vec2 texcoord;
in vec3 local_normal;
in float mm;
layout(location=0) out vec4 surface;
layout(location=1) out vec3 direction;
void main(){
    surface=vec4(texcoord,mm,1.);
    direction=normalize(local_normal);
}
"""


class MeshPass:
    """One bounded set of buffers on the renderer's owning thread."""
    def __init__(self, gpu):
        self.gpu = gpu
        self.program = gpu.ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.vbo = gpu.ctx.buffer(reserve=32)
        self.ibo = gpu.ctx.buffer(reserve=12)
        self.vao = gpu.ctx.vertex_array(self.program, [
            (self.vbo, "3f 2f 3f", "pos", "uv", "normal")
        ], self.ibo, index_element_size=4)
        self.depth = self.fbo = self.geometry = None
        self.size = None
        self.charge = 0

    def close(self):
        for obj in (self.fbo, self.depth, self.vao, self.ibo, self.vbo, self.program):
            if obj is not None:
                obj.release()
        self.gpu.allocated_bytes -= self.charge
        self.geometry = None

    def draw(self, mesh, dimensions, shape, check_faces, distance=3.5):
        from .gpu import MAX_BYTES
        gpu = self.gpu
        gpu._check()
        h, w = shape
        size = (w, h)
        if not len(mesh.faces):
            return mesh.raster(dimensions, shape, check_faces=check_faces)
        charge = 4*w*h + max(mesh.positions.shape[0]*mesh.positions.shape[1]*32, self.vbo.size) + max(mesh.faces.nbytes, self.ibo.size)
        if gpu.allocated_bytes - self.charge + charge > MAX_BYTES:
            raise MemoryError("Limit buforów GPU 96 MiB. Zmniejsz obszar lub supersampling.")
        gpu.allocated_bytes += charge - self.charge
        gpu.peak_bytes = max(gpu.peak_bytes, gpu.allocated_bytes)
        self.charge = charge
        if self.size != size:
            for obj in (self.fbo, self.depth):
                if obj is not None:
                    obj.release()
            self.fbo = self.depth = self.size = None
            self.surface = gpu._target("geo_coordinates", size, 4, "f4")[0]
            self.normal = gpu._target("geo_normals", size, 3, "f4")[0]
            self.depth = gpu.ctx.depth_renderbuffer(size)
            self.fbo = gpu.ctx.framebuffer([self.surface, self.normal], self.depth)
            self.size = size
        camera = (tuple(dimensions), distance, size, check_faces)
        if self.geometry is not mesh or self.camera != camera:
            points = mesh.project(dimensions, distance).reshape(-1, 3)
            if not np.isfinite(points).all() or np.max(np.abs(points[:, 2])) >= 128:
                raise ValueError("Nieprawidłowa geometria powierzchni.")
            if check_faces:
                a, b, c = points[mesh.faces].transpose(1, 0, 2)
                ab, ac = b-a, c-a
                if np.any(ab[:, 0]*ac[:, 1] <= ab[:, 1]*ac[:, 0]):
                    raise ValueError("Odwrócony trójkąt powierzchni. Zmniejsz ugięcie.")
            self.region = None
            if not check_faces:
                # The vertex shader maps projected xy directly to the viewport.
                # Leave two pixels for edge rounding. Depth stays full resolution.
                xy = points[:, :2] * size
                x, y = np.maximum(0, np.floor(xy.min(axis=0)).astype(int) - 2)
                u, v = np.minimum(size, np.ceil(xy.max(axis=0)).astype(int) + 2)
                if u > x and v > y and (u-x)*(v-y) < w*h//2:
                    self.region = tuple(map(int, (x, y, u-x, v-y)))
            data = np.column_stack((points, mesh.uv.reshape(-1, 2), mesh.normals.reshape(-1, 3))).astype("f4")
            self.geometry = None
            for buffer, array in ((self.vbo, data), (self.ibo, mesh.faces)):
                if buffer.size < array.nbytes:
                    buffer.orphan(array.nbytes)
                buffer.write(np.ascontiguousarray(array))
            # Only immutable shape instances can be reused across frames.
            if not mesh.positions.flags.writeable:
                self.camera = camera
                self.geometry = mesh
        self.fbo.use()
        self.fbo.clear(depth=0.)
        gpu.ctx.enable(gpu.gl.DEPTH_TEST)
        try:
            gpu.ctx.depth_func = ">"
            self.vao.render(gpu.gl.TRIANGLES, vertices=mesh.faces.size)
        finally:
            gpu.ctx.disable(gpu.gl.DEPTH_TEST)
            gpu.ctx.depth_func = "<"
        if self.region:
            x, y, rw, rh = self.region
            area = np.s_[y:y+rh, x:x+rw]
            fields = gpu._read(self.surface, framebuffer=self.fbo, viewport=self.region)
            direction = gpu._read(self.normal, framebuffer=self.fbo, viewport=self.region, attachment=1)
            uv = np.zeros((h, w, 2), np.float32)
            normals = np.zeros((h, w, 3), np.float32)
            z = np.full((h, w), -np.inf, np.float32)
            uv[area], normals[area] = fields[..., :2], direction
            z[area] = np.where(fields[..., 3] == 0, -np.inf, fields[..., 2])
            return uv, z, normals
        fields = gpu._read(self.surface)
        normals = gpu._read(self.normal)
        fields[fields[:, :, 3] == 0, 2] = -np.inf
        return fields[:, :, :2], fields[:, :, 2], normals
