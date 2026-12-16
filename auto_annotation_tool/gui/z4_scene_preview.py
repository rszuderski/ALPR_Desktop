"""Tk side of the generator observer. No Tk calls on the OpenGL thread."""
import random
import time
import tkinter as tk

from PIL import Image, ImageTk

from ..synthetic_plates.plate_mesh import plate_mesh
from ..synthetic_plates.scene_view import Frame, View, surface_point, surface_uv
from ..training.procedural_preview_snapshot import procedural_preview_seed


class ScenePreview:
    def __init__(self, editor, session):
        self.editor = editor
        self.session = session
        self.dim = session.scene.dim
        self.aspect = self.dim[1]/self.dim[0]
        self.profile = editor.initial_profile
        self.mesh = plate_mesh(self.dim, self.profile)
        self.dirty = True
        self.pending = self.flight = self.poll = self.idle = None
        self.photo = None
        self.points = {}
        self.drawing = self.closed = False
        self.revision = self.presented = self.discarded = 0
        self.last_frame = None
        self.preview_ms = 0.
        editor.window.bind("<Destroy>", self._destroyed, add="+")

    def _destroyed(self, event):
        if event.widget is self.editor.window:
            self.closed = True
            self.invalidate()
            if self.poll:
                self.editor.window.after_cancel(self.poll)
                self.poll = None
            self.photo = None
            # The executor retains its own references until the GL job finishes.
            # Do not keep a finished RGB raster alive through the editor graph.
            self.flight = self.last_frame = self.session = None

    def invalidate(self):
        self.revision += 1
        self.pending = None
        if self.idle:
            self.editor.window.after_cancel(self.idle)
            self.idle = None

    def camera(self, width, height):
        e = self.editor
        return View.fitted((width,height),e._scene_view_matrix(),self.aspect,e._scene_view_zoom,
                           (e._scene_view_pan_x,e._scene_view_pan_y))

    def preset(self, mode):
        e = self.editor
        expected = e._scene_view_matrix_from_angles(*e._scene_view_preset_angles(mode))
        return expected == e._scene_view_matrix()

    def projection(self, w, h):
        view = self.camera(w, h)
        return dict(project=view.project, scale=view.scale, center_x=view.center[0],
                    center_y=view.center[1], mid_x=0., mid_y=0., matrix=view.rotation,
                    body_rect=self.editor._scene_viewport_rects(w,h)[1])

    def corners(self):
        return [tuple(surface_point(self.mesh,self.dim,u,v)) for u,v in ((0,1),(1,1),(1,0),(0,0))]

    def target(self, point):
        # The stored target is a point in the rectified source. Attach its UV
        # to an actual indexed triangle, never to a previously projected crop.
        x,y,z = point
        if z or abs(x)>.5 or abs(y)>self.session.aspect*.5:
            return point
        key = (x,y)
        if key not in self.points:
            if len(self.points) >= 320:
                self.points.clear()
            self.points[key] = tuple(surface_point(self.mesh,self.dim,.5+x,.5-y/self.session.aspect))
        return self.points[key]

    def drag(self, index, handle, x, y, w, h):
        camera = self.camera(w,h)
        current = self.editor._headlight_scene_world_point(index,handle)
        if handle == 'target':
            uv = (.5+current[0],.5-current[1]/self.session.aspect)
            u,v = surface_uv(self.mesh,self.dim,camera,(x,y),uv)
            return float(u-.5),float((.5-v)*self.session.aspect),0.
        a,b,c = camera.drag(current,(x,y))
        return max(-3.,min(3.,a)),max(-3.,min(3.,b)),max(0.,min(8.,c))

    def _lights(self):
        e = self.editor
        if not (e._headlight_drag or e._headlight_radius_drag):
            from ..synthetic_plates.plate_optics import emitters
            yield from emitters(self.profile,self.session.scene.base.image.shape[:2],include_disabled=True)
            return
        for index in (1,2,3):
            power,red,green,blue,cone,radius = e._headlight_control_vars(index)
            source = e._headlight_scene_world_point(index,'source')
            # The renderer resolves the same UV target on the current die
            # for the observer and for the stored camera. Never project twice.
            target = e._headlight_scene_world_point(index,'target')
            yield (source,target,tuple(e._read_float_var(v,1.) for v in (red,green,blue)),
                   e._read_float_var(power) if e._headlight_effect_enabled(index) else 0.,
                   e._read_float_var(cone,.45),e._read_float_var(radius,.08))

    def changed(self):
        self.dirty = True
        if self.editor._scene_viewport_visible and not self.closed and not self.idle:
            self.idle = self.editor.window.after_idle(self.request)

    def cone(self, index, width, height):
        """Projected generators of the same finite cone used for illumination."""
        import numpy as np
        e = self.editor
        source = np.asarray(e._headlight_scene_world_point(index,"source"))
        target = np.asarray(self.target(e._headlight_scene_world_point(index,"target")))
        axis = target-source
        reach = max(1.e-5,float(np.linalg.norm(axis)))
        axis = axis/reach
        tangent = np.cross(axis,(0.,1.,0.) if abs(axis[1])<.9 else (1.,0.,0.))
        tangent /= max(1.e-6,float(np.linalg.norm(tangent)))
        bitangent = np.cross(axis,tangent)
        *_, cone, radius = e._headlight_control_vars(index)
        angle = np.deg2rad(8.+34.*min(1.,e._read_float_var(cone,.45)/2.5))
        r = e._read_float_var(radius,.08)
        phases = np.linspace(0.,2.*np.pi,65)[:,None]
        ring = tangent*np.cos(phases)+bitangent*np.sin(phases)
        origin = source+ring*(r*.42)
        direction = axis+ring*np.tan(angle)
        # A grazing cone may open beyond the plate. Never extend a backward
        # generator through the source and draw it behind the observer.
        t = (origin[:,2]-target[2])/np.maximum(1.e-5,-direction[:,2])
        limit = max(reach*1.6,reach+.7)
        dest = origin+direction*np.clip(t,0.,limit)[:,None]
        view = self.camera(width,height)
        return [(view.project(a),view.project(b),0.<=length<=limit)
                for a,b,length in zip(origin,dest,t)]

    def request(self):
        e = self.editor
        if self.idle:
            e.window.after_cancel(self.idle)
            self.idle = None
        if self.closed or not e._scene_viewport_visible:
            return
        cv = e.augmented_canvas
        w,h = cv.winfo_width(),cv.winfo_height()
        if min(w,h)<4:
            return
        self.revision += 1
        if self.dirty:
            self.dirty = False
            try:
                from ..training.dataset_augmentation import _jitter_augmentation_profile
                recipe = e._profile_from_vars()
                seed = procedural_preview_seed(self.session.scene.base, recipe)
                self.profile = _jitter_augmentation_profile(
                    recipe,random.Random(seed),source_size=self.session.scene.base.image.shape[1::-1])
                mesh = plate_mesh(self.dim,self.profile)
                if self.mesh is not mesh:
                    self.mesh = mesh
                    self.points.clear()
            except (ValueError,tk.TclError) as exc:
                e.preview_status_lbl.configure(text=str(exc))
                return
        seed = procedural_preview_seed(self.session.scene.base,self.profile)
        frame = Frame(self.camera(w,h),self.profile,seed,tuple(self._lights()),
                      e.scene_plate_texture_var.get(),e.rain_edge_debug_var.get(),e.geometry_annotations_var.get())
        self.pending = self.revision, frame
        self._start()

    def _start(self):
        if not self.pending or self.flight:
            return
        number,frame = self.pending
        self.pending = None
        try:
            self.flight = number,frame,self.session.submit(frame)
        except (RuntimeError,InterruptedError) as exc:
            self.editor.preview_status_lbl.configure(text=str(exc))
            return
        self.poll = self.editor.window.after(2,self._finish)

    def _finish(self):
        self.poll = None
        number,frame,future = self.flight
        e = self.editor
        if not future.done():
            self.poll = e.window.after(2,self._finish)
            return
        self.flight = None
        # Keep motion visible under continuous input. Only reuse a completed
        # pose for the same recipe; an obsolete material must not flash back.
        moving = (self.pending and self.pending[0] == self.revision
                  and frame.profile == self.pending[1].profile
                  and frame.view.size == self.pending[1].view.size
                  and frame.textured == self.pending[1].textured
                  and frame.wire == self.pending[1].wire
                  and frame.annotations == self.pending[1].annotations)
        if (number != self.revision and not moving) or not e._scene_viewport_visible or self.closed:
            self.discarded += 1
        else:
            try:
                self.present(number,frame,future.result())
            except Exception as exc:
                self.last_frame = None
                e.augmented_canvas.delete("all")
                e.preview_status_lbl.configure(text=str(exc))
        self._start()

    def present(self, number, frame, pixels):
        start = time.perf_counter()
        e = self.editor
        scene = self.session.scene
        if self.mesh is not scene.mesh:
            self.mesh = scene.mesh
            self.points.clear()
        canvas = e.augmented_canvas
        if (canvas.winfo_width(),canvas.winfo_height()) != frame.view.size:
            self.request()
            return
        image = Image.fromarray(pixels)
        if self.photo is not None and (self.photo.width(),self.photo.height()) == image.size:
            self.photo.paste(image)
        else:
            self.photo = ImageTk.PhotoImage(image,master=canvas)
        layer = getattr(canvas, "_raster_id", None)
        if layer is None or not canvas.type(layer):
            layer = canvas._raster_id = canvas.create_image(0,0,anchor="nw")
        canvas._raster_photo = self.photo
        canvas.coords(layer,0,0)
        canvas.itemconfigure(layer,image=self.photo)
        canvas.tag_lower(layer)
        self.drawing = True
        try:
            moving = e._headlight_drag or e._headlight_radius_drag or e._scene_view_drag or e._scene_pan_drag
            if moving and self.last_frame and self.last_frame.view.size == frame.view.size:
                # The captured pointer retains the original hit target. Reuse
                # the controls and the toolbar, redraw only moving handles.
                canvas.delete("headlight_control")
                pinned = [item for item in e._canvas_overlay_regions
                          if item["kind"] in ("headlight_cone_toggle","headlight_toggle")]
                e._canvas_overlay_regions = [item for item in e._canvas_overlay_regions
                                             if not item["kind"].startswith("headlight")]
                if e._scene_view_drag:
                    canvas.delete("aug_overlay")
                    e._canvas_overlay_regions = []
                    self.overlay(canvas,*frame.view.size)
                    e._draw_scene_viewport_mode_icons(canvas,*frame.view.size,
                        start_x=14,start_y=10,max_right=frame.view.size[0]-124)
                e._draw_headlight_handles(canvas,*frame.view.size)
                e._canvas_overlay_regions.extend(pinned)
                canvas.tag_raise("scene_view_icons")
            else:
                e._draw_vector_overlay()
        finally:
            self.drawing = False
        self._lamp_guides(canvas,frame)
        self.last_frame = frame
        self.presented = number
        self.preview_ms = (time.perf_counter()-start)*1000

    def _lamp_guides(self, canvas, frame):
        canvas.delete("plate_lamps")
        local = self.session.scene.lights[3:]
        middle = (len(local)-1)*.5
        for index,(src,dst,color,amount,_,_) in enumerate(local):
            i = index+1 if len(local)==2 else 1
            if not getattr(frame.profile,f"lamp{i}_enabled"):
                continue
            x,y = frame.view.project(src)
            tx,ty = frame.view.project(dst)
            tint = "#%02x%02x%02x" % tuple(round(255*c) for c in color)
            tags = ("plate_lamps","aug_overlay")
            r = 3 if len(local)>2 else 9
            canvas.create_line(x-r,y,x+r,y,fill=tint,width=3,tags=tags)
            if len(local)>2:
                if index!=int(middle):
                    continue
                first,last = local[0],local[-1]
                x,y = frame.view.project(tuple((a+b)*.5 for a,b in zip(first[0],last[0])))
                tx,ty = frame.view.project(tuple((a+b)*.5 for a,b in zip(first[1],last[1])))
            from .z4_pz1_copy import EFFECTS
            canvas.create_text(x,y-5,text=EFFECTS['plate_light_name'].format(index=i),anchor="s",font=("Segoe UI",8,"bold"),fill="#eeeeee",tags=tags)
            if self.editor._active_toolbox=="illumination" and amount>0:
                canvas.create_line(x,y,tx,ty,fill=tint,arrow="last",dash=(4,4),tags=tags)

    def overlay(self, canvas, width, height):
        e = self.editor
        mode = e._active_scene_viewport_mode()
        rect,body = e._scene_viewport_rects(width,height)
        e._register_canvas_overlay_region("scene_viewport_panel",(0,0,width,height),projection=mode)
        canvas.create_text(18,height-12,text="Ctrl+LPM: yaw/pitch | Ctrl+Shift+LPM: roll",
                           fill="#bfd3de",anchor="w",font=("Segoe UI",8),tags=("aug_overlay",))
        e._draw_scene_axis_hint(canvas,body,mode)
