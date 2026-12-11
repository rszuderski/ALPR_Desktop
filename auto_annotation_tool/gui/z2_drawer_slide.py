"""Fullscreen drawer translation, independent of annotation/render state."""
from time import perf_counter

from .app_theme_definitions import CAMPAIGN_SIDEBAR_STYLE as STYLE, get_runtime_palette
from .campaign_sidebar import ProjectSidebarToggle


class PreviewDrawerSlide:
    def __init__(self, owner, *, clock=perf_counter, host=None):
        from ..config import SESSION
        self.owner = owner
        self.panel = owner.preview_overlay_dock
        self.host = host if host is not None else owner.canvas_frame
        self.clock = clock
        self.hidden = bool(SESSION.get('annotation','tools_drawer_hidden',True))
        self.active = False
        self.visible = 0.0 if self.hidden else 1.0
        self.target = self.visible
        self._job = None
        self._geometry = None
        self._destroyed = False
        self.button = ProjectSidebarToggle(
            self.host,
            get_runtime_palette(owner),
            self.toggle,
            collapsed_text="Narzędzia",
            expanded_text="Narzędzia",
            orientation="vertical",
            side="right",
        )
        self.button.place_forget()
        self.panel.bind("<Destroy>", self._destroy, add="+")
        self.panel.bind("<Configure>", self._configure, add="+")
        self.host.bind("<Configure>", self._host_configure, add="+")

    def _host_configure(self,event):
        """Keep the existing dock at its right inset after pane reattachment."""
        if self._destroyed or event.widget is not self.host or self._geometry is None:return
        old_width,x,y,width,height=self._geometry
        new_width,new_height=int(event.width),int(event.height)
        if new_width <= 1 or new_height <= 1:return
        x=max(8,new_width-(old_width-x))
        y=max(68, int(getattr(self.owner, '_preview_hud_bottom_in_view', 60))+12)
        height=min(height,max(24,new_height-y-10))
        self._geometry=(new_width,x,y,width,height)
        self._paint()
        compass=getattr(self.owner,'preview_hint_frame',None)
        if compass is not None and compass.winfo_ismapped():compass.lift()

    def _configure(self, event):
        if event.widget is self.panel and self._job is not None:
            return "break"

    def place(self, frame_width, x, y, width, height, *, fullscreen, toggle_y=6):
        if self._destroyed:
            return
        # Rendering controls can flush Tk's pending allocation. Re-read the
        # host after that render instead of restoring its previous dimensions.
        actual_width=self.host.winfo_width()
        if actual_width <= 1:actual_width=frame_width
        x=max(8,x+actual_width-frame_width)
        frame_width=actual_width
        y=max(y, toggle_y + 4)
        if self.host.winfo_height() > 1:
            height=min(height,max(24,self.host.winfo_height()-y-10))
        if fullscreen and getattr(self.button, "orientation", "horizontal") != "vertical":
            y = max(y, toggle_y + 6 + self.button._height)
        self._geometry = (frame_width, x, y, width, height)
        if not self.active:
            self._cancel()
            self.active = True
            self.visible = self.target = 0.0 if self.hidden else 1.0
        palette = get_runtime_palette(self.owner)
        if palette != self.button.palette:
            self.button.set_palette(palette)
        if self.active:
            self.button.set_collapsed(self.hidden)
            if getattr(self.button, "orientation", "horizontal") == "vertical":
                self.button.place(
                    x=max(2, int(round(x)) - 4),
                    y=max(4, int(round(y)) + 8),
                    anchor="ne",
                )
            else:
                self.button.place(relx=1, x=-10, y=toggle_y, anchor="ne")
            self.button.lift()
        else:
            self.button.place_forget()
        self._paint()

    def toggle(self):
        if not self.active or self._destroyed:
            return
        self.hidden = not self.hidden
        from ..config import SESSION
        SESSION.set('annotation','tools_drawer_hidden',self.hidden)
        SESSION.save_session()
        self._cancel()
        self.target = 0.0 if self.hidden else 1.0
        self._from = self.visible
        self._started = self.clock()
        self.button.set_collapsed(self.hidden)
        self._tick()
        self.owner.preview_canvas.focus_set()

    def _paint(self):
        if self._geometry is None:
            return
        frame_width, x, y, width, height = self._geometry
        offset = (frame_width - x + 1) * (1 - self.visible)
        panel_x = round(x + offset)

        if self.visible <= 0:
            self.panel.place_forget()
        else:
            self.panel.place(x=panel_x, y=y, width=width, height=height, anchor="nw")
            self.panel.lift()

        if self.active:
            if getattr(self.button, "orientation", "horizontal") == "vertical":
                tab_x = max(4, min(int(frame_width) - 4, int(panel_x) - 4))
                self.button.place(
                    x=tab_x,
                    y=max(4, int(round(y)) + 8),
                    anchor="ne",
                )
            self.button.lift()
        drawers = getattr(self.owner, "_preview_workspace_drawers", None)
        place_status_toggle = getattr(drawers, "place_status_toggle", None)
        if callable(place_status_toggle):
            place_status_toggle()

    def _tick(self):
        self._job = None
        if self._destroyed:
            return
        t = min(1.0, max(0.0, (self.clock() - self._started) * 1000 / STYLE["animation_ms"]))
        self.visible = self._from + (self.target - self._from) * t * t * (3 - 2 * t)
        self._paint()
        if t < 1:
            self._job = self.host.after(STYLE["frame_ms"], self._tick)

    def suspend(self):
        self._cancel()
        self.active = False
        self.panel.place_forget()
        self.button.place_forget()

    def _cancel(self):
        if self._job is not None:
            self.host.after_cancel(self._job)
            self._job = None

    def _destroy(self, event):
        if event.widget is self.panel:
            self._cancel()
            self._destroyed = True
            self.button.destroy()


def place_drawer(owner, frame_width, x, y, width, height):
    slide = getattr(owner, "_preview_drawer_slide", None)
    if slide is None:
        slide = owner._preview_drawer_slide = PreviewDrawerSlide(owner)
    slide.place(frame_width, x, y, width, height,
                fullscreen=bool(getattr(owner, "_preview_fullscreen_active", False)),
                toggle_y=max(68, int(getattr(owner, "_preview_hud_bottom_in_view", 60)) + 8))


def suspend_drawer(owner):
    slide = getattr(owner, "_preview_drawer_slide", None)
    if slide is not None:
        slide.suspend()
