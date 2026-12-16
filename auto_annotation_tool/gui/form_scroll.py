"""Local wheel ownership for Tk forms. Zoom and native lists keep their bindings."""
import tkinter as tk


class FormScroll:
    """One local tag before Tk's Spinbox, Combobox and Scale class bindings.

    Attach again after rebuilding a section. Child forms take precedence, even
    at either limit. No timer or application-wide binding outlives the viewport.
    With no canvas the tag protects fixed controls from accidental changes.
    """

    _native = {"Listbox", "Treeview", "Text"}
    _sequences = ("<MouseWheel>", "<Button-4>", "<Button-5>", "<FocusIn>")

    def __init__(self, owner, canvas=None):
        self.owner = owner
        self.canvas = canvas
        self.tag = f"FormWheel{owner}"
        self.remainder = 0.0
        self.step = max(1, round(32 * owner.winfo_fpixels("1i") / 96))
        if canvas is not None:
            canvas.configure(yscrollincrement=1)
        # Register on the owner, not the interpreter root (bind_class).
        command = owner.register(self._move)
        for seq, delta in zip(self._sequences, ("%D", 120, -120)):
            owner.tk.call("bind", self.tag, seq, f"{command} {delta}\nbreak")
        if canvas is not None:
            show = owner.register(self._reveal)
            owner.tk.call("bind", self.tag, "<FocusIn>", f"{show} %W")
        owner.bind("<Destroy>", self._destroy, add="+")
        owner._form_scroll = self
        self.attach()

    def attach(self, widget=None):
        widget = widget or self.owner
        if widget is not self.owner and (
                isinstance(widget, tk.Toplevel) or hasattr(widget, "_form_scroll")
                or widget.winfo_class() in self._native):
            return
        tags = widget.bindtags()
        if self.tag not in tags:
            widget.bindtags((self.tag, *tags))
        for child in widget.winfo_children():
            self.attach(child)

    def _destroy(self, event):
        if event.widget is self.owner:
            for seq in self._sequences:
                self.owner.tk.call("bind", self.tag, seq, "")

    def _move(self, delta):
        canvas = self.canvas
        if canvas is None or not canvas.winfo_ismapped():
            return
        grab = canvas.tk.call("grab", "current", canvas)
        if grab and str(canvas.tk.call("winfo", "toplevel", grab)) != str(canvas.winfo_toplevel()):
            return
        motion = -int(delta) * self.step / 120
        first, last = canvas.yview()
        if (motion < 0 and first <= 0) or (motion > 0 and last >= 1):
            self.remainder = 0.0
            return
        if self.remainder * motion < 0:
            self.remainder = 0.0
        motion += self.remainder
        pixels = int(motion)
        self.remainder = motion - pixels
        if pixels:
            canvas.yview_scroll(pixels, "units")

    def _reveal(self, name):
        """Keep keyboard navigation inside the viewport without stealing focus."""
        canvas = self.canvas
        if not name.startswith(str(canvas) + ".") or not canvas.winfo_ismapped():
            return
        # Tk also sends FocusIn to every ancestor of the receiving field.
        # Revealing the tall form or a section first scrolls a visible target
        # out from under the pointer, before the button release arrives.
        if str(canvas.tk.call("focus", "-displayof", canvas)) != name:
            return
        try:
            field = canvas.nametowidget(name)
        except KeyError:
            return
        top = field.winfo_rooty() - canvas.winfo_rooty()
        bottom = top + field.winfo_height() - canvas.winfo_height()
        if top < 0 or bottom > 0:
            canvas.yview_scroll(top if top < 0 else bottom, "units")
