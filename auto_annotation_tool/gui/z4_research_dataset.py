"""Read-only package adapter for the existing Z4 photograph/GT canvas."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import ImageDraw

from ..ranking.research_dataset import DatasetPackage, upgrade_reference_package
from ..ranking.photo_reference import PhotoReference
from .z4_photo_reference import PhotoReferenceWindow, PhotographCanvasSource
from .zoomable_canvas import ZoomableCanvas


class PackageMaterial:
    readonly = True
    predictions_exposed = True
    annotation_protocol = "IMPORTED_NATIVE_REFERENCE"
    def __init__(self, package):
        self.package = package
        self.root = package.path.parent / "__package_resources__"
        self.independence = {"status": "NOT_CERTIFIED", "reason": "See source provenance; SHA is not acquisition proof"}
        self.images = {}
        self.order = []
        for scene in package.scenes:
            key = scene["sha256"]
            width, height = scene["image"]["oriented_size"]
            self.order.append(key)
            self.images[key] = {"image_id": key, "relative_path": scene["file"],
                "source_file_sha256": key, "width": width, "height": height,
                "coordinate_space": "exif_transposed_source_pixels"}
            from ..input_collections import provenance
            self.images[key].update(provenance(dict(source_file_sha256=key)))
    def image(self, key):
        return self.package.image(key)


class PackageReference(PhotoReference):
    def __init__(self, material):
        self.material = material
        self.path = material.package.path  # Display identity only; all writes are denied.
        self.annotation_protocol = material.annotation_protocol
        self.predictions_exposed = True
        self.data = {"revision": 0, "last_image_id": material.order[0], "reviews": {}}
        for scene in material.package.scenes:
            objects = []
            for p in scene["plates"]:
                objects.append({"object_id": p["plate_id"], "source_plate_annotation_id": p.get("source_annotation_id"),
                    "quad": deepcopy(p["quad"]), "source_bbox": deepcopy(p["bbox"]),
                    "localization_quad": deepcopy(p["quad"]) if p["pose_eligible"] else [[p["bbox"][0],p["bbox"][1]],[p["bbox"][2],p["bbox"][1]],[p["bbox"][2],p["bbox"][3]],[p["bbox"][0],p["bbox"][3]]],
                    "gt_text": p.get("ground_truth_text") or "",
                    "text_state": "FULL_TEXT" if p["ocr_eligible"] else "UNREADABLE_TEXT" if p.get("text_decision")=="excluded_unreadable" else "UNRESOLVED",
                    "text_exclusion_reason": "Nieczytelne GT — decyzja źródłowa" if p.get("text_decision")=="excluded_unreadable" else "",
                    "geometry_exclusion_reason": p.get("geometry_issue") or "",
                    "geometry_kind": "EXACT_QUAD", "geometry_status": "EXACT",
                    "pose_eligible": p["pose_eligible"], "decision_version": 2, "partial_text": "",
                    "approximate_point": None, "approximate_region": None})
            state = {"presence": "PRESENT" if objects else "NO_PLATES", "objects": objects}
            self.data["reviews"][scene["sha256"]] = {"versions": {"source": {"state": state}},
                                                    "timeline": ["source"], "cursor": 0}
    def _change(self, *args, **kwargs):
        raise PermissionError("Pakiet badawczy jest tylko do odczytu")
    def _save(self, *args, **kwargs):
        raise PermissionError("Pakiet badawczy jest tylko do odczytu")
    def remember(self, key):
        return None
    def status(self, key):
        scene = self.material.package.scene_by_sha[key]
        exception = any(not p["pose_eligible"] for p in scene["plates"])
        return str(scene.get("domain", "UNKNOWN")) + (" · Pose N/A" if exception else " · GT")


class PackageCanvasSource(PhotographCanvasSource):
    def geometry_style(self, obj):
        if obj.get("pose_eligible") is False:
            return {"color":"#38E4D3", "label":"GT bbox / Pose N/A", "dash":()}
        return super().geometry_style(obj)

    def refresh_list(self):
        super().refresh_list()
        counts = self.h.session.material.package.counts
        self.h.progress.set(f"Sceny: {counts['images']} · Tablice GT: {counts['plates']} · Pose: {counts['pose_eligible']} · Teksty: {counts['ocr_eligible']}")

    def caption(self):
        self.h.image_help.configure(text="GT źródłowe, tylko odczyt · N/A Pose nie usuwa tablicy · Crop i znaki są w osobnej przestrzeni")


def show_package(parent, package):
    material = PackageMaterial(package)
    host = PhotoReferenceWindow(parent, material, reference=PackageReference(material), source_factory=PackageCanvasSource)
    host.window._dataset_preview = host
    host.window.title("Pakiet badawczy — ALPR Desktop / Z4")
    host.header_title.configure(text="Pakiet badawczy — GT")
    missing = len(package.missing_crops)
    host.status_var.set(("Brak zasobów cropów: " + str(missing) + ". Fotografie i GT dostępne; znaki bez cropa mają podgląd N/A.")
                        if missing else "Zweryfikowano zdjęcia, GT i cropy. Zapisane predykcje: niedostępne w profilu referencyjnym.")
    def crop_view():
        pid = host._canvas_editor.selected
        objects = host.session.scene(host.current_invocation)["objects"]
        if not pid and len(objects) == 1: pid = objects[0]["object_id"]
        if not pid or pid not in package.plate_by_id:
            messagebox.showinfo("Crop GT", "Wskaż tablicę na fotografii.", parent=host.window); return
        try:
            image = package.crop(pid)
            if image is None:
                messagebox.showinfo("Crop GT", "N/A — pakiet nie zawiera obrazu referencyjnego cropa.", parent=host.window); return
            overlay = ImageDraw.Draw(image)
            for c in package.plate_by_id[pid].get("characters", []):
                overlay.rectangle(c["bbox"], outline="#00bcd4", width=1)
                overlay.text((c["bbox"][0], max(0, c["bbox"][1]-10)),
                             f"{c.get('reading_index','?')}:{c['character']}", fill="#ff4422")
            dialog = tk.Toplevel(host.window); dialog.title("Crop GT i kolejność znaków — " + pid); dialog.geometry("800x350")
            canvas = ZoomableCanvas(dialog, bg="#101820"); canvas.pack(fill="both", expand=True)
            dialog.update_idletasks(); canvas.set_image_fit_to_view(image)
        except Exception as exc: messagebox.showerror("Crop GT", str(exc), parent=host.window)
    ttk.Button(host.toolbar, text="Crop GT i znaki", command=crop_view).pack(side="left", padx=5)
    def characteristics():
        import json
        value = package.characteristics()
        dialog = tk.Toplevel(host.window); dialog.title("Charakterystyka zbioru"); dialog.geometry("700x600")
        body = tk.Text(dialog, wrap="word", font=("Consolas", 10)); body.pack(fill="both", expand=True)
        body.insert("1.0", json.dumps(value, ensure_ascii=False, indent=2)); body.configure(state="disabled")
        def save():
            target = filedialog.asksaveasfilename(parent=dialog, defaultextension=".json", filetypes=[("JSON", "*.json")])
            if not target: return
            try:
                with Path(target).open("x", encoding="utf-8") as stream:
                    json.dump(value, stream, ensure_ascii=False, indent=2)
            except Exception as exc: messagebox.showerror("Eksport charakterystyki", str(exc), parent=dialog)
        ttk.Button(dialog, text="Eksportuj JSON", command=save).pack(pady=6)
    ttk.Button(host.toolbar, text="Charakterystyka zbioru", command=characteristics).pack(side="left", padx=5)
    def export():
        target = filedialog.asksaveasfilename(parent=host.window, defaultextension=".alprdataset",
                                             filetypes=[("Pakiet badawczy", "*.alprdataset")])
        if not target: return
        crops = None
        if package.missing_crops:
            crops = filedialog.askdirectory(parent=host.window, title="Źródłowy katalog frozen z cropami (Anuluj: jawnie niepełne zasoby)")
        try:
            path = upgrade_reference_package(package.path, target, crop_root=crops or None)
            host.status_var.set("Zapisano zweryfikowaną kopię: " + str(path))
        except Exception as exc: messagebox.showerror("Eksport pakietu", str(exc), parent=host.window)
    ttk.Button(host.toolbar, text="Eksportuj kopię…", command=export).pack(side="left", padx=5)
    host.window.bind("<Destroy>", lambda e: package.close() if e.widget is host.window else None, add="+")
    return host


def open_package_dialog(parent, path=None):
    path = path or filedialog.askopenfilename(parent=parent, title="Otwórz pakiet badawczy",
                                           filetypes=[("Pakiet badawczy / archiwum referencyjne", "*.alprdataset *.zip")])
    if not path: return
    loader = tk.Toplevel(parent); loader.title("Pakiet badawczy"); loader.geometry("540x130")
    ttk.Label(loader, text="Sprawdzam manifest, CRC, SHA i powiązania GT…", padding=18).pack()
    progress = ttk.Progressbar(loader, mode="indeterminate"); progress.pack(fill="x", padx=18); progress.start()
    queue_ = queue.Queue(); alive = [True]
    loader.protocol("WM_DELETE_WINDOW", lambda: None)
    def task():
        try: queue_.put(("ok", DatasetPackage(path)))
        except Exception as exc: queue_.put(("error", str(exc)))
    def poll():
        try: kind, result = queue_.get_nowait()
        except queue.Empty:
            loader.after(80, poll); return
        progress.stop(); loader.destroy()
        if kind == "ok":
            try: show_package(parent, result)
            except Exception:
                result.close()
                raise
        else: messagebox.showerror("Nie można otworzyć pakietu", result, parent=parent)
    threading.Thread(target=task, daemon=True).start(); poll()
