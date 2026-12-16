"""Lightweight YOLO dataset preview for Z4/PZ1 variants."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

from ..config import PIL_AVAILABLE
from ..utils import get_image_files, safe_load_yaml
from .zoomable_canvas import ZoomableCanvas
from .z4_pz1_copy import EFFECTS as E
from .campaign_sidebar import ProjectSidebarToggle
from .app_theme_definitions import get_runtime_palette

if PIL_AVAILABLE:
    from PIL import Image, ImageDraw, ImageTk, ImageOps, ImageFont


def _resolve_dataset_root(dataset_path: str | Path | None) -> Path | None:
    raw = str(dataset_path or "").strip()
    if not raw:
        return None
    try:
        root = Path(raw)
    except Exception:
        return None
    if root.is_file():
        if root.name.lower() == "data.yaml":
            return root.parent
        return root.parent
    return root


def _load_class_names(dataset_root: Path) -> dict[int, str]:
    yaml_path = dataset_root / "data.yaml"
    try:
        payload = safe_load_yaml(yaml_path) or {}
    except Exception:
        payload = {}
    names = payload.get("names") if isinstance(payload, dict) else None
    result: dict[int, str] = {}
    if isinstance(names, list):
        for idx, name in enumerate(names):
            result[int(idx)] = str(name)
    elif isinstance(names, dict):
        for key, name in names.items():
            try:
                result[int(key)] = str(name)
            except Exception:
                pass
    return result


def _collect_dataset_items(dataset_root: Path) -> list[dict]:
    items: list[dict] = []
    for split in ("train", "val", "test"):
        images_dir = dataset_root / "images" / split
        labels_dir = dataset_root / "labels" / split
        if not images_dir.exists():
            continue
        try:
            images = get_image_files(images_dir)
        except Exception:
            images = []
        for image_path in images:
            items.append(
                {
                    "split": split,
                    "image": Path(image_path),
                    "label": labels_dir / f"{Path(image_path).stem}.txt",
                }
            )
    if not items and (dataset_root / "images").is_dir():
        # Source character datasets from PZ3 precede a train/val/test variant.
        for image_path in get_image_files(dataset_root / "images"):
            items.append(dict(split="źródłowe", image=Path(image_path),
                              label=dataset_root / "labels" / (Path(image_path).stem + ".txt")))
    return items


def _read_yolo_label(label_path: Path) -> list[list[float]]:
    if label_path is None:
        return []
    if not label_path.exists() or not label_path.is_file():
        return []
    rows: list[list[float]] = []
    try:
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                rows.append([float(part) for part in parts])
            except Exception:
                continue
    except Exception:
        return []
    return rows


class _AugmentationSources:
    """Read-only provenance lookup. A renamed file is resolved by bytes, never by _aug."""

    def __init__(self, dataset_root: Path):
        self.root = dataset_root.resolve()
        self.roots = [self.root]
        self.records = []
        self._hashes = {}
        self._paths = {}
        self._outputs = {}
        self._source_paths = {}
        self.material = {str((self.root/r["image_path"]).resolve()).casefold():r
                         for r in self._json(self.root/"metadata_manifest.json").get("items",[])
                         if r.get("image_path") and r.get("procedural_root")}
        manifest = self._json(self.root / "augmentation_manifest.json")
        self.declared_root = manifest.get("dataset_dir")

        def collect(batch):
            if not isinstance(batch, dict):
                return
            self.records.extend(row for row in batch.get("generated_files", []) if isinstance(row, dict))
            for previous in batch.get("previous_batches", []):
                collect(previous)

        collect(manifest)
        for name in ("augmentation_manifest.json", "augmentation_scope.json", "dataset_source_manifest.json", "train_composition.json"):
            metadata = self._json(self.root / name)
            for key in ("source_dataset_dir", "base_dataset_dir"):
                if metadata.get(key):
                    candidate = Path(metadata[key]).resolve()
                    if candidate.is_dir() and candidate not in self.roots:
                        self.roots.append(candidate)
        for record in self.records:
            path = self.path(record.get("image", ""), self.root)
            self._paths.setdefault(str(path).casefold(), []).append(record)
            digest = str(record.get("output_image_sha256") or "").lower()
            if digest:
                self._outputs.setdefault(digest, []).append(record)
            for root in self.roots:
                original = self.path(record.get("source_image", ""), root)
                self._source_paths.setdefault(str(original).casefold(), set()).add(record.get("source_image_sha256"))

    @staticmethod
    def _json(path):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def path(self, value, root):
        from ..training.augmentation_evidence import relative_path
        try:
            return relative_path(root, value, self.declared_root)
        except ValueError:
            return root / ".unresolved_manifest_path"

    def digest(self, path):
        try:
            stat = path.stat()
            stamp = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if stamp not in self._hashes:
                self._hashes[stamp] = hashlib.sha256(path.read_bytes()).hexdigest()
            return self._hashes[stamp]
        except OSError:
            return ""

    def _find(self, recorded_path, digest, *, labels=False):
        digest = str(digest or "").lower()
        if not recorded_path or not digest:
            return None
        for root in self.roots:
            path = self.path(recorded_path, root)
            if path.is_file() and self.digest(path) == digest:
                return path
        # Only the dataset(s) explicitly named by provenance are searched.
        for root in self.roots:
            folder = root / ("labels" if labels else "images")
            if not folder.is_dir():
                continue
            for path in folder.rglob("*.txt" if labels else "*"):
                if path.is_file() and (labels or path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}):
                    if self.digest(path) == digest:
                        return path
        return None

    def resolve(self, item):
        image = item["image"].resolve()
        candidates = self._paths.get(str(image).casefold(), [])
        if len({r.get("source_image_sha256") for r in candidates}) > 1:
            return {"synthetic": True, "source": None, "reason": "Niejednoznaczne pochodzenie obrazu."}
        record = candidates[0] if candidates else None
        digest = self.digest(image)
        if record is None and digest and digest in self._source_paths.get(str(image).casefold(), set()):
            return {"synthetic": False, "source": image, "source_label": item["label"]}
        if record is None:
            matches = self._outputs.get(digest, [])
            # Identical outputs with different source identities are ambiguous.
            identities = {r.get("source_image_sha256") for r in matches}
            if len(identities) == 1 and matches:
                record = matches[0]
            elif matches:
                return {"synthetic": True, "source": None, "reason": "Niejednoznaczne pochodzenie obrazu."}
        if record is None:
            return {"synthetic": False, "source": image, "source_label": item["label"]}
        result = {"synthetic": True, "source": None, "source_label": None, "record": record}
        expected = record.get("output_image_sha256")
        if expected and digest != expected.lower():
            result["reason"] = "Plik efektu różni się od zapisu w manifeście."
            return result
        result["source"] = self._find(record.get("source_image"), record.get("source_image_sha256"))
        result["source_label"] = self._find(record.get("source_label"), record.get("source_label_sha256"), labels=True)
        result["effect_label"] = self._find(record.get("label"), record.get("output_label_sha256"), labels=True)
        if result["source"] is not None and result["source"].samefile(image):
            result["source"] = None
            result["reason"] = "Manifest wskazuje ten sam plik jako efekt i oryginał."
        if result["source"] is None:
            result.setdefault("reason", "Nie odnaleziono obrazu źródłowego")
        return result


def _read_image(path):
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def save_dataset_comparison(dataset_root, item, destination, *, annotations=False, sources=None):
    """Export only the two saved rasters, with their own verified annotations."""
    dataset_root = Path(dataset_root).resolve()
    destination = Path(destination).resolve()
    sources = sources or _AugmentationSources(dataset_root)
    pair = sources.resolve(item)
    if not pair.get("synthetic") or pair.get("source") is None:
        raise ValueError(pair.get("reason", "Wybierz syntetyk z odnalezionym oryginałem."))
    if destination == pair["source"] or any(destination.is_relative_to(root) for root in sources.roots):
        raise ValueError("Zapisz planszę poza katalogiem datasetu. Obrazy źródłowe pozostają bez zmian.")
    if destination.exists() and destination.stat().st_nlink > 1:
        raise ValueError("Plik docelowy ma twarde dowiązania. Wybierz nową nazwę planszy.")
    if annotations and pair.get("source_label") is None:
        raise ValueError("Nie odnaleziono potwierdzonych anotacji oryginału. Możesz zapisać planszę bez anotacji.")
    record = pair.get("record", {})
    effect_label = pair.get("effect_label") or item["label"]
    if annotations and record.get("output_label_sha256") and sources.digest(effect_label) != record["output_label_sha256"]:
        raise ValueError("Anotacje efektu różnią się od zapisu w manifeście.")
    original, effect = _read_image(pair["source"]), _read_image(item["image"])
    if annotations:
        names = _load_class_names(dataset_root)
        _draw_annotations(original, _read_yolo_label(pair["source_label"]), names)
        _draw_annotations(effect, _read_yolo_label(effect_label), names)
    # No resizing: native raster pixels and aspect are retained on both sides.
    width = max(original.width, effect.width, 320)
    height = max(original.height, effect.height)
    margin, heading = max(16, width // 60), max(48, width // 22)
    board = Image.new("RGB", (2 * width + 3 * margin, height + heading + 2 * margin), "#eeeeee")
    draw = ImageDraw.Draw(board)
    try:
        font = ImageFont.truetype("segoeui.ttf", max(20, heading // 2))
    except OSError:
        font = ImageFont.load_default(size=max(20, heading // 2))
    for column, title, raster in ((0, "Oryginał", original), (1, "Efekt", effect)):
        x = margin + column * (width + margin)
        draw.text((x, margin), title, font=font, fill="#202020")
        board.paste(raster, (x + (width-raster.width)//2, margin+heading+(height-raster.height)//2))
    destination.parent.mkdir(parents=True, exist_ok=True)
    board.save(destination, format="PNG")
    return destination


def _draw_annotations(image, label_rows: list[list[float]], class_names: dict[int, str]):
    draw = ImageDraw.Draw(image)
    width, height = image.size

    def clamp(value: float, lower: float, upper: float) -> float:
        return max(lower, min(upper, float(value)))

    for row in label_rows:
        class_id = int(row[0])
        cx, cy, bw, bh = row[1:5]
        x1 = clamp((cx - bw / 2.0) * width, 0.0, float(max(0, width - 1)))
        y1 = clamp((cy - bh / 2.0) * height, 0.0, float(max(0, height - 1)))
        x2 = clamp((cx + bw / 2.0) * width, 0.0, float(max(0, width - 1)))
        y2 = clamp((cy + bh / 2.0) * height, 0.0, float(max(0, height - 1)))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        if x2 <= x1 or y2 <= y1:
            continue
        draw.rectangle((x1, y1, x2, y2), outline="#2ecc71", width=max(2, width // 320))

        label = class_names.get(class_id, str(class_id))
        label_w = max(42, len(label) * 7 + 10)
        label_h = 18
        label_x1 = clamp(x1, 0.0, float(max(0, width - 1)))
        label_x2 = clamp(label_x1 + label_w, 1.0, float(max(1, width)))
        if y1 >= label_h:
            label_y1 = y1 - label_h
            label_y2 = y1
        else:
            label_y1 = min(float(max(0, height - label_h)), y2)
            label_y2 = min(float(height), label_y1 + label_h)
        if label_y2 > label_y1 and label_x2 > label_x1:
            draw.rectangle((label_x1, label_y1, label_x2, label_y2), fill="#102418")
            draw.text((label_x1 + 4, label_y1 + 2), label, fill="#c8ffd7")

        keypoints = row[5:]
        points: list[tuple[float, float]] = []
        if len(keypoints) >= 6:
            step = 3 if len(keypoints) % 3 == 0 else 2
            for idx in range(0, len(keypoints), step):
                if idx + 1 >= len(keypoints):
                    break
                px = keypoints[idx] * width
                py = keypoints[idx + 1] * height
                visibility = keypoints[idx + 2] if step == 3 and idx + 2 < len(keypoints) else 1.0
                if visibility <= 0:
                    continue
                points.append((px, py))
        if len(points) >= 3:
            draw.line(points + [points[0]], fill="#ffd166", width=max(2, width // 360))
            radius = max(3, width // 260)
            for px, py in points:
                draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill="#ffd166")


def open_yolo_dataset_preview(host, dataset_path: str | Path | None,*,filter_name=''):
    if not PIL_AVAILABLE:
        messagebox.showerror("Podgląd datasetu", "Pillow jest niedostępny, więc podgląd obrazów nie może zostać otwarty.")
        return None

    dataset_root = _resolve_dataset_root(dataset_path)
    if dataset_root is None or not dataset_root.exists():
        messagebox.showerror("Podgląd datasetu", "Nie znaleziono katalogu datasetu do podglądu.")
        return None

    items = _collect_dataset_items(dataset_root)
    if not items:
        messagebox.showinfo("Podgląd datasetu", "Ten dataset nie zawiera obrazów w strukturze images/train, images/val lub images/test.")
        return None

    parent = getattr(host, "frame", None)
    root = parent.winfo_toplevel() if parent is not None else None
    window = tk.Toplevel(root or parent)
    window.title(f"Podgląd datasetu: {dataset_root.name}")
    window.geometry("1120x760")
    window.minsize(860, 560)
    try:
        window.transient(root)
    except Exception:
        pass

    class_names = _load_class_names(dataset_root)
    state = {"index": 0, "loaded_index": None, "photos": {}, "syncing_list": False,
             "effect": None, "original": None, "pair": {}, "labels": {}, "redraw": None,
             "fit": True, "syncing_view": False, "fullscreen": False, "list_visible": True}
    sources = _AugmentationSources(dataset_root)
    annotations_var = tk.BooleanVar(window, value=False)

    outer = ttk.Frame(window, padding=10)
    outer.pack(fill=tk.BOTH, expand=True)
    outer.columnconfigure(1, weight=1)
    outer.rowconfigure(1, weight=1)

    toolbar = ttk.Frame(outer)
    toolbar.grid(row=0, column=0, columnspan=2, sticky=tk.EW, pady=(0, 8))
    toolbar.columnconfigure(0, weight=1)
    ttk.Label(toolbar, text=f"{len(items)} obrazów"+(f' · {filter_name}' if filter_name else '')).grid(row=0, column=0, sticky=tk.W)

    list_frame = ttk.Frame(outer)
    list_frame.grid(row=1, column=0, sticky=tk.NS, padx=(0, 10))
    item_list = tk.Listbox(list_frame, width=30, activestyle="none", exportselection=False)
    item_scroll = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=item_list.yview)
    item_list.configure(yscrollcommand=item_scroll.set)
    item_list.pack(side=tk.LEFT, fill=tk.Y, expand=False)
    item_scroll.pack(side=tk.LEFT, fill=tk.Y)

    for item in items:
        label_count = len(_read_yolo_label(item["label"]))
        item_list.insert(tk.END, f"[{item['split']}] {item['image'].name}  ({label_count})")

    preview_frame = ttk.Frame(outer)
    preview_frame.grid(row=1, column=1, sticky=tk.NSEW)
    preview_frame.columnconfigure((0, 1), weight=1, uniform="images")
    preview_frame.rowconfigure(0, weight=1)
    panels, canvases, sizes, titles = {}, {}, {}, {}
    for column, key, title in ((0, "effect", "Efekt"), (1, "original", "Oryginał")):
        panel = ttk.Frame(preview_frame)
        panel.grid(row=0, column=column, sticky=tk.NSEW, padx=(0, 4) if column == 0 else (4, 0))
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(1, weight=1)
        titles[key]=ttk.Label(panel, text=title, font=("Segoe UI", 11, "bold"))
        titles[key].grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        canvas = ZoomableCanvas(panel, width=1, height=1, bg="#111111", highlightthickness=0)
        canvas.show_info = False
        canvas.grid(row=1, column=0, sticky=tk.NSEW)
        sizes[key] = tk.StringVar(window)
        ttk.Label(panel, textvariable=sizes[key]).grid(row=2, column=0, sticky=tk.W, pady=(4, 0))
        panels[key], canvases[key] = panel, canvas

    info_var = tk.StringVar(value="")
    info_label = ttk.Label(preview_frame, textvariable=info_var, justify=tk.LEFT, width=1)
    info_label.grid(row=1, column=0, columnspan=2, sticky=tk.EW, pady=(8, 0))
    info_label.bind("<Configure>", lambda event: info_label.configure(wraplength=max(1, event.width-6)))

    def redraw():
        state["redraw"] = None
        state["syncing_view"] = True
        for key, canvas in canvases.items():
            image = state.get(key)
            cw, ch = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
            if image is None:
                canvas.clear_image()
                sizes[key].set("")
                if key == "original" and state["pair"].get("synthetic"):
                    canvas.create_text(cw/2, ch/2, text="Nie odnaleziono obrazu źródłowego",
                                       fill="white", width=max(1, cw-24), justify=tk.CENTER)
                continue
            if state['fit'] or canvas.original_image is None:
                canvas.set_image_fit_to_view(image)
            else:
                canvas.set_image_preserve_view(image)
            sizes[key].set(f"{image.width} × {image.height} px · {round(canvas.zoom_level*100)}%")
        state["syncing_view"] = False

    def overlay(key, canvas):
        image=state.get(key)
        if image is None:return
        canvas.delete('dataset_annotations')
        if annotations_var.get():
            for row in state['labels'].get(key,[]):
                x,y,bw,bh=row[1:5]
                points=[(x-bw/2,y-bh/2),(x+bw/2,y-bh/2),(x+bw/2,y+bh/2),(x-bw/2,y+bh/2)]
                keypoints=row[5:]
                if len(keypoints)>=6:
                    step=3 if len(keypoints)%3==0 else 2
                    points=[(keypoints[i],keypoints[i+1]) for i in range(0,len(keypoints),step)
                            if step==2 or keypoints[i+2]>0]
                if len(points)<3:continue
                xy=[v for p in points+[points[0]] for v in canvas.image_to_canvas_coords(p[0]*image.width,p[1]*image.height)]
                canvas.create_line(*xy,fill='#22c8bf',width=2,tags=('dataset_annotations',))
        sizes[key].set(f"{image.width} × {image.height} px · {round(canvas.zoom_level*100)}%")
        if state['syncing_view']:return
        state['fit']=False
        state['syncing_view']=True
        try:
            other=canvases['original' if key=='effect' else 'effect']
            if other.original_image is None:return
            width,height=canvas._get_canvas_size();ox,oy=canvas.get_image_origin()
            cx=(width/2-ox)/(image.width*canvas.zoom_level);cy=(height/2-oy)/(image.height*canvas.zoom_level)
            fit=min(width/image.width,height/image.height)
            ow,oh=other._get_canvas_size();im=other.original_image
            other.zoom_level=canvas.zoom_level/fit*min(ow/im.width,oh/im.height)
            other.pan_data.update(x=ow/2-cx*im.width*other.zoom_level,y=oh/2-cy*im.height*other.zoom_level)
            other._apply_clamped_pan();other._update_display()
        finally:
            state['syncing_view']=False

    for key,canvas in canvases.items():
        canvas.set_overlay_renderer(lambda canvas,key=key:overlay(key,canvas))

    def fit_images():
        state['fit']=True;schedule_redraw()

    def one_to_one():
        state['fit']=False;state['syncing_view']=True
        for canvas in canvases.values():
            if canvas.original_image is not None:canvas.reset_view()
        state['syncing_view']=False

    def toggle_list():
        state['list_visible']=not state['list_visible']
        if state['list_visible']:list_frame.grid()
        else:list_frame.grid_remove()
        list_toggle.set_collapsed(not state['list_visible'])
        schedule_redraw()

    def toggle_fullscreen(_event=None):
        if not state['fullscreen']:
            state['window_geometry']=window.geometry();state['window_state']=window.state()
            state['normal_list_visible']=state['list_visible']
            if state['list_visible']:toggle_list()
            window.attributes('-fullscreen',True)
        else:
            window.attributes('-fullscreen',False)
            window.state(state['window_state'])
            if state['window_state']=='normal':window.geometry(state['window_geometry'])
            if state['list_visible']!=state['normal_list_visible']:toggle_list()
            controls.grid()
        state['fullscreen']=not state['fullscreen']
        full_button.configure(text='Powrót' if state['fullscreen'] else E['fullscreen'])
        schedule_redraw();return 'break'

    def schedule_redraw(_event=None):
        if state["redraw"] is None:
            state["redraw"] = window.after_idle(redraw)

    def render_current():
        idx = max(0, min(int(state.get("index", 0)), len(items) - 1))
        state["index"] = idx
        if state["loaded_index"] == idx:
            return
        state['fit']=True
        item = items[idx]
        state["effect"] = state["original"] = None
        state["labels"] = {}
        pair = sources.resolve(item)
        state["pair"] = pair
        synthetic = pair.get("synthetic", False)
        procedural = sources.material.get(str(item["image"].resolve()).casefold(),{})
        titles["original"].configure(text="Tablica proceduralna — baza" if procedural else "Oryginał")
        titles["effect"].configure(text="Wariant tablicy proceduralnej" if procedural else "Efekt")
        if synthetic:
            panels["effect"].grid()
            panels["original"].grid_configure(column=1, columnspan=1, padx=(4, 0))
        else:
            panels["effect"].grid_remove()
            panels["original"].grid_configure(column=0, columnspan=2, padx=0)
        warning = pair.get("reason", "")
        try:
            state["effect" if synthetic else "original"] = _read_image(item["image"])
            effect_label = pair.get("effect_label") or item["label"]
            effect_label_ok = (not synthetic or not pair.get("record", {}).get("output_label_sha256") or
                               sources.digest(effect_label) == pair["record"]["output_label_sha256"])
            if effect_label_ok:
                state["labels"]["effect" if synthetic else "original"] = _read_yolo_label(effect_label)
            else:
                warning = "Anotacje efektu różnią się od manifestu — nakładka została pominięta."
            if synthetic and pair.get("source"):
                state["original"] = _read_image(pair["source"])
                state["labels"]["original"] = _read_yolo_label(pair.get("source_label"))
                if pair.get("source_label") is None:
                    warning = "Brak potwierdzonych anotacji oryginału — pokazuję sam obraz."
        except Exception as exc:
            warning = f"Nie udało się odczytać obrazu: {exc}"
        state["loaded_index"] = idx
        export_button.configure(state="normal" if synthetic and state["original"] is not None and state["effect"] is not None else "disabled")
        origin_note=""
        if procedural:
            from ..synthetic_plates.grammar import NAMES
            origin_note=f" · syntetyk · {NAMES.get(procedural.get('category'), '')} · {procedural.get('text','')}"
            profile=procedural.get('effect_preset') or {}
            if profile:origin_note+=' · Profil: '+profile['name']+' · '+str(profile.get('version') or profile.get('profile_sha256',''))[:12]
        info_var.set(f"{idx+1}/{len(items)} · {item['split']}{origin_note} · {item['image'].name}" + (f"\n{warning}" if warning else ""))
        schedule_redraw()
        try:
            if item_list.curselection() != (idx,):
                state["syncing_list"] = True
                try:
                    item_list.selection_clear(0, tk.END)
                    item_list.selection_set(idx)
                    item_list.activate(idx)
                    item_list.see(idx)
                finally:
                    state["syncing_list"] = False
        except Exception:
            state["syncing_list"] = False
            pass

    def select_index(idx: int):
        state["index"] = max(0, min(int(idx), len(items) - 1))
        render_current()

    def on_list_select(_event=None):
        if bool(state.get("syncing_list")):
            return "break"
        selection = item_list.curselection()
        if selection:
            select_index(selection[0])
            return "break"
        return None

    def on_key(event=None):
        key = str(getattr(event, "keysym", "") or "").lower()
        if key in {"q", "left", "up", "prior"}:
            select_index(int(state["index"]) - 1)
            return "break"
        if key in {"e", "right", "down", "next", "space"}:
            select_index(int(state["index"]) + 1)
            return "break"
        if key == "home":
            select_index(0)
            return "break"
        if key == "end":
            select_index(len(items) - 1)
            return "break"
        if key == "escape":
            if state['fullscreen']:toggle_fullscreen()
            else:window.destroy()
            return "break"
        return None

    def bind_navigation(widget, *, replace: bool = False):
        sequences = (
            "<q>",
            "<Q>",
            "<e>",
            "<E>",
            "<Left>",
            "<Right>",
            "<Up>",
            "<Down>",
            "<Prior>",
            "<Next>",
            "<space>",
            "<Home>",
            "<End>",
            "<Escape>",
        )
        add = None if replace else "+"
        for sequence in sequences:
            try:
                widget.bind(sequence, on_key, add=add)
            except Exception:
                pass

    controls = ttk.Frame(outer)
    controls.grid(row=2, column=0, columnspan=2, sticky=tk.EW, pady=(10, 0))
    ttk.Label(
        controls,
        text="Q / ← poprzedni · E / → następny",
    ).pack(side=tk.LEFT)
    ttk.Button(controls, text="Poprzedni", command=lambda: select_index(int(state["index"]) - 1)).pack(side=tk.LEFT, padx=(12, 0))
    ttk.Button(controls, text="Następny", command=lambda: select_index(int(state["index"]) + 1)).pack(side=tk.LEFT, padx=(6, 0))
    ttk.Button(controls, text="Zamknij", command=window.destroy).pack(side=tk.RIGHT)

    def export_comparison(annotations=False):
        item = items[state["index"]]
        destination = filedialog.asksaveasfilename(parent=window, title="Zapisz porównanie",
            defaultextension=".png", initialfile=f"{item['image'].stem}_porownanie.png",
            filetypes=(("Plansza PNG", "*.png"),))
        if not destination:
            return
        try:
            save_dataset_comparison(dataset_root, item, destination, annotations=annotations, sources=sources)
            info_var.set(f"Zapisano planszę: {Path(destination).name}")
        except Exception as exc:
            messagebox.showerror("Zapis porównania", str(exc), parent=window)

    ttk.Checkbutton(toolbar, text="Pokaż anotacje", variable=annotations_var,
                    command=schedule_redraw).grid(row=0, column=1, padx=8)
    export_button = ttk.Menubutton(toolbar, text="Zapisz porównanie…")
    export_button.grid(row=0, column=2)
    export_menu = tk.Menu(export_button, tearoff=False)
    export_menu.add_command(label="Bez anotacji…", command=lambda: export_comparison(False))
    export_menu.add_command(label="Z anotacjami…", command=lambda: export_comparison(True))
    export_button.configure(menu=export_menu)
    ttk.Button(toolbar,text='Dopasuj',command=fit_images).grid(row=0,column=3,padx=(6,0))
    ttk.Button(toolbar,text='1:1',command=one_to_one,width=4).grid(row=0,column=4,padx=(4,0))
    full_button=ttk.Button(toolbar,text=E['fullscreen'],command=toggle_fullscreen)
    full_button.grid(row=0,column=5,padx=(4,0))
    list_toggle=ProjectSidebarToggle(toolbar,get_runtime_palette(host),toggle_list,
        collapsed_text='Lista',expanded_text='Lista',side='left')
    list_toggle.grid(row=0,column=6,padx=(4,0))
    sampling = ttk.Combobox(toolbar, width=13, state='readonly', values=(E['smooth'], E['pixels']))
    sampling.current(0)
    sampling.grid(row=0, column=7, padx=(4, 0))
    def filter_changed(event=None):
        method = Image.Resampling.NEAREST if sampling.current() == 1 else Image.Resampling.LANCZOS
        state['syncing_view'] = True
        try:
            for canvas in canvases.values():
                canvas.resampling_quality = method
                canvas._update_display()
        finally:
            state['syncing_view'] = False
    sampling.bind("<<ComboboxSelected>>", filter_changed)
    sampling.bind("<MouseWheel>", lambda e: "break")
    filter_changed()
    window.bind('<F11>',toggle_fullscreen)

    item_list.bind("<<ListboxSelect>>", on_list_select)
    # The listbox has native Up/Down class bindings. Replace them on the
    # widget so one source of truth drives both selection and preview.
    bind_navigation(item_list, replace=True)
    bind_navigation(window)
    for canvas in canvases.values():
        bind_navigation(canvas)
        canvas.bind("<Configure>", schedule_redraw, add="+")
    # Native-window acceptance can inspect this existing view without a second UI.
    window._dataset_preview = dict(state=state, items=items, sources=sources, select=select_index,
        canvases=canvases, panels=panels, annotations=annotations_var, redraw=schedule_redraw,
        export=export_comparison, listbox=item_list,fullscreen=toggle_fullscreen,toggle_list=toggle_list,
        fit=fit_images,one_to_one=one_to_one,sampling=sampling)
    item_list.selection_set(0)
    render_current()
    try:
        window.focus_set()
        item_list.focus_set()
    except Exception:
        pass
    return window
