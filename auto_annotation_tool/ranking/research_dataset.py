"""Portable, read-only native scoring-reference bundles. No models or extraction."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import csv
import hashlib
import io
import json
import math
import os
import re
import stat
import uuid
import zipfile

from PIL import Image, ImageOps

SCHEMA = "alpr.dataset_package.v1"
MAX_ENTRY = 64 * 1024 * 1024
MAX_TOTAL = 2 * 1024 * 1024 * 1024
MAX_ENTRIES = 25000


def safe_name(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or "\\" in name or ":" in name or "%" in name or "\0" in name:
        raise ValueError("Unsafe package path")
    if str(path) != name or any(p in {"", ".", ".."} or p.endswith((" ", ".")) or
        re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", p) for p in path.parts):
        raise ValueError("Unsafe package path")
    return name


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(data):
    return json.loads(data.decode("utf-8-sig"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Non-finite JSON")))


def _finite_points(points, count, width, height):
    if not isinstance(points, list) or len(points) != count:
        return False
    return all(isinstance(p, list) and len(p) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in p)
               and 0 <= p[0] <= width and 0 <= p[1] <= height for p in points)


class DatasetPackage:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.sha256 = sha_file(self.path)
        self._zip = zipfile.ZipFile(self.path)
        try:
            self._validate()
        except BaseException:
            self._zip.close()
            raise

    def characteristics(self):
        """Describe source pixels/GT only; acquisition and visual causes remain unknown."""
        from statistics import median
        boxes = [p["bbox"] for scene in self.scenes for p in scene["plates"]]
        heights = [b[3] - b[1] for b in boxes]
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        def distribution(values):
            return {"n": len(values), "min": min(values) if values else None,
                    "median": median(values) if values else None, "max": max(values) if values else None}
        return {"schema": "alpr.dataset_characteristics.v1", "package_sha256": self.sha256,
                "populations": dict(self.counts), "domains": dict(Counter(s.get("domain", "UNKNOWN") for s in self.scenes)),
                "scenes_with_multiple_plates": sum(len(s["plates"]) > 1 for s in self.scenes),
                "negative_scenes": sum(not s["plates"] for s in self.scenes),
                "bbox_height_px": distribution(heights), "bbox_area_px2": distribution(areas),
                "bbox_height_histogram": {"<16": sum(h < 16 for h in heights),
                    "16-31": sum(16 <= h < 32 for h in heights), "32-63": sum(32 <= h < 64 for h in heights),
                    "64+": sum(h >= 64 for h in heights)},
                "coordinate_space": "exif_transposed_source_pixels", "acquisition_origin": "UNKNOWN",
                "selection_method": "UNKNOWN", "visual_difficulty_labels": "NOT_ADJUDICATED",
                "source_files": {name: self.files[name]["sha256"] for name in ("gt/scoring_reference.json", "gt/included_plates.json")},
                "inference_performed": False}

    def close(self):
        self._zip.close()

    def _validate(self):
        infos = self._zip.infolist()
        if len(infos) > MAX_ENTRIES or sum(i.file_size for i in infos) > MAX_TOTAL:
            raise ValueError("Package exceeds limits")
        seen = set()
        for i in infos:
            safe_name(i.filename)
            key = i.filename.casefold()
            if key in seen or i.is_dir() or i.flag_bits & 1:
                raise ValueError("Duplicate, directory or encrypted ZIP entry")
            seen.add(key)
            kind = stat.S_IFMT(i.external_attr >> 16)
            if kind not in (0, stat.S_IFREG):
                raise ValueError("Links and special files are forbidden")
            if i.file_size > MAX_ENTRY or (i.file_size > 1024 * 1024 and i.file_size / max(1, i.compress_size) > 1000):
                raise ValueError("ZIP entry exceeds limits")
        self.names = {i.filename for i in infos}
        self.manifest = None
        self.crop_bindings = {}
        if "package_manifest.json" in self.names:
            self.manifest = _json(self._zip.read("package_manifest.json"))
            m = self.manifest
            if m.get("schema") != SCHEMA or type(m.get("schema_version")) is not int or m.get("schema_version") != 1 or type(m.get("minimum_reader_version")) is not int or m.get("minimum_reader_version") != 1:
                raise ValueError("Unsupported dataset package version")
            records = m.get("files")
            if not isinstance(records, list):
                raise ValueError("Missing file manifest")
            excluded = {"package_manifest.json"}
            self.crop_bindings = m.get("crop_bindings", {})
        elif "MANIFEST_SHA256.csv" in self.names:
            records = [{"path": r["entry"], "sha256": r["sha256"], "size_bytes": int(r["bytes"])}
                       for r in csv.DictReader(io.StringIO(self._zip.read("MANIFEST_SHA256.csv").decode("utf-8-sig")))]
            excluded = {"MANIFEST_SHA256.csv"}
        else:
            raise ValueError("Missing supported dataset manifest")
        expected = {}
        for r in records:
            name = safe_name(r["path"])
            if name in expected or not re.fullmatch("[0-9a-f]{64}", r.get("sha256", "")):
                raise ValueError("Invalid or duplicate manifest record")
            expected[name] = r
        if set(expected) != self.names - excluded:
            raise ValueError("ZIP entries do not match manifest")
        self.files = expected
        for name, r in expected.items():
            if type(r["size_bytes"]) is not int or self._zip.getinfo(name).file_size != r["size_bytes"]:
                raise ValueError("ZIP size mismatch: " + name)
            digest = hashlib.sha256()
            with self._zip.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != r["sha256"]:
                raise ValueError("ZIP SHA mismatch: " + name)
        self.scenes = _json(self.bytes("gt/scoring_reference.json"))
        self.plates = _json(self.bytes("gt/included_plates.json"))
        if not isinstance(self.scenes, list) or not self.scenes or not isinstance(self.plates, list):
            raise ValueError("Missing native reference records")
        self.scene_by_sha = {}
        self.plate_by_id = {}
        by_ref = {}
        for scene in self.scenes:
            sh = scene.get("sha256")
            if sh in self.scene_by_sha:
                raise ValueError("Duplicate scene identity")
            entry = "scenes/" + safe_name(scene["file"])
            if entry not in expected or expected[entry]["sha256"] != sh:
                raise ValueError("Scene identity/reference mismatch")
            size = scene.get("image", {}).get("oriented_size")
            if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size) or size[0] * size[1] > 40_000_000:
                raise ValueError("Invalid oriented dimensions")
            self.scene_by_sha[sh] = scene
            for p in scene["plates"]:
                pid = p["plate_id"]
                if pid in by_ref or not _finite_points(p.get("quad"), 4, *size):
                    raise ValueError("Invalid or duplicate GT plate/quad")
                bbox = p.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4 or not all(type(v) in (int,float) and math.isfinite(v) for v in bbox) or not (0 <= bbox[0] < bbox[2] <= size[0] and 0 <= bbox[1] < bbox[3] <= size[1]):
                    raise ValueError("Invalid GT bbox")
                if type(p.get("pose_eligible")) is not bool or type(p.get("ocr_eligible")) is not bool:
                    raise ValueError("Missing eligibility decision")
                if p["ocr_eligible"] and (not isinstance(p.get("ground_truth_text"), str) or not p["ground_truth_text"]):
                    raise ValueError("Readable GT has no text")
                by_ref[pid] = (sh, p)
        self.missing_crops = []
        for p in self.plates:
            pid = p["plate_id"]
            if pid in self.plate_by_id or pid not in by_ref or p["source_file_sha256"] != by_ref[pid][0]:
                raise ValueError("Broken plate/scene reference")
            ref = by_ref[pid][1]
            if p.get("ground_truth_text") != ref.get("ground_truth_text"):
                raise ValueError("Conflicting GT text")
            self.plate_by_id[pid] = p
            crop = self.crop_bindings.get(pid)
            if crop is None:
                self.missing_crops.append(pid)
            else:
                safe_name(crop)
                if crop not in expected or expected[crop]["sha256"] != p.get("crop_sha256"):
                    raise ValueError("Missing or conflicting crop")
        if set(by_ref) != set(self.plate_by_id) or set(self.crop_bindings) - set(by_ref):
            raise ValueError("Incomplete GT/crop references")
        self.counts = {"images": len(self.scenes), "plates": len(by_ref),
                       "pose_eligible": sum(p["pose_eligible"] for _, p in by_ref.values()),
                       "ocr_eligible": sum(p["ocr_eligible"] for _, p in by_ref.values()),
                       "unreadable": sum(p.get("text_decision") == "excluded_unreadable" for _, p in by_ref.values()),
                       "characters": sum(len(p.get("characters", [])) for p in self.plates)}
        self.domains = dict(Counter(s.get("domain", "UNKNOWN") for s in self.scenes))
        if self.manifest:
            if self.manifest.get("populations") != self.counts or any(type(v) is not int for v in self.manifest["populations"].values()):
                raise ValueError("Population mismatch")
            if self.manifest.get("content_profile") == "reference_with_crops" and self.missing_crops:
                raise ValueError("Reference profile requires every crop")
            if self.manifest.get("results_available") is not False:
                raise ValueError("This reader supports reference-only packages; no silent result loss")

    def bytes(self, name):
        safe_name(name)
        if name not in self.files:
            raise ValueError("Resource is not declared: " + name)
        data = self._zip.read(name)
        if sha_bytes(data) != self.files[name]["sha256"]:
            raise ValueError("Resource changed: " + name)
        return data

    def image(self, scene_sha):
        scene = self.scene_by_sha[scene_sha]
        with Image.open(io.BytesIO(self.bytes("scenes/" + scene["file"]))) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Image dimensions exceed limit")
            oriented = ImageOps.exif_transpose(image)
            if list(oriented.size) != scene["image"]["oriented_size"]:
                raise ValueError("EXIF/image dimension mismatch")
            return oriented.convert("RGB")

    def crop(self, plate_id):
        if plate_id not in self.crop_bindings:
            return None
        with Image.open(io.BytesIO(self.bytes(self.crop_bindings[plate_id]))) as image:
            if image.width * image.height > 40_000_000:
                raise ValueError("Crop dimensions exceed limit")
            for c in self.plate_by_id[plate_id].get("characters", []):
                bbox = c.get("bbox")
                if not isinstance(bbox,list) or len(bbox)!=4 or not all(type(v) in (int,float) and math.isfinite(v) for v in bbox):
                    raise ValueError("Invalid character crop coordinates")
                if not (0 <= bbox[0] < bbox[2] <= image.width and 0 <= bbox[1] < bbox[3] <= image.height):
                    raise ValueError("Character bbox outside crop")
            return image.convert("RGB")


def upgrade_reference_package(source_path, target, *, crop_root=None):
    """Minimal adapter of an existing native archive; retains source/GT bytes."""
    target = Path(target)
    if target.exists():
        raise FileExistsError("Refusing to overwrite package")
    package = DatasetPackage(source_path)
    temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
    files, bindings = [], {}
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in sorted(package.files):
                if name.startswith(("scenes/", "gt/", "provenance/", "audit/")):
                    data = package.bytes(name)
                    archive.writestr(name, data)
                    files.append({"path": name, "sha256": sha_bytes(data), "size_bytes": len(data)})
            for pid, plate in package.plate_by_id.items():
                existing = package.crop_bindings.get(pid)
                if existing:
                    data = package.bytes(existing)
                elif crop_root is not None:
                    relative = safe_name(plate["crop_file"])
                    root = Path(crop_root).resolve()
                    crop_path = (root / relative).resolve()
                    if not crop_path.is_relative_to(root):
                        raise ValueError("Crop outside selected root")
                    if crop_path.stat().st_size > MAX_ENTRY:
                        raise ValueError("Source crop exceeds size limit")
                    data = crop_path.read_bytes()
                else:
                    continue
                if sha_bytes(data) != plate["crop_sha256"]:
                    raise ValueError("Source crop SHA mismatch: " + pid)
                suffix = PurePosixPath(plate["crop_file"]).suffix.lower()
                name = "crops/" + hashlib.sha256(pid.encode()).hexdigest() + suffix
                archive.writestr(name, data)
                bindings[pid] = name
                files.append({"path": name, "sha256": sha_bytes(data), "size_bytes": len(data)})
            if package.manifest is None and "README.md" in package.files:
                data = package.bytes("README.md")
                name = "provenance/source_README.md"
                archive.writestr(name, data)
                files.append({"path": name, "sha256": sha_bytes(data), "size_bytes": len(data)})
            description = ("# ALPR Desktop - pakiet referencyjny\n\n"
                "Otwieranie: Plik > Otworz pakiet badawczy.\n"
                "Zdjecia i natywny GT zachowano bajtowo. Populacje: " + json.dumps(package.counts) +
                "\nCropy dostepne: " + str(len(bindings)) + "/" + str(len(package.plates)) +
                ". Znaki GT maja wspolrzedne cropa. Zapisane predykcje: brak.\n"
                "To profil referencyjny, bez uruchamiania modeli. N/A Pose nie usuwa tablicy.\n"
                "Pochodzenie i warunki badawczego udostepnienia: provenance/source_README.md oraz audit/. "
                "Nie wywnioskowano nowej licencji ani niezaleznosci holdoutu.\n").encode("utf-8")
            archive.writestr("README.md", description)
            files.append({"path": "README.md", "sha256": sha_bytes(description), "size_bytes": len(description)})
            manifest = {"schema": SCHEMA, "schema_version": 1, "minimum_reader_version": 1,
                        "package_id": "dataset-" + uuid.uuid4().hex, "dataset_id": "sha256-" + package.files["gt/scoring_reference.json"]["sha256"],
                        "title": Path(source_path).stem, "created_at": datetime.now(timezone.utc).isoformat(),
                        "exporter_version": "native_reference_adapter_v1", "source_archive_sha256": package.sha256,
                        "status": "REFERENCE_ONLY", "results_available": False,
                        "content_profile": "reference_with_crops" if len(bindings)==len(package.plates) else "reference_partial_resources",
                        "populations": package.counts, "domains": package.domains,
                        "coordinate_policy": "native scoring_reference EXIF-oriented scenes; included_plates characters in crop pixels",
                        "crop_bindings": bindings, "files": files,
                        "provenance_status": "SOURCE_ARCHIVE_VERIFIED; ORIGINAL_ACQUISITION_UNKNOWN",
                        "distribution": "operator controls research distribution; no license inferred"}
            archive.writestr("package_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
        checked = DatasetPackage(temporary)
        try:
            for scene in checked.scenes:
                checked.image(scene["sha256"])
            for pid in checked.crop_bindings:
                checked.crop(pid)
        finally:
            checked.close()
        # Windows rename fails if destination exists; no replacement of user files.
        if target.exists():
            raise FileExistsError(target)
        os.rename(temporary, target)
        return target
    finally:
        package.close()
        if temporary.exists():
            temporary.unlink()
