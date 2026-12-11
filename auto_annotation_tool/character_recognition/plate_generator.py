#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generator wyciętych, prostowanych i ZNORMALIZOWANYCH ROZMIAROWO tablic.
"""

from pathlib import Path
from typing import List, Tuple, Optional, Dict
import json
import numpy as np

from ..config import logger, CV2_AVAILABLE, cv2
from ..rectification import PlateRectifier
from ..data_models import ImageAnnotation, Detection
from ..plate_ground_truth import (
    PLATE_LAYOUT_GT_ATTR,
    PLATE_LAYOUT_TWO_ROW,
    normalize_plate_ground_truth_text,
    normalize_plate_layout_gt,
    ground_truth_reference_metadata,
)
from ..gt_pack import fingerprint_image_identity
from ..gt_resource_companions import (
    open_gt_pack_sources,
    resolve_plate_revision_provenance,
)


class PlateGenerator:
    """Generuje wycięte i znormalizowane rozmiarowo tablice z detections."""
    
    def __init__(
        self,
        output_dir: Path,
        gt_pack_paths: Optional[List[Path]] = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir = self.output_dir / "images"
        self.metadata_file = self.output_dir / "metadata.json"
        
        self.images_dir.mkdir(exist_ok=True)
        
        self.metadata = {}
        self.plate_counter = 0
        self._classification_roots = set()
        self._classification_data = {}
        self.failures = []
        self.gt_pack_sources = open_gt_pack_sources(
            list(gt_pack_paths or [])
        )

    @staticmethod
    def _safe_int(value, default=None):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_json_list(value):
        if isinstance(value, list):
            return [str(item or "").strip().upper() for item in value if str(item or "").strip()]
        raw_value = str(value or "").strip()
        if not raw_value:
            return []
        try:
            parsed = json.loads(raw_value)
        except Exception:
            parsed = []
        if not isinstance(parsed, list):
            return []
        return [str(item or "").strip().upper() for item in parsed if str(item or "").strip()]

    @staticmethod
    def _safe_string_list(value):
        if isinstance(value, list):
            return [
                str(item or "").strip()
                for item in value
                if str(item or "").strip()
            ]
        raw_value = str(value or "").strip()
        if not raw_value:
            return []
        try:
            parsed = json.loads(raw_value)
        except Exception:
            return [raw_value]
        if not isinstance(parsed, list):
            return [raw_value]
        return [
            str(item or "").strip()
            for item in parsed
            if str(item or "").strip()
        ]

    def generate_from_annotations(self,
                                 source_image_path: Path,
                                 annotation: ImageAnnotation,
                                 rectify: bool = True,
                                 do_deskew: bool = False,
                                 enhance_contrast: bool = False,
                                 interpolation: str = "linear",
                                 sharpen: float = 0.0,
                                 progress_callback: Optional[callable] = None,
                                 model_input_contract: dict | None = None,
                                 ) -> List[Tuple[Path, Detection]]:
        """
        Generuje wycięte tablice z anotacji pojazdu (Inteligentna normalizacja).
        """
        if not CV2_AVAILABLE:
            logger.error("OpenCV niedostępny")
            return []
        
        try:
            source_image = cv2.imread(str(source_image_path))
            if source_image is None:
                logger.error(f"Nie można załadować: {source_image_path}")
                return []
            if (annotation.width,annotation.height)!=(source_image.shape[1],source_image.shape[0]):
                raise ValueError('Wymiary anotacji nie odpowiadają obrazowi po dekodowaniu. Sprawdź orientację fotografii i GT.')
            if not rectify or do_deskew or enhance_contrast or sharpen or interpolation != 'linear':
                raise ValueError('Nowe wycinki MZ korzystają z jednej rektyfikacji liniowej, bez dodatkowych korekt obrazu.')

            source_identity = {}
            try:
                source_identity = fingerprint_image_identity(source_image_path)
            except Exception as exc:
                logger.debug(
                    f"Nie udało się wyliczyć identity obrazu źródłowego "
                    f"{source_image_path}: {exc}"
                )
            from ..ranking.scene_classification import carry_training, read, FILENAME
            source_root=Path(source_image_path).parent
            if source_root not in self._classification_roots:
                carry_training(self.output_dir,[self.output_dir,source_root])
                self._classification_roots.add(source_root)
                self._classification_data=read(self.output_dir/FILENAME) if (self.output_dir/FILENAME).is_file() else {}
            classification=self._classification_data
            source_sha=source_identity.get('source_file_sha256')
            
            results = []
            plates = annotation.plates
            
            for plate_idx, plate_detection in enumerate(plates):
                if progress_callback:
                    progress_callback(plate_idx + 1, len(plates), source_image_path.name)
                
                attributes = dict(plate_detection.attributes or {})
                plate_layout_gt = normalize_plate_layout_gt(
                    attributes.get(PLATE_LAYOUT_GT_ATTR),
                    default="",
                )
                layout_gt_explicit = bool(plate_layout_gt)

                x1, y1, x2, y2 = plate_detection.bbox
                try:
                    stored_geometry = attributes.get('alpr_quad_geometry') or {}
                    if isinstance(stored_geometry, str):
                        stored_geometry = json.loads(stored_geometry)
                    if stored_geometry.get('bbox_fallback') and not stored_geometry.get('manual_edit'):
                        raise ValueError('Obrys bbox nie jest potwierdzoną anotacją narożników tablicy.')
                    trace = PlateRectifier.mz_geometry(plate_detection.polygon,
                        (source_image.shape[1], source_image.shape[0]),
                        layout_gt=attributes.get(PLATE_LAYOUT_GT_ATTR) or '')
                    target_w, target_h = trace['output_size']
                    plate_image = cv2.warpPerspective(source_image, np.asarray(trace['source_to_crop']),
                        (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(0, 0, 0))
                    trace.update(schema='alpr.mz_image_preparation.v2',
                        requested_rectify=True,rectification_applied=True,rectification_status='APPLIED',
                        bbox_fallback=False,crop_mode='homography',
                        source_image=str(source_image_path.resolve()),source_file_sha256=source_sha,
                        source_size=[source_image.shape[1],source_image.shape[0]],source_bbox=[x1,y1,x2,y2],
                        source_plate_quads=[[[float(x),float(y)] for x,y in p.polygon] if p.polygon else None for p in plates],
                        interpolation='linear',rectified_size=[target_w,target_h],
                        output_aspect_ratio=target_w/target_h,final_resize_from=None,final_resize_interpolation=None,
                        deskew_applied=False,contrast_applied=False,sharpen_applied=False,letterbox_applied=False,
                        storage='JPEG',raster_equivalence='GEOMETRY_CONTRACT; JPEG storage and Canvas/OpenCV sampling are not bit-identical')
                    trace.update(PlateRectifier.mz_model_input_evidence(model_input_contract,(target_w,target_h)))
                    is_square = target_h == 128
                except (ValueError,TypeError,cv2.error) as error:
                    self.failures.append(dict(source_image=str(source_image_path),plate_index=plate_idx,
                        plate_annotation_id=attributes.get('plate_annotation_id'),
                        profile=PlateRectifier.MZ_PREPARATION_PROFILE,
                        source_quad=plate_detection.polygon,source_bbox=list(plate_detection.bbox),
                        plate_layout_gt=attributes.get(PLATE_LAYOUT_GT_ATTR),
                        rectification_status='REJECTED',bbox_fallback=False,error=str(error)))
                    continue

                # =========================================================
                # 4. ZAPIS I METADANE
                # =========================================================
                plate_id = f"plate_{self.plate_counter:06d}"
                plate_filename = f"{plate_id}.jpg"
                plate_path = self.images_dir / plate_filename
                
                cv2.imwrite(str(plate_path), plate_image)
                attributes = dict(plate_detection.attributes or {})
                source_expected_text = str(
                    attributes.get("source_expected_text")
                    or attributes.get("expected_text")
                    or ""
                ).strip().upper()
                source_expected_texts = self._safe_json_list(attributes.get("source_expected_texts"))
                source_plate_index = self._safe_int(attributes.get("source_plate_index"), plate_idx)
                source_plate_count = self._safe_int(attributes.get("source_plate_count"), len(plates))
                ground_truth_text = normalize_plate_ground_truth_text(
                    attributes.get("ground_truth_text")
                )
                ground_truth_source = str(
                    attributes.get("ground_truth_source") or ""
                ).strip()
                source_annotation_id = str(
                    attributes.get("plate_annotation_id") or ""
                ).strip()
                source_geometry_hash = str(
                    attributes.get("source_geometry_hash") or ""
                ).strip()
                source_gt_hash = str(
                    attributes.get("source_gt_hash") or ""
                ).strip()
                declared_geometry_revision_id = str(
                    attributes.get("source_geometry_revision_id")
                    or attributes.get("geometry_revision_id")
                    or ""
                ).strip()
                declared_gt_revision_id = str(
                    attributes.get("source_gt_revision_id")
                    or attributes.get("ground_truth_revision_id")
                    or ""
                ).strip()
                declared_geometry_revision_ids = self._safe_string_list(
                    attributes.get("source_geometry_revision_ids")
                )
                declared_gt_revision_ids = self._safe_string_list(
                    attributes.get("source_gt_revision_ids")
                )

                provenance = {}
                if (
                    self.gt_pack_sources
                    and source_annotation_id
                    and str(source_identity.get("image_id") or "").strip()
                ):
                    provenance = resolve_plate_revision_provenance(
                        self.gt_pack_sources,
                        image_id=str(source_identity.get("image_id") or ""),
                        plate_id=source_annotation_id,
                        polygon=list(plate_detection.polygon or []),
                        image_width=int(source_identity.get("width", 0) or 0),
                        image_height=int(source_identity.get("height", 0) or 0),
                        ground_truth_text=ground_truth_text,
                    )

                if self.gt_pack_sources:
                    source_geometry_revision_ids = list(
                        provenance.get("geometry_revision_ids", []) or []
                    )
                    source_gt_revision_ids = list(
                        provenance.get("ground_truth_revision_ids", []) or []
                    )
                    source_geometry_revision_id = str(
                        provenance.get("source_geometry_revision_id") or ""
                    ).strip()
                    source_gt_revision_id = str(
                        provenance.get("source_gt_revision_id") or ""
                    ).strip()
                else:
                    source_geometry_revision_ids = list(
                        declared_geometry_revision_ids
                    )
                    source_gt_revision_ids = list(
                        declared_gt_revision_ids
                    )
                    source_geometry_revision_id = declared_geometry_revision_id
                    source_gt_revision_id = declared_gt_revision_id
                    if source_geometry_revision_id and not source_geometry_revision_ids:
                        source_geometry_revision_ids = [source_geometry_revision_id]
                    if source_gt_revision_id and not source_gt_revision_ids:
                        source_gt_revision_ids = [source_gt_revision_id]
                
                self.metadata[plate_id] = {
                    'material_origin':classification.get('material_origin_by_sha256',{}).get(source_sha,'unknown'),
                    'image_preparation': trace,
                    'source_plate_metrics': dict(bbox_width_px=x2-x1,bbox_height_px=y2-y1,
                        bbox_area_fraction=(x2-x1)*(y2-y1)/(source_image.shape[0]*source_image.shape[1]),
                        scope='source_photograph_pixels',physical_distance=None),
                    **classification.get('groups_by_sha256',{}).get(source_sha,{}),
                    'source_image': str(source_image_path),
                    'source_image_name': source_image_path.name,
                    'source_image_id': str(
                        source_identity.get("image_id") or ""
                    ).strip() or None,
                    'source_file_sha256': str(
                        source_identity.get("source_file_sha256") or ""
                    ).strip() or None,
                    'source_bbox': [float(x) for x in plate_detection.bbox],
                    'source_polygon': (
                        [[float(px), float(py)] for px, py in list(plate_detection.polygon or [])[:4]]
                        if plate_detection.polygon else None
                    ),
                    'is_square': bool(is_square),  # Zapisujemy typ, może się przydać do YOLO
                    'source_plate_index': source_plate_index,
                    'source_plate_count': source_plate_count,
                    'source_annotation_id': source_annotation_id or None,
                    'source_object_key': attributes.get('source_object_key'),
                    'source_geometry_hash': source_geometry_hash or None,
                    'source_gt_hash': source_gt_hash or None,
                    'source_geometry_revision_id': (
                        source_geometry_revision_id or None
                    ),
                    'source_geometry_revision_ids': list(
                        source_geometry_revision_ids
                    ),
                    'source_gt_revision_id': source_gt_revision_id or None,
                    'source_gt_revision_ids': list(
                        source_gt_revision_ids
                    ),
                    'ground_truth_text': ground_truth_text or None,
                    **ground_truth_reference_metadata(attributes),
                    'ground_truth_source': ground_truth_source or None,
                    'source_expected_text': source_expected_text or None,
                    'source_expected_texts': source_expected_texts,
                    'source_expected_text_source': str(
                        attributes.get("source_expected_text_source") or ""
                    ).strip() or None,
                    'ocr_text': str(plate_detection.text) if plate_detection.text else None,
                    'ocr_confidence': float(plate_detection.text_confidence) if plate_detection.text_confidence else 0.0,
                    'detection_confidence': float(plate_detection.confidence),
                    'plate_layout_gt': plate_layout_gt if layout_gt_explicit else None,
                    'plate_layout_override': plate_layout_gt if layout_gt_explicit else None,
                    'plate_layout': (
                        plate_layout_gt
                        if layout_gt_explicit
                        else ('two_row_candidate' if is_square else 'single_row')
                    ),
                    'layout_row_count': (
                        (2 if plate_layout_gt == PLATE_LAYOUT_TWO_ROW else 1)
                        if layout_gt_explicit
                        else (0 if is_square else 1)
                    ),
                    'layout_confidence': (
                        1.0 if layout_gt_explicit
                        else (0.35 if is_square else 0.55)
                    ),
                    'layout_source': (
                        'z2_ground_truth'
                        if layout_gt_explicit
                        else 'plate_aspect'
                    ),
                    'plate_attributes': attributes,
                }

                # Nowy crop PZ1 nie niesie historycznych pól filename-derived.
                if attributes.get('external_character_boxes'):
                    from ..project_resource_import import project_character_boxes
                    transferred=project_character_boxes(attributes['external_character_boxes'],trace,
                        accepted_source=(attributes.get('character_reference_provider') or attributes.get('source_provider')) in ('wasilewski','uc3m') and attributes.get('character_reference_requires_review')!='true')
                    self.metadata[plate_id].update(transferred)
                if source_annotation_id:
                    self.metadata[plate_id].pop('source_expected_text', None)
                    self.metadata[plate_id].pop('source_expected_texts', None)
                    self.metadata[plate_id].pop('source_expected_text_source', None)
                
                plate_detection.plate_id = plate_id
                plate_detection.plate_path = str(plate_path)
                
                results.append((plate_path, plate_detection))
                self.plate_counter += 1
            
            return results
        except Exception as e:
            logger.error(f"Błąd generowania tablic: {e}")
            self.failures.append(dict(source_image=str(source_image_path),error=str(e),profile=PlateRectifier.MZ_PREPARATION_PROFILE))
            return []
    
    def save_metadata(self) -> bool:
        try:
            if self.failures:
                (self.output_dir/'generation_failures.json').write_text(json.dumps(self.failures,ensure_ascii=False,indent=2),encoding='utf-8')
            with open(self.metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            logger.error(f"Błąd zapisu metadanych: {e}")
            return False
    
    def get_summary(self) -> Dict:
        return {
            'total_plates_generated': self.plate_counter,
            'output_dir': str(self.output_dir),
            'images_count': len(list(self.images_dir.glob('*.jpg'))),
            'metadata_file': str(self.metadata_file),
        }
