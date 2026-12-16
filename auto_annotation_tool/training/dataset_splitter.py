#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elastyczny podział datasetu.
"""

import shutil
import random
import copy
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable

from ..config import CONFIG, logger
from ..utils import safe_load_yaml
from ..dataset_split_assignment import build_group_assignment, validate_group_assignment
from ..ranking.scene_classification import carry_training, bind_source_groups, FILENAME


class DatasetSplitter:
    """
    Elastyczny podział datasetu YOLO.
    
    Obsługuje:
    - Podział train/val/test z dowolnymi proporcjami
    - Stratyfikację (równomierny rozkład)
    - Zachowanie istniejącego podziału
    - Scalanie wielu datasetów
    """
    
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
    
    def split_dataset(self,
                      source_dir: Path,
                      output_dir: Path,
                      ratios: Dict[str, float],
                      progress_callback: Optional[Callable[[int, int, str], None]] = None,
                      *, allow_new_experiment_split: bool = False, allow_known_derivatives: bool = False
                      ) -> Tuple[bool, str, Dict]:
        """
        Dzieli dataset według podanych proporcji.
        
        Args:
            source_dir: Źródłowy dataset (z images/ i labels/)
            output_dir: Folder wyjściowy
            ratios: {"train": 0.7, "val": 0.2, "test": 0.1}
            progress_callback: Callback postępu
            
        Returns:
            (success, message, stats)
        """
        # Walidacja
        total_ratio = sum(ratios.values())
        if abs(total_ratio - 1.0) > 0.01:
            return False, f"Proporcje muszą sumować się do 1.0 (jest {total_ratio})", {}
        
        source_dir = Path(source_dir)
        output_dir = Path(output_dir)

        augmentation_path=source_dir/'augmentation_manifest.json'
        if augmentation_path.is_file():
            try:generated=json.loads(augmentation_path.read_text(encoding='utf-8-sig')).get('generated_files')
            except (OSError,ValueError,TypeError) as exc:return False,f'Nie można sprawdzić pochodzenia wariantu: {exc}',{}
            if generated and not allow_known_derivatives:
                return False,'Ten wariant zawiera już syntetyki. Użyj go bezpośrednio w treningu albo świadomie wybierz jego oryginalną bazę do nowego eksperymentu.',{}

        prepared=(source_dir/'data.yaml').is_file() and (source_dir/'images/train').is_dir() and (source_dir/'images/val').is_dir()
        if prepared and not allow_new_experiment_split:
            return False, 'Ten dataset ma już zapisany podział. Użyj gotowego splitu; zmiana podziału wymaga osobnego eksperymentu na uprawnionej puli.', {}

        manifest_path = source_dir / "metadata_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
                if prepared and manifest.get('split_frozen') and manifest.get('external_reference'):
                    return False, 'Zewnętrzna baza zawiera zamrożony podział i chroniony test. Nie można dzielić jej ponownie.', {}
                if manifest.get("dataset_type") == "char_yolo_detect":
                    augmentation=source_dir/'augmentation_manifest.json'
                    if not allow_known_derivatives and augmentation.is_file() and json.loads(augmentation.read_text(encoding='utf-8-sig')).get('generated_files'):
                        return False,'Ten wariant zawiera już syntetyki. Podziel zbiór źródłowy, potem wygeneruj syntetyki tylko dla nowego train.',{}
                    return self._split_character_groups(source_dir, output_dir, ratios, manifest, progress_callback,allow_known_derivatives=allow_known_derivatives)
            except (ValueError, OSError, TypeError, KeyError) as exc:
                logger.exception("Nie udało się przygotować grupowego splitu datasetu źródłowego")
                return False, f"Niepoprawny manifest źródłowy: {exc}", {}
        
        if allow_known_derivatives:
            return False,'Podział MZ wymaga zweryfikowanego manifestu fotografii źródłowych; wybierz bazę z pochodzeniem.',{}

        # Zbierz wszystkie obrazy
        all_images = []
        
        for split in ["train", "val", "test", ""]:
            img_dir = source_dir / "images" / split if split else source_dir / "images"
            lbl_dir = source_dir / "labels" / split if split else source_dir / "labels"
            if split and not img_dir.exists():
                alt_img_dir = source_dir / split / "images"
                alt_lbl_dir = source_dir / split / "labels"
                if alt_img_dir.exists():
                    img_dir = alt_img_dir
                    lbl_dir = alt_lbl_dir
            if img_dir.exists():
                for img_path in img_dir.iterdir():
                    if img_path.suffix.lower() in CONFIG.IMAGE_EXTENSIONS:
                        # Znajdź odpowiadającą etykietę
                        lbl_path = lbl_dir / (img_path.stem + ".txt")
                        
                        if lbl_path.exists():
                            all_images.append({
                                "image": img_path,
                                "label": lbl_path,
                                "name": img_path.name
                            })
        
        if not all_images:
            return False, "Nie znaleziono obrazów z etykietami", {}
        
        from .scene_split import (assign_scene_splits, dataset_scene_hashes, scene_groups,
                                  check_new_split_destination, save_scene_assignment)
        try:
            check_new_split_destination(source_dir, output_dir)
            cfg = safe_load_yaml(source_dir / "data.yaml") if (source_dir / "data.yaml").is_file() else {}
            role = "character" if len((cfg or {}).get("names") or []) == 36 and not (cfg or {}).get("kpt_shape") else "plate"
            source_hashes = dataset_scene_hashes(source_dir, [row["image"] for row in all_images], role=role)
            splits_data, assignment = assign_scene_splits(
                all_images, ratios, seed=self.random_seed, source_hashes=source_hashes, source_groups=scene_groups(source_dir))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return False, str(exc), {}
        n_total = len(all_images)
        
        # Utwórz strukturę
        for split_name in ratios.keys():
            (output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
            (output_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        
        # Kopiuj pliki
        stats = {split: 0 for split in ratios.keys()}
        stats["total"] = 0
        
        processed = 0
        for split_name, items in splits_data.items():
            for item in items:
                if progress_callback:
                    processed += 1
                    progress_callback(processed, n_total, item["name"])
                
                # Kopiuj obraz
                dst_img = output_dir / "images" / split_name / item["name"]
                shutil.copy2(item["image"], dst_img)
                
                # Kopiuj etykietę
                dst_lbl = output_dir / "labels" / split_name / item["label"].name
                shutil.copy2(item["label"], dst_lbl)
                
                stats[split_name] += 1
                stats["total"] += 1
        
        # Kopiuj/utwórz data.yaml
        self._create_data_yaml(source_dir, output_dir, list(ratios.keys()))
        save_scene_assignment(output_dir, assignment)
        carry_training(output_dir,[source_dir])
        
        return True, f"Podzielono {stats['total']} obrazów", stats
    
    def _split_character_groups(self, source_dir, output_dir, ratios, manifest, progress_callback,*,allow_known_derivatives=False):
        """The Z4 char Detect path keeps declared source groups together."""
        if output_dir.resolve() == source_dir.resolve() or source_dir.resolve() in output_dir.resolve().parents:
            raise ValueError("Split output must be outside the source dataset")
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError("Split output must be empty")
        source_sha = hashlib.sha256((source_dir / "metadata_manifest.json").read_bytes()).hexdigest()
        manifest=copy.deepcopy(manifest)
        if manifest.get('mz_project_binding'):
            from .mz_project_material import validate_binding
            from ..synthetic_plates.batch import sha
            validate_binding(manifest['mz_project_binding'],CONFIG.WORKSPACE_DIR)
            for item in manifest['items']:
                if item.get('mz_project_sample'):
                    for key,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
                        if sha(source_dir/item[key])!=item[digest]:raise ValueError('Zmieniono pliki kwalifikowanego eksportu.')
        parents={};old_augmentations=[]
        if allow_known_derivatives:
            from .pz1_protocol import prepare_real_lineage_for_split
            manifest,parents,old_augmentations=prepare_real_lineage_for_split(source_dir,manifest)
        if (source_dir/FILENAME).is_file():bind_source_groups(manifest['items'],source_dir/FILENAME)
        assignment = build_group_assignment(manifest, source_dataset_id=str(manifest.get("dataset_id") or source_dir.name),
            source_manifest_sha256=source_sha, ratios=ratios, seed=self.random_seed,derivative_parent_by_pid=parents)
        for row in assignment["items"]:
            for key in ("source_image_path", "source_label_path"):
                path = source_dir / row[key]
                if not path.resolve().is_relative_to(source_dir.resolve()) or not path.is_file():
                    raise ValueError("Missing or external source file: " + row[key])
        split_by_pid = {row["source_item_id"]: row for row in assignment["items"]}
        stats = {split: 0 for split in ratios}
        for index, row in enumerate(assignment["items"], 1):
            for source_key, destination_key in [("source_image_path", "image_path"), ("source_label_path", "label_path")]:
                destination = output_dir / row[destination_key]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_dir / row[source_key], destination)
            stats[row["split"]] += 1
            if progress_callback:
                progress_callback(index, len(assignment["items"]), row["source_item_id"])
        for split in ratios:
            (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        self._create_data_yaml(source_dir, output_dir, list(ratios))
        derived = copy.deepcopy(manifest)
        derived['items']=[row for row in derived['items'] if row['pid'] in split_by_pid]
        derived.update(split_enabled=True, split_seed=self.random_seed, source_dataset_id=assignment["source_dataset_id"],
            source_manifest_sha256=source_sha, split_assignment_manifest="split_assignment_manifest.json",
            assignment_sha256=assignment["assignment_sha256"], augmentation_mode="source_only", requested_images=0, generated_images=0)
        if allow_known_derivatives:derived.update(protocol='real_mixed',evaluation_domain='real')
        for item in derived["items"]:
            row = split_by_pid[item["pid"]]
            item.update(split=row["split"], group_id=row["group_id"], crop_identity=row["crop_identity"],
                image_path=row["image_path"], label_path=row["label_path"])
        for name, payload in [("metadata_manifest.json", derived), ("split_assignment_manifest.json", assignment)]:
            (output_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if parents:
            from .pz1_procedural_plan import clone
            by_image={str((source_dir/row['source_image_path']).resolve()):row for row in assignment['items']}
            generated=[]
            for record in old_augmentations:
                row=by_image.get(str((source_dir/record['image']).resolve()))
                if row is None:continue
                record=clone(record);record.update(image=row['image_path'],label=row['label_path'])
                for key in ('source_image','source_label'):record[key]=str((source_dir/record[key]).resolve())
                generated.append(record)
            (output_dir/'augmentation_manifest.json').write_text(json.dumps(dict(schema='alpr.augmentation.v1',generated_files=generated,
                source_dataset_dir=str(source_dir.resolve()),stats=dict(completion_ok=True,generated=len(generated))),ensure_ascii=False,indent=2),encoding='utf-8')
        carry_training(output_dir,[source_dir])
        validation = validate_group_assignment(assignment, source_manifest=manifest)
        if not validation["ok"]:
            raise ValueError("Source-group leakage or incomplete assignment")
        if allow_known_derivatives:
            from ..synthetic_plates.batch import sha
            if sha(source_dir/'metadata_manifest.json')!=source_sha:raise ValueError('Zmieniono źródłowy manifest podczas podziału.')
            for item in manifest['items']:
                for key,digest in (('image_path','image_sha256'),('label_path','label_sha256')):
                    if sha(source_dir/item[key])!=item[digest]:raise ValueError('Zmieniono materiał podczas podziału grup.')
        stats.update(total=len(assignment["items"]), group_aware=True, assignment_sha256=assignment["assignment_sha256"],
            groups_total=assignment["counts"]["groups_total"], cross_split_group_leakage=0)
        return True, f"Podzielono {stats['total']} obrazów bez rozdzielania grup źródłowych", stats

    def merge_datasets(self,
                       source_dirs: List[Path],
                       output_dir: Path,
                       progress_callback: Optional[Callable[[int, int, str], None]] = None
                       ) -> Tuple[bool, str, Dict]:
        """
        Scala wiele datasetów w jeden.
        
        Args:
            source_dirs: Lista folderów źródłowych
            output_dir: Folder wyjściowy
            progress_callback: Callback postępu
            
        Returns:
            (success, message, stats)
        """
        output_dir = Path(output_dir)
        stats = {"total": 0, "sources": len(source_dirs)}
        from .scene_split import check_new_split_destination
        for source in source_dirs:check_new_split_destination(Path(source),output_dir)
        
        # Zbierz wszystkie pliki
        all_files = []
        
        for src_dir in source_dirs:
            src_dir = Path(src_dir)
            
            for split in ["train", "val", "test"]:
                img_dir = src_dir / "images" / split
                lbl_dir = src_dir / "labels" / split
                
                if not img_dir.exists():
                    continue
                
                for img_path in img_dir.iterdir():
                    if img_path.suffix.lower() in CONFIG.IMAGE_EXTENSIONS:
                        lbl_path = lbl_dir / (img_path.stem + ".txt")
                        
                        if lbl_path.exists():
                            all_files.append({
                                "source_root": src_dir,
                                "image": img_path,
                                "label": lbl_path,
                                "split": split,
                                "name": img_path.name
                            })
        
        if not all_files:
            return False, "Nie znaleziono plików", stats

        # Merge preserves the declared split; conflicting scene groups fail
        # before any image is copied, rather than silently leaking a series.
        from .scene_split import dataset_scene_hashes, scene_groups
        group_splits={};source_rows={};sample_origins={};augmentation_parents={}
        for src in map(Path,source_dirs):
            from .character_class_distribution import _sample_origins_and_photographs
            sample_origins[src]=_sample_origins_and_photographs(src)[0]
            selected=[r for r in all_files if r['source_root']==src]
            cfg=safe_load_yaml(src/'data.yaml') or {}
            role='character' if len(cfg.get('names') or [])==36 else 'plate'
            identities=dataset_scene_hashes(src,[r['image'] for r in selected],role=role)
            groups=scene_groups(src)
            meta_path=src/'metadata_manifest.json'
            if meta_path.is_file():
                meta=json.loads(meta_path.read_text(encoding='utf-8-sig'))
                for row in meta.get('items',[]):source_rows[(src/row['image_path']).resolve()]=row
            augmentation_path=src/'augmentation_manifest.json'
            if augmentation_path.is_file():
                for row in json.loads(augmentation_path.read_text(encoding='utf-8-sig')).get('generated_files',[]):
                    augmentation_parents[(src/row['image']).resolve()]=dict(row)
            for row in selected:
                sha=identities.get(row['image'].resolve())
                row['source_image_sha256']=sha
                for key in ([sha] if sha else [])+[k+':'+v for k,v in groups.get(sha,{}).items()]:
                    if key in group_splits and group_splits[key]!=row['split']:
                        return False,'Nie można scalić: powiązane fotografie występują w różnych splitach.',stats
                    group_splits[key]=row['split']
        
        # Utwórz strukturę
        for split in ["train", "val", "test"]:
            (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        
        # Kopiuj (z obsługą duplikatów)
        used_names = set()
        merged_items=[]
        
        for i, item in enumerate(all_files):
            if progress_callback:
                progress_callback(i + 1, len(all_files), item["name"])
            
            name = item["name"]
            
            # Obsługa duplikatów
            if name in used_names:
                stem = Path(name).stem
                suffix = Path(name).suffix
                counter = 1
                while f"{stem}_{counter}{suffix}" in used_names:
                    counter += 1
                name = f"{stem}_{counter}{suffix}"
            
            used_names.add(name)
            
            # Kopiuj
            dst_img = output_dir / "images" / item["split"] / name
            dst_lbl = output_dir / "labels" / item["split"] / (Path(name).stem + ".txt")
            
            shutil.copy2(item["image"], dst_img)
            shutil.copy2(item["label"], dst_lbl)
            record=copy.deepcopy(source_rows.get(item['image'].resolve(),{}))
            origin=sample_origins[item['source_root']].get(item['label'].relative_to(item['source_root']).as_posix(),'unknown')
            parent=augmentation_parents.get(item['image'].resolve())
            if parent:
                parent_path=(item['source_root']/parent['source_image']).resolve()
                record=copy.deepcopy(source_rows.get(parent_path,{}))
                record.pop('characters',None) # source boxes are not transformed boxes
                record['augmentation_parent']=dict(parent,source_root=str(item['source_root']),
                    source_artifact_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest())
                record['crop_id']='aug-artifact-'+hashlib.sha256(item['image'].read_bytes()).hexdigest()
            record.update(pid=Path(name).stem,image_path=dst_img.relative_to(output_dir).as_posix(),
                label_path=dst_lbl.relative_to(output_dir).as_posix(),split=item['split'],material_origin=origin)
            if item['source_image_sha256']:
                record.setdefault('provenance',{})['source_image_id']='img-sha256-'+item['source_image_sha256']
            merged_items.append(record)
            
            stats["total"] += 1
        
        # Utwórz data.yaml
        self._create_data_yaml(source_dirs[0], output_dir, ["train", "val", "test"])
        binding=carry_training(output_dir,source_dirs)
        if binding:bind_source_groups(merged_items,output_dir/FILENAME)
        cfg=safe_load_yaml(output_dir/'data.yaml') or {}
        (output_dir/'metadata_manifest.json').write_text(json.dumps(dict(
            dataset_type='char_yolo_detect' if len(cfg.get('names') or [])==36 else 'plate_yolo_pose',
            items=merged_items,scene_classification=binding,merged_from=[str(p) for p in source_dirs]),ensure_ascii=False,indent=2),encoding='utf-8')
        
        return True, f"Scalono {stats['total']} obrazów z {stats['sources']} źródeł", stats
    
    def _create_data_yaml(self, source_dir: Path, output_dir: Path, splits: List[str]):
        """Tworzy/kopiuje data.yaml."""
        source_yaml = Path(source_dir) / "data.yaml"
        
        if source_yaml.exists():
            # Wczytaj i zmodyfikuj
            config = safe_load_yaml(source_yaml)
            
            content = f"""# YOLO Pose Dataset
path: {output_dir.absolute()}
train: images/train
val: images/val
"""
            if "test" in splits:
                content += "test: images/test\n"
            
            content += f"""
nc: {config.get('nc', 1)}
names:
"""
            names = config.get('names', {0: 'plate'})
            if isinstance(names, dict):
                for idx, name in names.items():
                    content += f"  {idx}: {json.dumps(str(name), ensure_ascii=False)}\n"
            elif isinstance(names, list):
                for idx, name in enumerate(names):
                    content += f"  {idx}: {json.dumps(str(name), ensure_ascii=False)}\n"
            
            if 'kpt_shape' in config:
                content += f"\nkpt_shape: {config['kpt_shape']}\n"
            
            if 'flip_idx' in config:
                content += f"flip_idx: {config['flip_idx']}\n"
        else:
            # Domyślny
            content = f"""# YOLO Pose Dataset
path: {output_dir.absolute()}
train: images/train
val: images/val

nc: 1
names:
  0: plate

kpt_shape: [4, 2]
flip_idx: [1, 0, 3, 2]
"""
        
        with open(output_dir / "data.yaml", 'w', encoding='utf-8') as f:
            f.write(content)
