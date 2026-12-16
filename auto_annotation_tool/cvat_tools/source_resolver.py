"""Resolve an existing XML package; never search an entire workspace recursively."""
from functools import lru_cache
from pathlib import Path, PurePosixPath
import hashlib
import json
import xml.etree.ElementTree as ET


def _relative(value):
    value=str(value or '').replace('\\','/')
    p=PurePosixPath(value)
    if not value or p.is_absolute() or '..' in p.parts or ':' in value:
        raise ValueError('Niebezpieczna ścieżka fotografii w XML: '+value)
    return Path(*p.parts)


@lru_cache(maxsize=16)
def _xml(path,mtime,size):
    return ET.parse(path).getroot()


@lru_cache(maxsize=256)
def _digest(path,mtime,size,ctime,inode):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_xml_images(xml_path, candidates=(), *, verify=True, fresh=False, selected_dir=None):
    xml_path=Path(xml_path).resolve();stat=xml_path.stat()
    root=_xml(str(xml_path),stat.st_mtime_ns,stat.st_size)
    images=root.findall('.//image'); best=None;seen=set()
    manifest_path=xml_path.parent/'annotation_export_manifest.json'
    if not manifest_path.is_file():manifest_path=xml_path.parent/'run_manifest.json'
    manifest=json.loads(manifest_path.read_text('utf-8-sig')) if manifest_path.is_file() else {}
    binding=manifest.get('scene_classification') or {}
    companion=xml_path.parent/_relative(binding.get('path') or 'scene_classification.json')
    classification={}
    if companion.is_file():
        raw=companion.read_bytes()
        if binding.get('sha256') and hashlib.sha256(raw).hexdigest()!=binding['sha256']:
            raise ValueError('Plik klasyfikacji fotografii nie odpowiada sumie SHA zapisanej w pakiecie XML.')
        classification=json.loads(raw.decode('utf-8-sig'))
        from ..ranking.scene_classification import validate
        validate(classification)
    population=set(classification.get('population_sha256') or [])
    # An explicit browser choice is a binding, not another auto-discovery hint.
    folders=(selected_dir,) if selected_dir is not None else (xml_path.parent/'images',xml_path.parent,*candidates)
    for candidate in folders:
        if not candidate:continue
        folder=Path(candidate).resolve()
        if folder in seen:continue
        seen.add(folder);missing=[];errors=[];matched={}
        for item in images:
            name=item.get('name','');path=folder/_relative(name)
            if not path.resolve().is_relative_to(folder):
                errors.append(name+': ścieżka wychodzi poza folder fotografii');continue
            if not path.is_file():missing.append(name);continue
            if verify:
                st=path.stat()
                sha=(hashlib.sha256(path.read_bytes()).hexdigest() if fresh else
                     _digest(str(path),st.st_mtime_ns,st.st_size,st.st_ctime_ns,st.st_ino))
                expected=set()
                for attr in item.findall('.//attribute'):
                    key=attr.get('name','');value=(attr.text or '').strip()
                    if key=='source_file_sha256' and value:expected.add(value.lower())
                    if key in ('source_image_id','image_id') and value.startswith('img-sha256-'):expected.add(value[11:].lower())
                if expected and expected!={sha}:errors.append(name+': SHA fotografii nie odpowiada anotacji')
                if population and sha not in population:errors.append(name+': SHA fotografii nie występuje w klasyfikacji pakietu')
            matched[name]=path
        result=dict(images_dir=folder,total=len(images),matched=len(matched),missing_count=len(missing),
            object_count=sum(len(item.findall('polygon'))+len(item.findall('box')) for item in images),
            missing=missing,errors=errors,images=matched,xml_path=xml_path,
            scene_classification=classification,classification_path=companion if companion.is_file() else None)
        if best is None or result['matched']>best['matched']:best=result
        if matched and not missing:
            if errors:raise ValueError('Niezgodny materiał XML: '+errors[0])
            return result
    if best and best['matched']:
        raise ValueError(f"Brakuje {best['missing_count']} z {best['total']} fotografii dla XML. Pierwsza: {best['missing'][0]}")
    return best


@lru_cache(maxsize=8)
def _preview_source(xml_path,mtime,size):
    from ..training.dataset_creator import DatasetCreator
    parser=DatasetCreator();ok,message,stats=parser.parse_cvat_xml(Path(xml_path))
    return parser.preview_annotations,stats


def xml_preview_annotations(xml_path,image_path,images_dir):
    xml_path=Path(xml_path).resolve();image_path=Path(image_path).resolve();folder=Path(images_dir).resolve()
    relative=image_path.relative_to(folder).as_posix()
    st=xml_path.stat();annotations,stats=_preview_source(str(xml_path),st.st_mtime_ns,st.st_size)
    return [a for a in annotations if _relative(a.image_name).as_posix()==relative],stats
