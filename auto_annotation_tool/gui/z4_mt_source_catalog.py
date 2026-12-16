"""Read-only MT package inventory. No Tk, history reconciliation or dataset writes."""
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
import json
import os
import xml.etree.ElementTree as ET

from ..config import CONFIG
from ..utils import safe_load_yaml
from ..cvat_tools.source_resolver import _relative

ROLES=('train','val','test')


@dataclass(frozen=True)
class Picture:
    image: Path
    name: str
    split: str = ''
    label: Path | None = None
    polygons: tuple = ()
    source_size: tuple = ()


@dataclass
class Package:
    kind: str
    path: Path
    name: str = ''
    count: int | None = None
    objects: int | None = None
    split: str = 'unknown'
    counts: dict = field(default_factory=dict)
    images_dir: Path | None = None
    pictures: list = field(default_factory=list)
    selectable: bool = False
    message: str = ''
    stamp: float = 0.
    available_images: int = 0
    issues: list = field(default_factory=list)
    annotations_ready: bool | None = None

    @property
    def available(self):
        return bool(self.count and self.available_images==self.count)

    @cached_property
    def key(self):
        return self.kind+':'+os.path.normcase(str(self.path.resolve()))


def discover(roots,kind,cancelled=lambda:False):
    """Search known workspace/project roots, pruning image trees and links."""
    seen=set()
    for root in roots:
        stack=[(Path(root),0)]
        while stack and not cancelled():
            folder,depth=stack.pop()
            key=os.path.normcase(str(folder.resolve()))
            if key in seen:continue
            seen.add(key)
            try:
                if kind=='ready' and (folder/'data.yaml').is_file():
                    try:
                        cfg=safe_load_yaml(folder/'data.yaml')
                        if isinstance(cfg,dict) and 'kpt_shape' not in cfg:continue
                    except (OSError,ValueError,TypeError):pass
                    yield Package(kind,folder,folder.name,stamp=folder.stat().st_mtime)
                    continue
                with os.scandir(folder) as entries:
                    for entry in entries:
                        if cancelled():return
                        if entry.is_file(follow_symlinks=False) and kind=='xml' and entry.name.lower().endswith('.xml'):
                            if entry.name.lower()=='auto_annotation_cache.xml':continue
                            path=Path(entry.path)
                            name=folder.name if entry.name.lower()=='annotations.xml' else folder.name+' / '+path.stem
                            yield Package(kind,path,name,stamp=entry.stat().st_mtime)
                        elif (depth<4 and entry.is_dir(follow_symlinks=False)
                              and entry.name.lower() not in ('images','labels','.git','__pycache__','logs','weights','_backups','backups')):
                            stack.append((Path(entry.path),depth+1))
            except OSError:
                continue


def _images(folder,cancelled):
    with os.scandir(folder) as entries:
        for entry in entries:
            if cancelled():return
            if entry.is_file() and Path(entry.name).suffix.lower() in CONFIG.IMAGE_EXTENSIONS:
                yield Path(entry.path)


def _partition(counts,total):
    if not any(counts.values()):return 'none'
    return 'saved' if sum(counts.values())==total and all(counts.get(k,0)>0 for k in ROLES) else 'partial'


def image_candidates(xml_path):
    """Use recorded source locations, never guess from similar basenames."""
    xml_path=Path(xml_path);candidates=[xml_path.parent/'images',xml_path.parent]
    for name in ('run_manifest.json','annotation_export_manifest.json'):
        path=xml_path.parent/name
        if not path.is_file():continue
        manifest=json.loads(path.read_text('utf-8-sig'))
        for key in ('input_dir','source_input_dir','imported_source_input_dir'):
            if manifest.get(key):
                folder=Path(manifest[key])
                candidates.append(folder if folder.is_absolute() else xml_path.parent/folder)
    return list(dict.fromkeys(candidates))


def inspect(package,*,details=False,images_dir=None,cancelled=lambda:False):
    result=Package(package.kind,package.path,package.name,stamp=package.stamp)
    try:
        if result.kind=='xml':_xml(result,details,images_dir,cancelled)
        else:_dataset(result,details,cancelled)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,ET.ParseError) as exc:
        result.selectable=False
        result.message=str(exc)
        result.split='unknown'
    return result


def _xml(result,details,images_dir,cancelled):
    records=[];count=objects=0;counts=dict.fromkeys(ROLES,0);unrecognised=False
    allowed=set(CONFIG.PLATE_LABELS)
    for _,node in ET.iterparse(result.path,events=('end',)):
        if cancelled():return
        if node.tag!='image':continue
        relative=_relative(node.get('name',''))
        polygons=[]
        for item in node:
            if item.get('label','').lower() not in allowed:continue
            if item.tag=='polygon':
                objects+=1
                try:points=tuple(tuple(map(float,p.split(','))) for p in item.get('points','').split(';'))
                except ValueError:points=()
                if len(points)==4 and all(len(p)==2 for p in points):polygons.append(points)
        subset=node.get('subset','').strip().lower()
        if subset in counts:counts[subset]+=1
        elif subset not in ('','default'):unrecognised=True
        size=(int(node.get('width',0)),int(node.get('height',0)))
        records.append((relative,subset,tuple(polygons),size))
        count+=1;node.clear()
    result.count=count;result.objects=objects;result.counts=counts
    result.split='unknown' if unrecognised else _partition(counts,count)
    if images_dir:
        candidates=[Path(images_dir)]
    else:
        candidates=image_candidates(result.path)
    best=[];best_folder=candidates[0]
    for folder in candidates:
        resolved_folder=folder.resolve()
        found=[]
        for relative,subset,polygons,size in records:
            if cancelled():return
            image=folder/relative
            if not image.is_file():continue
            if not image.resolve().is_relative_to(resolved_folder):
                raise ValueError('Ścieżka obrazu wychodzi poza katalog paczki.')
            found.append(Picture(image,relative.as_posix(),subset,polygons=polygons,source_size=size))
        if len(found)>len(best):best,best_folder=found,folder
        if count and len(found)==count:break
    result.images_dir=best_folder
    result.available_images=len(best)
    result.pictures=best if details else best[:4]
    result.selectable=bool(count and objects and len(best)==count)
    if not count:result.message='XML nie zawiera obrazów.'
    elif len(best)!=count:result.message=f'Brakuje {count-len(best)} z {count} obrazów. Wskaż katalog obrazów.'
    elif not objects:result.message='XML nie zawiera oznaczeń tablic.'
    elif any(counts.values()):result.message='Podział zapisany w XML. Tworzenie datasetu z XML ustala podział ponownie.'
    # Companion assignments are meaningful only when bound to these exact paths.
    if result.split=='none':
        for filename in ('scene_split_assignment.json','split_assignment_manifest.json'):
            path=result.path.parent/filename
            if not path.is_file():continue
            data=json.loads(path.read_text('utf-8-sig'))
            assignments={}
            for item in data.get('items',[]):
                if item.get('split') in ROLES and item.get('image_path'):
                    image=(result.path.parent/_relative(item['image_path'])).resolve()
                    previous=assignments.setdefault(image,item['split'])
                    if previous!=item['split']:raise ValueError('Sprzeczne przypisania podziału danych.')
            actual={p.image.resolve() for p in best}
            if actual and actual==set(assignments):
                result.counts={k:sum(v==k for v in assignments.values()) for k in ROLES}
                result.split=_partition(result.counts,count)
                result.message='Znaleziono zapis podziału. Tworzenie datasetu z XML ustala podział ponownie.'
            else:
                result.split='unknown';result.message='Zapis podziału nie wskazuje tych samych obrazów.'
            break
    if details and result.selectable:
        from ..training.dataset_creator import DatasetCreator
        ok,message,stats=DatasetCreator().parse_cvat_xml(result.path)
        # XML + images is source material, not an exported Pose dataset. The
        # native creator keeps its strict export gate; selecting paths is safe.
        result.annotations_ready=ok
        if not ok:
            for error in stats.get('errors',[]):
                name,_,reason=error.partition(': ')
                result.issues.append(dict(name=name,reason=reason,kind='corners' if 'CORNER_IDENTITY_AMBIGUOUS' in reason else 'annotation'))
            if result.issues:
                corners=all(r['kind']=='corners' for r in result.issues)
                result.message=(f'Przed utworzeniem datasetu potwierdź narożniki w Z2. Oznaczenia do sprawdzenia: {len(result.issues)}.' if corners else
                                f'Przed utworzeniem datasetu popraw oznaczenia w Z2. Do sprawdzenia: {len(result.issues)}.')
            else:result.message=message


def _dataset(result,details,cancelled):
    cfg=safe_load_yaml(result.path/'data.yaml')
    if not isinstance(cfg,dict) or 'kpt_shape' not in cfg:
        raise ValueError('To nie jest dataset tablic YOLO Pose.')
    counts=dict.fromkeys(ROLES,0);items=[];samples=[];missing=0
    any_partition=False
    for role in ROLES:
        folder=result.path/'images'/role
        if not folder.is_dir():continue
        any_partition=True;role_items=[]
        for image in _images(folder,cancelled):
            label=result.path/'labels'/role/(image.stem+'.txt')
            missing+=not label.is_file();counts[role]+=1
            item=Picture(image,image.name,role,label)
            if details:items.append(item)
            if len(role_items)<4:role_items.append(item)
        samples.append(role_items)
    if not any_partition and (result.path/'images').is_dir():
        for image in _images(result.path/'images',cancelled):
            item=Picture(image,image.name,'',result.path/'labels'/(image.stem+'.txt'))
            items.append(item)
        result.count=len(items);result.split='none'
        result.available_images=len(items)
        result.pictures=items if details else items[:4]
        result.message='Dataset nie ma zapisanego podziału TRAIN / VAL / TEST.'
        return
    result.count=sum(counts.values());result.counts=counts
    result.available_images=result.count
    result.split=_partition(counts,result.count)
    if not result.count and any_partition:result.split='partial'
    result.selectable=all(counts.values()) and missing==0
    if details:result.pictures=sorted(items,key=lambda p:(ROLES.index(p.split),p.name.casefold()))
    else:
        result.pictures=[group[i] for i in range(4) for group in samples if len(group)>i][:4]
    if missing:result.message=f'Brakuje {missing} plików oznaczeń.'
    elif not result.selectable:result.message='Do użycia w PZ1 potrzebne są niepuste TRAIN, VAL i TEST.'


def validate(package):
    """Re-read immediately before applying a selection; no stored success flag."""
    result=inspect(package,details=True,images_dir=package.images_dir)
    if not result.selectable:raise ValueError(result.message or 'Nie można wybrać tej paczki.')
    if result.kind=='xml':
        from ..cvat_tools.source_resolver import resolve_xml_images
        checked=resolve_xml_images(result.path,selected_dir=result.images_dir,verify=True,fresh=True)
        if not checked or checked['matched']!=checked['total'] or checked.get('errors'):
            raise ValueError('XML i katalog obrazów nie są zgodne.')
    return result
