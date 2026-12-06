"""Read-only training-label adapter for the existing Z4 source photograph canvas."""
from pathlib import Path
import copy
import hashlib
import io
from PIL import Image, ImageOps
from ..training.augmentation_evidence import label_shapes
from ..ranking.photo_reference import PhotoReference
from .z4_photo_reference import PhotoReferenceWindow, PhotographCanvasSource


class TrainingMaterial:
    readonly=True
    predictions_exposed=None  # Unknown: final labels do not prove the annotation workflow.
    annotation_protocol='RECORDED_TRAINING_LABELS'
    def __init__(self,dataset):
        self.dataset=dataset;self.root=Path(dataset['path']);self.independence={'status':'NOT_CERTIFIED'}
        self.images={};self.records={};self.order=[];self.shapes={};self.label_status={}
        for i,row in enumerate(dataset['records']):
            key=hashlib.sha256((str(self.root)+'|'+str(i)+'|'+row['image']).encode('utf-8')).hexdigest()
            self.order.append(key);self.records[key]=row
            self.images[key]=dict(image_id=key,relative_path=row.get('relative') or Path(row['image']).name,source_file_sha256=row['image_sha256'],width=None,height=None)
        if not self.order:raise ValueError('Brak zachowanych obrazów w zbiorze.')

    def image(self,key):
        row=self.records[key];raw=Path(row['image']).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['image_sha256']:raise ValueError('TRAINING_IMAGE_SHA_CHANGED')
        with Image.open(io.BytesIO(raw)) as original:
            orientation=original.getexif().get(274,1);image=ImageOps.exif_transpose(original).convert('RGB')
        try:
            shapes,status=label_shapes(row['label'],row['label_sha256'],self.dataset['annotation_contract'],image.size,orientation)
            self.images[key].update(width=image.width,height=image.height);self.shapes[key]=shapes;self.label_status[key]=status
            return image
        except Exception:image.close();raise


class TrainingReference(PhotoReference):
    def __init__(self,material):
        self.material=material;self.path=material.root/'data.yaml';self.annotation_protocol=material.annotation_protocol;self.predictions_exposed=None
        self.data={'revision':0,'last_image_id':material.order[0],'reviews':{}}

    def state(self,key):
        shapes=self.material.shapes.get(key);status=self.material.label_status.get(key,'NOT_OPENED');objects=[]
        pose=bool(self.material.dataset['annotation_contract'].get('kpt_shape'))
        for i,shape in enumerate(shapes or []):
            left,top,right,bottom=shape['bbox'];quad=[list(p) for p in shape['points']] if len(shape['points'])==4 else [[left,top],[right,top],[right,bottom],[left,bottom]]
            objects.append(dict(object_id=str(i+1),quad=quad,localization_quad=quad,source_bbox=list(shape['bbox']),gt_text='' if pose else shape['label'],text_state='UNRESOLVED' if pose else 'FULL_TEXT',text_exclusion_reason='',geometry_exclusion_reason='',geometry_kind='EXACT_QUAD',geometry_status='EXACT',pose_eligible=pose,decision_version=2,partial_text='',approximate_point=None,approximate_region=None,source_label=shape['label']))
        return dict(presence='PRESENT' if objects else 'NO_PLATES' if status=='VERIFIED_NORMALIZED_DATASET_COORDINATES' else 'UNRESOLVED',objects=objects)

    def scene(self,key):
        state=self.state(key);row=self.material.images[key]
        for obj in state['objects']:obj.update(parent_id=None,attempt_id=None,kind='recorded_training_label',error=False,text_confirmed=False,geometry_state='recorded')
        return dict(state,scope='SOURCE_PHOTOGRAPH',image_id=key,image_entry=row['relative_path'],image_size=[row['width'],row['height']],roi=[0,0,row['width'],row['height']],parents=[],checked=False,exclusion_reason='',events=[])

    def status(self,key):
        row=self.material.records[key];return row['split']+' / '+('synt.' if row['kind']=='synthetic' else 'oryg.')
    def remember(self,key):return None
    def _change(self,*args,**kwargs):raise PermissionError('Zachowane etykiety są tylko do odczytu.')
    def _save(self,*args,**kwargs):raise PermissionError('Zachowane etykiety są tylko do odczytu.')


class TrainingCanvasSource(PhotographCanvasSource):
    def refresh_list(self):
        # No decoding of the entire dataset, and no fabricated operator-completion counter.
        tree=self.h.subject_tree
        for i,key in enumerate(self.data.material.order,1):
            row=self.data.material.images[key];values=(f"{i:04d} {Path(row['relative_path']).stem}",self.data.status(key))
            if tree.exists(key):tree.item(key,values=values)
            else:tree.insert('','end',iid=key,values=values)
        self.h.progress.set(f"Zachowane pliki: {len(self.data.material.order)} · historia ręcznej weryfikacji: niepełna")
        if self.key:self.h.current_status.set(self.data.status(self.key)+' · '+self.data.material.label_status.get(self.key,'N/A'))
    def caption(self):
        pose=bool(self.data.material.dataset['annotation_contract'].get('kpt_shape'))
        self.h.image_help.configure(text=('MT: zapisane obrysy tablic; etykieta klasy nie jest tekstem rejestracji.' if pose else 'MZ: crop i etykiety pojedynczych znaków; numer obiektu oznacza wiersz etykiety.')+' Tylko odczyt. Brak pełnego dziennika korekt operatora.')
    def text_caption(self,obj,value=None):return 'Etykieta źródłowa: '+obj.get('source_label','N/A')
    def geometry_style(self,obj):return dict(color='#38E4D3',label='Zapisana etykieta',dash=())


def show_training_gt(parent,dataset):
    material=TrainingMaterial(dataset);host=PhotoReferenceWindow(parent,material,reference=TrainingReference(material),source_factory=TrainingCanvasSource)
    host.window.title('Z4 — zachowane wejścia treningu i GT');host.header_title.configure(text='Zachowane wejścia treningu')
    host.pending_button.configure(state='disabled');host.status_var.set('Odczyt etykiet nie dowodzi ręcznego zatwierdzenia każdego obiektu. Pochodzenie i braki są opisane w karcie grafu.')
    host.window._training_gt_preview=host
    return host
