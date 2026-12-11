"""ROI adaptation for the native plate runtime; coordinates remain in source pixels."""
import copy,json,hashlib,math
from collections import Counter
from ..data_models import ImageAnnotation,AnnotationStatus
from ..pose_geometry import attach_pose_geometry


def needs_pose(plate):
    a=plate.attributes or {};g=getattr(plate,'geometry',None) or {}
    if a.get('source_pose_proposal') or a.get('auto_pose_proposal'):return False
    if a.get('manually_edited')=='true' and plate.polygon:return False
    if not plate.polygon or g.get('bbox_fallback'):return True
    return a.get('source_provider')=='wasilewski' and a.get('pose_corner_identity')!='confirmed'


def roi_bounds(bbox,width,height,margin=.2):
    x,y,r,b=map(float,bbox);dx=(r-x)*margin;dy=(b-y)*margin
    return (max(0,int(x-dx)),max(0,int(y-dy)),min(width,int(r+dx+.999)),min(height,int(b+dy+.999)))


def translate_detection(detection,x,y,width,height):
    d=copy.deepcopy(detection);l,t,r,b=d.bbox;d.bbox=(l+x,t+y,r+x,b+y)
    raw=getattr(d,'raw_pose_keypoints',None) or d.keypoints
    if raw:
        raw=[[p[0]+x,p[1]+y,*p[2:]] for p in raw]
        attach_pose_geometry(d,raw,image_size=(width,height))
    elif d.polygon:d.polygon=[(px+x,py+y) for px,py in d.polygon]
    return d


def attempt_signature(runtime,plate):
    model=getattr(runtime,'model_path',None)
    revision=None
    if model is not None:
        stat=model.stat();revision=(stat.st_size,stat.st_mtime_ns)
    value=dict(model=str(model),revision=revision,confidence=getattr(runtime,'confidence',None),
        device=str(getattr(runtime,'device','auto')),contract='roi-pose-v1',
        input_size=getattr(runtime,'input_size',640),margin=getattr(runtime,'roi_margin',.2),
        bbox=list(map(float,plate.bbox)),polygon=[[float(x),float(y)] for x,y in plate.polygon] if plate.polygon else None)
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def bbox_inference(annotator,path,image,seed,margin=.2):
    height,width=image.shape[:2];result=ImageAnnotation(filename=path.name,width=width,height=height)
    result.mt_roi_attempts={}
    for index,plate in enumerate(seed.detections):
        if str(plate.label).lower()!='plate' or not needs_pose(plate):continue
        if annotator.is_stopped():break
        signature=attempt_signature(annotator,plate)
        previous=(plate.attributes or {}).get('mt_roi_attempt')
        if previous:
            try:
                if json.loads(previous).get('signature')==signature:continue
            except (TypeError,ValueError):pass
        x,y,r,b=roi_bounds(plate.bbox,width,height,margin)
        if r<=x or b<=y:continue
        predictions=annotator.process_image(path,raster=image[y:b,x:r])
        candidates=[];reasons=Counter()
        for prediction in predictions.detections:
            d=translate_detection(prediction,x,y,width,height)
            raw=getattr(d,'raw_pose_keypoints',None) or d.keypoints
            if not raw or len(raw)!=4 or any(len(p)<2 or not all(math.isfinite(float(v)) for v in p[:2]) for p in raw):
                reasons['invalid_keypoints']+=1;continue
            if not d.polygon or (getattr(d,'geometry',None) or {}).get('bbox_fallback'):
                reasons['geometry_rejected']+=1;continue
            l,t,rr,bb=plate.bbox;cx=(d.bbox[0]+d.bbox[2])/2;cy=(d.bbox[1]+d.bbox[3])/2
            if l<=cx<=rr and t<=cy<=bb:candidates.append(d)
            else:reasons['outside_target_bbox']+=1
        # Confidence alone never resolves competing objects in the same ROI.
        outcome='proposal' if len(candidates)==1 else 'ambiguous' if candidates else 'runtime_error' if predictions.status==AnnotationStatus.ERROR else next(iter(reasons),'no_detection')
        result.mt_roi_attempts[index]=json.dumps(dict(signature=signature,result=outcome,roi=[x,y,r,b],detections=len(predictions.detections),candidates=len(candidates),rejections=dict(reasons)))
        if len(candidates)!=1:continue
        d=candidates[0];d.attributes=dict(d.attributes or {},auto_target_detection_index=str(index),auto_roi_bounds=f'{x},{y},{r},{b}')
        d.attributes['auto_pose_context']=json.dumps(dict(model=str(getattr(annotator,'model_path','')),input_size=getattr(annotator,'input_size',640),roi=[x,y,r,b],coordinate_frame='source_photo',transform='translation',origin=[x,y]))
        result.detections.append(d)
    result.status=AnnotationStatus.SUCCESS if result.detections else AnnotationStatus.NO_PLATE
    result.status_message=f'ROI: {len(result.detections)} jednoznacznych propozycji Pose'
    return result
