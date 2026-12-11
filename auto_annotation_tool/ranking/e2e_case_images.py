"""Image projection shared by the existing Z4 case canvas and its evidence export."""
from pathlib import Path
import hashlib
import io
import json
import math
import cv2
from PIL import Image, ImageDraw
from .eval396 import contained
from .e2e_case_evidence import mz_records
from ..image_orientation import read_oriented_bgr
from ..rectification.plate_rectifier import PlateRectifier


def q8_overlay_geometry(plate,record,image_size,*,details=False):
    """Choose comparable recorded geometry without sorting or inventing corners."""
    from ..rectification.quad_geometry import analyze_quad
    def geometry(role,value,quad_key,qualified):
        if value is None:return dict(role=role,present=False,quad=None,bbox=None,qualified=False,reason='Brak przypisanej tablicy' if role=='GT' else 'Brak przypisanej detekcji')
        points=value.get(quad_key);analysis=analyze_quad(points,image_size)
        raw=None
        try:
            if len(points)==4 and all(len(p)==2 and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in p) for p in points):raw=[list(p) for p in points]
        except (TypeError,ValueError):pass
        bbox=value.get('bbox');valid_box=False
        try:valid_box=len(bbox)==4 and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in bbox) and bbox[2]>bbox[0] and bbox[3]>bbox[1]
        except (TypeError,ValueError):pass
        ok=qualified and analysis.is_geometrically_valid
        reason='' if ok else (value.get('geometry_issue') or analysis.reason or 'Quad niekwalifikowany w zapisanym protokole')
        return dict(role=role,present=True,quad=raw,bbox=list(bbox) if valid_box else None,qualified=bool(ok),reason=reason,quad_status=analysis.status)
    gt=geometry('GT',plate,'quad',bool(plate and plate.get('pose_eligible') is True))
    mt=geometry('MT',record.get('mt') if record else None,'keypoints',bool(record and record.get('rectification',{}).get('status')=='RECTIFIED'))
    primary=[];mode='UNAVAILABLE'
    present=[g for g in (gt,mt) if g['present']]
    kind='quad' if present and all(g['qualified'] for g in present) else 'bbox' if present and all(g['bbox'] is not None for g in present) else None
    if kind:
        mode=('QUAD' if kind=='quad' else 'BBOX')+('_PAIR' if len(present)==2 else '_SINGLE')
        primary=[dict(role=g['role'],kind=kind,coordinates=g[kind]) for g in present]
    labels=[]
    for g in (gt,mt):
        shown=next((p for p in primary if p['role']==g['role']),None)
        label=(('cztery narożniki' if shown['kind']=='quad' else 'ramka bbox') if shown else g['reason'] if not g['present'] else 'brak porównywalnej geometrii')
        if g['present'] and not g['qualified']:
            reason='odwrotna kolejność narożników; poza Pose' if g['reason']=='GT_CORNER_ORDER_REVERSED' else g['reason']
            label+='; quad niekwalifikowany: '+reason
        labels.append(g['role']+': '+label)
    extra=[]
    if details:
        for g in present:
            for k in ('bbox','quad'):
                if g[k] is not None and not any(p['role']==g['role'] and p['kind']==k for p in primary):
                    extra.append(dict(role=g['role'],kind=k,coordinates=g[k]))
    return dict(mode=mode,primary=primary,additional=extra,gt=gt,model=mt,legend='Turkus — '+labels[0]+'   |   Pomarańczowy — '+labels[1],coordinates_modified=False)


def _draw_q8_overlays(draw,geometry,*,details=False):
    for extra,items in ((False,geometry['primary']),(True,geometry['additional'])):
        for item in items:
            color='#4be0d1' if item['role']=='GT' else '#ffb34b';width=1 if extra else 3
            if item['kind']=='bbox':draw.rectangle(item['coordinates'],outline=color,width=width)
            else:
                points=[tuple(p) for p in item['coordinates']];draw.line(points+[points[0]],fill=color,width=width)
                if details:
                    for i,point in enumerate(points):draw.text(point,item['role']+str(i),fill=color)


def render_case(report, row, verified_mz=None, *, simple=False, details=False):
    pair = next(p for p in report["protocol"]["pairs"] if p["id"] == row["pair"])
    source = next(s for s in report["prepared"]["inputs"][pair["mt"]] if s["scene_sha256"] == row["scene_sha256"])
    path = contained(report["protocol"]["source_root"], source["file"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["scene_sha256"]:
        raise ValueError("Source photograph changed")
    pixels = read_oriented_bgr(path)
    if hashlib.sha256(pixels.tobytes()).hexdigest() != source["decoded_pixel_sha256"]:
        raise ValueError("Source EXIF pixels changed")
    scene = next(s for s in report["reference"] if s["sha256"] == row["scene_sha256"])
    image = Image.fromarray(cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB)); draw = ImageDraw.Draw(image)
    for plate in ([] if simple else scene["plates"]):
        draw.rectangle(plate["bbox"], outline="#4be0d1", width=3)
        if plate["plate_id"] == row["plate_id"]:
            points = [tuple(p) for p in plate["quad"]]
            draw.line(points+[points[0]], fill="#4be0d1", width=3)
            for i,point in enumerate(points):
                if not simple:draw.text(point,f"G{i}",fill="#4be0d1")
    crop, gt_crop, record, gt_prediction = None, None, None, None
    crop_proof=dict(kind='ABSENT',orientation='N/A')
    index = row.get("prediction_index")
    if index is not None:
        record = next(r for s in report["pairs"][pair["id"]] if s["scene_sha256"] == source["scene_sha256"]
                      for r in s["detections"] if r["mt"]["index"] == index)
        points = record["mt"]["keypoints"]
        if not simple and points and len(points)==4:
            draw.line([tuple(p) for p in points]+[tuple(points[0])],fill="#ffb34b",width=3)
            for i,point in enumerate(points):
                if not simple:draw.text(tuple(point),f"M{i}",fill="#ffefcf")
        if record["rectification"]["status"] == "RECTIFIED":
            raw, proof = PlateRectifier.rectify_predicted_quad(pixels,points)
            if raw is None or proof["pixel_sha256"] != record["rectification"]["pixel_sha256"]:
                raise ValueError("Reconstructed crop differs from recorded pixels")
            crop = Image.fromarray(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)); overlay=ImageDraw.Draw(crop)
            crop_proof=dict(kind='MT_RECTIFICATION_PIXEL_VERIFIED',pixel_sha256=proof['pixel_sha256'],geometry=proof,
                            orientation='MODEL_RECORDED_GEOMETRY',gt_quad_used=False)
            for c in ([] if simple else record["reading"]["ordered_predictions"]):
                overlay.rectangle(c["bbox"],outline="#ffc34a",width=1)
                overlay.text((c["bbox"][0],max(0,c["bbox"][1]-10)),f"{c['reading_index']}:{c['character']}",fill="#ff453f")
    if verified_mz and row.get("record_kind") != "FP":
        selection = Path(verified_mz["selection_dir"]) / "included_plates.json"
        expected = verified_mz["source_files"].get(str(selection.resolve()))
        if not expected or hashlib.sha256(selection.read_bytes()).hexdigest()!=expected:
            raise ValueError("GT reference changed")
        plate = next(p for p in json.loads(selection.read_text(encoding="utf-8")) if p["plate_id"]==row["plate_id"])
        if plate["source_file_sha256"] != row["scene_sha256"]:
            raise ValueError("GT crop scene identity mismatch")
        candidates=[Path(p) for p,sha in verified_mz["source_files"].items()
                    if sha==plate["crop_sha256"] and Path(p).name==Path(plate["crop_file"]).name]
        if candidates:
            data=candidates[0].read_bytes()
            if hashlib.sha256(data).hexdigest()!=plate["crop_sha256"]:
                raise ValueError("GT crop changed")
            with Image.open(io.BytesIO(data)) as original:gt_crop=original.convert("RGB")
            if crop is None:
                crop_proof=dict(kind='SAVED_GT_CROP',path=str(candidates[0]),sha256=plate['crop_sha256'],
                    selection_path=str(selection),selection_sha256=expected,historical_transform='NOT_IN_SELECTION_RECORD',
                    orientation='NOT_VERIFIED',gt_quad_used=False,rectification_performed_in_this_view=False)
            overlay=ImageDraw.Draw(gt_crop)
            for c in ([] if simple else plate.get("characters",[])):
                overlay.rectangle(c["bbox"],outline="#4be0d1",width=1)
                overlay.text((c["bbox"][0],max(0,c["bbox"][1]-10)),f"{c.get('reading_index','?')}:{c['character']}",fill="#ff453f")
        if row.get("readable"):
            mz,_=mz_records(verified_mz,pair["mz"])
            gt_prediction=mz[(row["scene_sha256"],row["plate_id"])]["prediction"]
    if simple:
        plate=next((p for p in scene['plates'] if p['plate_id']==row['plate_id']),None) if row.get('record_kind')!='FP' else None
        geometry=q8_overlay_geometry(plate,record,image.size,details=details)
        _draw_q8_overlays(draw,geometry,details=details)
        chosen = crop if crop is not None else gt_crop
        title = 'Prawy obraz: rektyfikacja modelu MT (zgodna z zapisanymi pikselami)' if crop is not None else 'Prawy obraz: zapisany crop GT z pliku' if gt_crop is not None else 'Brak zapisanego wycinka'
        if crop is None and gt_crop is not None:
            title += '; orientacja niepotwierdzona'
            if plate and plate.get('pose_eligible') is not True:title += '; GT poza oceną Pose'
        return image, chosen, title, {'scene_sha256': source['scene_sha256'], 'source_path': str(path), 'plate_id': row['plate_id'], 'pair': row['pair'], 'gt_crop_available': gt_crop is not None, 'geometry':geometry, 'crop':crop_proof, 'inference_performed': False}
    views=[]
    for title,im in (("GT crop / GT characters",gt_crop),("MT warp / MZ characters",crop)):
        if im is not None:
            im=im.copy();im.thumbnail((640,220));views.append((title,im))
    panel=None
    if views:
        width=max(320,max(im.width for _,im in views));height=sum(im.height+28 for _,im in views)
        panel=Image.new("RGB",(width,height),"#101820");pd=ImageDraw.Draw(panel);y=0
        for title,im in views:
            pd.text((5,y+5),title,fill="white");panel.paste(im,(0,y+25));y+=im.height+28
    gt=(row.get("scoring") or {}).get("ground_truth")
    failure=row.get("failure") or ("FP" if row.get("record_kind")=="FP" else "CORRECT" if row.get("readable") else "UNREADABLE_GT")
    note=f"{row['plate_id']} | {failure} | GT: {gt if gt is not None else 'N/A'} | E2E: {row.get('prediction') or 'NO_READ'} | GT-crop: {gt_prediction if gt_prediction is not None else 'N/A'}"
    return image,panel,note,{"scene_sha256":source["scene_sha256"],"source_path":str(path),
        "plate_id":row["plate_id"],"pair":row["pair"],"gt_crop_available":gt_crop is not None,
        "mt_crop_pixel_sha256":record["rectification"].get("pixel_sha256") if record else None,
        "inference_performed":False}
