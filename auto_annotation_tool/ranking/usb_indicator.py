"""Shared connector pictograms and semantics, also sent to the Sortownia client."""
from functools import lru_cache
import base64,io
from PIL import Image,ImageDraw


def fields(value):
    phase=value.get('phase','OFFLINE')
    if phase=='CONNECTING':state='CONNECTING'
    elif phase=='STATION_NOT_READY':state='STATION_NOT_READY'
    elif phase in ('ERROR','TRANSPORT_ERROR','FAILED','UNCERTAIN'):state='TRANSPORT_ERROR'
    elif not value.get('connected'):state='UNAVAILABLE'
    elif value.get('controlled'):state='CONTROL_ACTIVE'
    elif value.get('frame_ready') and phase=='READY':state='CURRENT_FRAME'
    elif phase=='WAITING':state='WAITING_FRAME'
    else:state='CONNECTED'
    color={'UNAVAILABLE':'#68756f','CONNECTING':'#267ba6','CONNECTED':'#287d91',
        'STATION_NOT_READY':'#b36a00','WAITING_FRAME':'#b36a00','CURRENT_FRAME':'#22684f',
        'TRANSPORT_ERROR':'#b3261e','CONTROL_ACTIVE':'#6b49a8'}[state]
    return dict(icon_state=state,icon_color=color,icon_png=pictogram(state,color))


@lru_cache(maxsize=16)
def pictogram(state,color):
    # Render at a high resolution; clients fit this same image to their native DPI.
    image=Image.new('RGBA',(64,64));d=ImageDraw.Draw(image)
    if state=='STATION_NOT_READY':
        d.rounded_rectangle((5,8,49,40),radius=3,outline=color,width=4)
        d.line((27,41,27,51),fill=color,width=4);d.line((16,52,38,52),fill=color,width=4)
    else:
        d.rounded_rectangle((15,5,44,58),radius=5,outline=color,width=4)
        d.line((24,11,35,11),fill=color,width=3);d.ellipse((28,50,32,54),fill=color)
        d.line((4,20,4,28,11,28,11,44,15,44),fill=color,width=3)
        d.line((8,20,8,25),fill=color,width=3)
    d.ellipse((35,32,63,60),fill='#f1f4f3')
    if state=='CURRENT_FRAME':d.line((40,45,47,52,59,37),fill=color,width=5)
    elif state in ('UNAVAILABLE','TRANSPORT_ERROR'):d.line((41,39,57,55),fill=color,width=5);d.line((57,39,41,55),fill=color,width=5)
    elif state=='STATION_NOT_READY':
        d.polygon((49,33,35,59,63,59),fill=color);d.line((49,41,49,49),fill='white',width=3);d.ellipse((48,53,50,55),fill='white')
    elif state=='WAITING_FRAME':
        d.ellipse((38,35,60,57),outline=color,width=3);d.line((49,39,49,47,55,47),fill=color,width=3)
    elif state=='CONNECTING':
        d.arc((38,35,60,57),25,305,fill=color,width=4);d.polygon((57,34,62,43,53,41),fill=color)
    elif state=='CONTROL_ACTIVE':d.polygon((42,36,59,46,42,56),fill=color)
    else:
        d.rounded_rectangle((38,39,59,53),radius=5,outline=color,width=3);d.line((44,46,54,46),fill=color,width=3)
    buf=io.BytesIO();image.save(buf,format='PNG');return base64.b64encode(buf.getvalue()).decode('ascii')
