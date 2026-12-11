"""Build-time only: pinned original Lucide SVGs + licensed, transparent PNGs.

Usage: python scripts/prepare_usb_lucide.py PATH_TO_RESVG_PY
The running application never imports this tool or downloads icons.
"""
from pathlib import Path
import hashlib,json,sys,urllib.request,xml.etree.ElementTree as ET
if len(sys.argv)>1:sys.path.insert(0,sys.argv[1])
import resvg_py
COMMIT='f12b0de177fbc2a6795e99be065887e72b237123'  # Lucide 0.468.0, exact requested names.
BASE=f'https://raw.githubusercontent.com/lucide-icons/lucide/{COMMIT}'
COLORS={'unplug':'#C62828','usb':'#C47F17','shield-alert':'#C47F17','loader-circle':'#2878B5',
    'smartphone':'#25835B','camera':'#25835B','triangle-alert':'#C47F17','scan-line':'#25835B','save':'#2878B5'}
OUT=Path(__file__).resolve().parents[1]/'auto_annotation_tool/assets/lucide_usb'
OUT.mkdir(parents=True,exist_ok=True);records=[]
for name,color in COLORS.items():
    url=f'{BASE}/icons/{name}.svg';raw=urllib.request.urlopen(url,timeout=20).read()
    node=ET.fromstring(raw)
    if node.get('viewBox')!='0 0 24 24' or node.get('stroke-width')!='2':raise ValueError('Unexpected source geometry')
    target=OUT/'svg'/f'{name}.svg';target.parent.mkdir(exist_ok=True);target.write_bytes(raw)
    rendered={}
    for size in (24,30,36,48):
        png=resvg_py.svg_to_bytes(svg_string=raw.decode('utf-8').replace('currentColor',color),
            width=size,height=size,skip_system_fonts=True)
        dest=OUT/f'png{size}'/f'{name}.png';dest.parent.mkdir(exist_ok=True);dest.write_bytes(png)
        rendered[str(size)]=hashlib.sha256(png).hexdigest()
    records.append(dict(name=name,color=color,source_url=url,svg_sha256=hashlib.sha256(raw).hexdigest(),png_sha256=rendered))
license=urllib.request.urlopen(BASE+'/LICENSE',timeout=20).read();(OUT/'LICENSE').write_bytes(license)
(OUT/'SOURCES.json').write_text(json.dumps(dict(repository='https://github.com/lucide-icons/lucide',commit=COMMIT,
    renderer='resvg-py '+resvg_py.__version__,stroke_width=2,view_box='0 0 24 24',background='transparent',
    license_sha256=hashlib.sha256(license).hexdigest(),icons=records),indent=2),encoding='utf-8')
print(f'Prepared {len(records)} original SVGs, 36 PNGs and upstream license at {OUT}')
