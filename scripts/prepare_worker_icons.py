"""Build-time only: add original, pinned Lucide icons to the existing IconManager."""
from pathlib import Path
import hashlib
import json
import sys
import urllib.request
import xml.etree.ElementTree as ET

if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
import resvg_py

root = Path(__file__).resolve().parents[1]
assets = root / 'auto_annotation_tool/assets/lucide'
version = json.loads((assets / 'VERSION.json').read_text('utf-8'))
base = 'https://raw.githubusercontent.com/lucide-icons/lucide/' + version['version']
names = ('network','laptop','server','link','list-ordered','file-text','upload','download')
records = []
for name in names:
    raw = urllib.request.urlopen(base + '/icons/' + name + '.svg', timeout=30).read()
    svg = ET.fromstring(raw)
    if svg.get('viewBox') != '0 0 24 24' or svg.get('stroke-width') != '2':
        raise ValueError('Unexpected upstream icon geometry')
    path = assets / 'icons' / (name + '.svg')
    if path.exists() and path.read_bytes() != raw:
        raise ValueError('Existing icon differs; do not overwrite')
    path.write_bytes(raw)
    for size in (16,20,24,32,40,48,64,80,96):
        (assets/'icons'/f'{name}-{size}.png').write_bytes(resvg_py.svg_to_bytes(
            svg_string=raw.decode().replace('currentColor','#ffffff'),width=size,height=size,skip_system_fonts=True))
    records.append(dict(name=name,url=base+'/icons/'+name+'.svg',sha256=hashlib.sha256(raw).hexdigest()))
(assets/'WORKER_ICONS.json').write_text(json.dumps(dict(version=version['version'],renderer='resvg-py '+resvg_py.__version__,icons=records),indent=2),encoding='utf-8')
print('Original SVG + PNG icons:',len(records))
