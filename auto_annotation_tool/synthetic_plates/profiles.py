"""Physical geometry, number families and appearance are independent fields."""
from functools import lru_cache
from pathlib import Path
import json

DEFAULT_GEOMETRY='car_single'
ASSETS=Path(__file__).with_name('assets')

@lru_cache(maxsize=1)
def geometry_catalog():
    return json.loads((ASSETS/'geometries_pl_p1.json').read_text('utf-8'))

def geometry_spec(geometry=DEFAULT_GEOMETRY,category=None):
    spec=geometry_catalog()['geometries'].get(geometry)
    if spec is None:raise ValueError('Nieznana geometria tablicy.')
    if category is not None and category not in spec['allowed_categories']:
        raise ValueError('Wybrany rodzaj numeru nie występuje dla tej geometrii tablicy.')
    return spec

def combinations():
    return [(g,c) for g,s in geometry_catalog()['geometries'].items() for c in s['allowed_categories']]

def geometry_families(geometry,category):
    geometry_spec(geometry,category)
    return geometry_catalog()['layouts'][geometry+'/'+category]

@lru_cache(maxsize=1)
def small_assets():
    return json.loads((ASSETS/'glyphs_pl_small_v1.json').read_text('utf-8'))

def glyph_set(geometry,car_assets):
    kind=geometry_spec(geometry)['glyph_set']
    return car_assets['glyphs'] if kind=='car' else small_assets()['glyph_sets'][kind]

def glyph_version(geometry,car_assets):
    return car_assets['version'] if geometry_spec(geometry)['glyph_set']=='car' else small_assets()['version']

def canonical_entries(entries):
    """One explicit quota per permitted geometry/category, without silent repair."""
    seen=set();out=[]
    for row in entries:
        g=row.get('geometry',DEFAULT_GEOMETRY);c=row.get('category');geometry_spec(g,c)
        if c is None:raise ValueError('W wierszu partii brakuje rodzaju tablicy.')
        n=row.get('count',0)
        if isinstance(n,bool) or int(n)!=float(n) or int(n)<0:
            raise ValueError('Liczba baz musi być nieujemną liczbą całkowitą.')
        if (g,c) in seen:raise ValueError('Powtórzony wiersz geometrii i rodzaju tablicy.')
        seen.add((g,c))
        if int(n):out.append(dict(geometry=g,category=c,count=int(n),prefixes=list(row.get('prefixes') or [])))
    if not out or sum(r['count'] for r in out)>100000:
        raise ValueError('Podaj od 1 do 100000 tablic bazowych.')
    return out
