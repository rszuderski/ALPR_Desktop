"""Typed procedural roots in the existing dataset provenance contract."""
from __future__ import annotations
from .grammar import canonical_hash

SCHEMA="alpr.procedural_plate_root.v1"


def make_root(recipe):
    return dict(schema=SCHEMA,sha256=canonical_hash(recipe),recipe=recipe)


def validate_root(root):
    if not isinstance(root,dict) or root.get("schema")!=SCHEMA:
        raise ValueError("Brak rozpoznanego korzenia proceduralnego.")
    recipe=root.get("recipe")
    if not isinstance(recipe,dict) or canonical_hash(recipe)!=root.get("sha256"):
        raise ValueError("Receptura syntetycznej tablicy nie zgadza się z jej SHA.")
    required=("text","category","seed","profile_version","renderer_version","glyph_version","assets_sha256")
    if any(k not in recipe for k in required):raise ValueError("Niepełna receptura syntetycznej tablicy.")
    from .grammar import validate, VERSION
    import re
    if recipe["profile_version"]!=VERSION:raise ValueError("Brak obsługi zapisanej wersji profilu proceduralnego.")
    if not re.fullmatch(r"[0-9a-f]{64}",str(recipe["assets_sha256"])):
        raise ValueError("Nieprawidłowy podpis zasobów profilu.")
    if type(recipe["seed"]) is not int:raise ValueError("Nieprawidłowy seed tablicy proceduralnej.")
    if recipe["glyph_version"]=="pl_official_digitisation_v1":
        raise ValueError("Pierwsza próba glifów zawierała niepełną literę A. Zachowano historię, ale do TRAIN użyj profilu glifów v2.")
    validate(recipe["text"],recipe["category"],geometry=recipe.get('geometry_id','car_single'))
    return root


def resolve_procedural(path,*,root,rows,visited=frozenset()):
    if path in visited:return None
    candidates=rows.get(path,[])
    found=[]
    for row in candidates:
        value=row.get("procedural_root") or (row.get("provenance") or {}).get("procedural_root")
        if value:found.append(validate_root(value))
    if found:
        if len({r["sha256"] for r in found})!=1:raise ValueError("Sprzeczne korzenie proceduralne obrazu.")
        return found[0]
    for row in candidates:
        if row.get("source_image"):
            source=(root/row["source_image"]).resolve()
            result=resolve_procedural(source,root=root,rows=rows,visited=visited|{path})
            if result:found.append(result)
    if len({r["sha256"] for r in found})>1:raise ValueError("Sprzeczne pochodzenie wariantu.")
    return found[0] if found else None


def require_train(row,split):
    value=row.get("procedural_root") or (row.get("provenance") or {}).get("procedural_root")
    if value:
        validate_root(value)
        if split!="train":raise ValueError("Nowe tablice proceduralne i ich warianty mogą należeć wyłącznie do TRAIN.")
        if row.get("source_image_sha256") or str(row.get("source_image_id","")).startswith("img-sha256-"):
            raise ValueError("Korzeń proceduralny nie może być oznaczony jako fotografia źródłowa.")
