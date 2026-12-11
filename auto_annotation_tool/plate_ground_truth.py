"""Ground-truth contract for plate annotations.

Ground truth belongs to a concrete plate annotation (polygon), not to the
source image filename. The module deliberately contains no Z2/Z3 UI logic.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any
from uuid import uuid4

from .registration_text import normalize_registration


PLATE_ANNOTATION_ID_ATTR = "plate_annotation_id"
GROUND_TRUTH_TEXT_ATTR = "ground_truth_text"
GROUND_TRUTH_SOURCE_ATTR = "ground_truth_source"

GROUND_TRUTH_SOURCE_MANUAL_Z2 = "manual_z2"
GT_REFERENCE_FIELDS = ('ground_truth_completeness', 'ground_truth_original_reference',
    'ground_truth_masked_positions', 'ground_truth_derivation', 'ground_truth_reference_issue')


def ground_truth_reference_metadata(attributes):
    return {k: attributes[k] for k in GT_REFERENCE_FIELDS if k in (attributes or {})}


def full_plate_ground_truth(attributes):
    """OCR evaluation must never treat a visible-character sequence as a number."""
    state, _ = plate_text_reference(attributes)
    return get_plate_ground_truth(attributes) if state == 'full' else ''


def trusted_character_gt(data):
    """Independent reference for visible signs, without claiming complete OCR."""
    attrs=dict((data or {}).get('plate_attributes') or {},**(data or {}))
    source=attrs.get('ground_truth_source')
    return bool(get_plate_ground_truth(attrs) and (source=='manual_z2' or
        source in {'external_reference','manual_z3'} and attrs.get('ground_truth_completeness') in ('full','partial')))


def character_reference_text(characters, layout=None):
    """Order provider Detect labels by geometric rows, rejecting ambiguous order."""
    import math
    from statistics import median
    alphabet='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    points=[]
    for c in characters or []:
        try:
            symbol=c.get('char') or c.get('character') or alphabet[int(c['class_id'])]
            x1,y1,x2,y2=map(float,c['bbox'])
            if symbol not in alphabet or len(symbol)!=1 or not all(map(math.isfinite,(x1,y1,x2,y2))) or x2<=x1 or y2<=y1:raise ValueError()
            points.append((symbol,(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1))
        except (KeyError,ValueError,TypeError,IndexError):return '', 'ambiguous_character_record', ''
    if not points:return '', 'no_character_reference', ''
    height=median(p[4] for p in points)
    ys=sorted(points,key=lambda p:p[2]);gaps=[ys[i+1][2]-ys[i][2] for i in range(len(ys)-1)]
    split=max(range(len(gaps)),key=gaps.__getitem__) if gaps else None
    two=split is not None and gaps[split]>.55*height
    mx=sum(p[1] for p in points)/len(points);my=sum(p[2] for p in points)/len(points)
    denom=sum((p[1]-mx)**2 for p in points)
    slope=sum((p[1]-mx)*(p[2]-my) for p in points)/denom if denom else 0
    on_baseline=denom>0 and all(abs(p[2]-my-slope*(p[1]-mx))<=.25*height for p in points)
    if len(points)>=3 and on_baseline and layout not in ('two_row','two_row_candidate'):two=False
    if layout in ('two_row','two_row_candidate') and not two:return '', 'ambiguous_two_row_order', ''
    rows=[ys[:split+1],ys[split+1:]] if two else [points]
    if layout=='single_row' and two:return '', 'layout_and_character_rows_disagree', ''
    result=[]
    for row in rows:
        ordered=sorted(row,key=lambda p:p[1])
        # A slanted baseline is legitimate. Reject excessive residuals and
        # indistinguishable horizontal positions rather than guessing a row.
        mx=sum(p[1] for p in row)/len(row);my=sum(p[2] for p in row)/len(row)
        denom=sum((p[1]-mx)**2 for p in row)
        slope=sum((p[1]-mx)*(p[2]-my) for p in row)/denom if denom else 0
        if any(abs(p[2]-my-slope*(p[1]-mx))>.45*height for p in row):return '', 'ambiguous_character_rows', ''
        if any(b[1]-a[1]<.2*min(a[3],b[3]) for a,b in zip(ordered,ordered[1:])):return '', 'ambiguous_character_order', ''
        result.extend(p[0] for p in ordered)
    return ''.join(result), '', 'two_row' if two else 'single_row'


def materialize_external_plate_gt(attributes, *, provider=None, characters=None, source_text=None, layout=None):
    """Populate the native GT contract; reviewed human text always wins."""
    import json
    a=attributes
    source=str(a.get(GROUND_TRUTH_SOURCE_ATTR) or '').lower()
    if source in {'manual','manual_z2','manual_z3','operator'} and get_plate_ground_truth(a):return False
    if a.get('ground_truth_conflict')=='true':return False
    provider=provider or a.get('character_reference_provider') or a.get('source_provider')
    if provider not in {'uc3m','wasilewski'}:return False
    before=dict(a)
    if characters is None:
        try:characters=json.loads(a.get('external_character_boxes') or '[]')
        except (ValueError,TypeError):characters=[]
    original=str(source_text if source_text is not None else a.get('external_text_reference') or a.get('ground_truth_original_reference') or '').strip().upper()
    ordered,issue,inferred_layout=character_reference_text(characters,layout)
    if provider=='uc3m':
        if not original:return False
        working=normalize_plate_ground_truth_text(original.replace('*','').replace('?',''))
        masked=[i for i,c in enumerate(original) if c in '*?']
        # Compare actual visible labels, never create a detection for a mask.
        if ordered and ordered!=working:issue=issue or 'visible_text_and_detect_order_disagree'
        complete='partial' if masked else 'full'
        derivation='provider_lp_id_visible_characters'
    else:
        if not ordered:
            a['ground_truth_reference_issue']=issue
            a['ground_truth_completeness']='ambiguous' if characters else 'missing'
            return a!=before
        working=ordered;masked=[];complete='full';derivation='provider_detect_reading_order'
        original=original or ordered
    a.update(ground_truth_text=working,ground_truth_source='external_reference',
        ground_truth_completeness=complete,ground_truth_original_reference=original,
        ground_truth_masked_positions=json.dumps(masked),ground_truth_derivation=derivation)
    if issue:a['ground_truth_reference_issue']=issue
    else:a.pop('ground_truth_reference_issue',None)
    if inferred_layout and not a.get(PLATE_LAYOUT_GT_ATTR):a[PLATE_LAYOUT_GT_ATTR]=inferred_layout
    return a!=before

PLATE_LAYOUT_GT_ATTR = "plate_layout_gt"
PLATE_LAYOUT_SINGLE_ROW = "single_row"
PLATE_LAYOUT_TWO_ROW = "two_row"
PLATE_LAYOUT_GT_VALUES = frozenset({
    PLATE_LAYOUT_SINGLE_ROW,
    PLATE_LAYOUT_TWO_ROW,
})


def normalize_plate_ground_truth_text(value: Any) -> str:
    """Return canonical registration text stored as plate ground truth."""
    return normalize_registration(value)


def plate_text_reference(attributes) -> tuple[str,str]:
    """Display text GT without filling masked positions or reading AZ boxes."""
    attrs=attributes or {}
    completeness=attrs.get('ground_truth_completeness')
    if completeness in ('partial','ambiguous'):
        return completeness,str(attrs.get('ground_truth_original_reference') or attrs.get('external_text_reference') or attrs.get(GROUND_TRUTH_TEXT_ATTR) or '')
    explicit=str(attrs.get(GROUND_TRUTH_TEXT_ATTR) or '').strip().upper()
    if explicit and not any(c in explicit for c in '*?'):
        return 'full',get_plate_ground_truth(attrs)
    reference=explicit or str(attrs.get('external_text_reference') or '').strip().upper()
    if not reference:return 'missing',''
    if any(c in reference for c in '*?') or attrs.get('ground_truth_source')=='external_partial':return 'partial',reference
    return 'full',normalize_plate_ground_truth_text(reference)


def ensure_plate_annotation_id(
    attributes: MutableMapping[str, Any],
    *,
    id_factory=None,
) -> str:
    """Ensure that one plate polygon has a stable annotation identifier."""
    existing = str(attributes.get(PLATE_ANNOTATION_ID_ATTR) or "").strip()
    if existing:
        return existing

    factory = id_factory or (lambda: uuid4().hex)
    raw_id = str(factory() or "").strip()
    if not raw_id:
        raw_id = uuid4().hex
    annotation_id = f"plate-ann-{raw_id}"
    attributes[PLATE_ANNOTATION_ID_ATTR] = annotation_id
    return annotation_id



def normalize_plate_layout_gt(
    value: Any,
    *,
    default: str = PLATE_LAYOUT_SINGLE_ROW,
) -> str:
    """Normalize Z2 row-layout GT to the vocabulary already used by Z3."""
    raw = str(value or "").strip().lower()
    aliases = {
        "1": PLATE_LAYOUT_SINGLE_ROW,
        "1r": PLATE_LAYOUT_SINGLE_ROW,
        "1-row": PLATE_LAYOUT_SINGLE_ROW,
        "single": PLATE_LAYOUT_SINGLE_ROW,
        "single_row": PLATE_LAYOUT_SINGLE_ROW,
        "single-row": PLATE_LAYOUT_SINGLE_ROW,
        "2": PLATE_LAYOUT_TWO_ROW,
        "2r": PLATE_LAYOUT_TWO_ROW,
        "2-row": PLATE_LAYOUT_TWO_ROW,
        "double": PLATE_LAYOUT_TWO_ROW,
        "two_row": PLATE_LAYOUT_TWO_ROW,
        "two-row": PLATE_LAYOUT_TWO_ROW,
    }
    normalized = aliases.get(raw, raw)
    if normalized in PLATE_LAYOUT_GT_VALUES:
        return normalized

    fallback = str(default or "").strip().lower()
    if fallback in PLATE_LAYOUT_GT_VALUES:
        return fallback
    return ""


def get_plate_layout_gt(
    attributes: MutableMapping[str, Any] | None,
    *,
    default: str = PLATE_LAYOUT_SINGLE_ROW,
) -> str:
    if not isinstance(attributes, MutableMapping):
        return normalize_plate_layout_gt("", default=default)
    return normalize_plate_layout_gt(
        attributes.get(PLATE_LAYOUT_GT_ATTR),
        default=default,
    )


def has_explicit_plate_layout_gt(
    attributes: MutableMapping[str, Any] | None,
) -> bool:
    if not isinstance(attributes, MutableMapping):
        return False
    raw = str(attributes.get(PLATE_LAYOUT_GT_ATTR) or "").strip()
    return bool(
        raw
        and normalize_plate_layout_gt(raw, default="")
        in PLATE_LAYOUT_GT_VALUES
    )


def set_plate_layout_gt(
    attributes: MutableMapping[str, Any],
    layout: Any,
) -> str:
    ensure_plate_annotation_id(attributes)
    normalized = normalize_plate_layout_gt(layout)
    attributes[PLATE_LAYOUT_GT_ATTR] = normalized
    return normalized


def ensure_plate_layout_gt(
    attributes: MutableMapping[str, Any],
) -> str:
    """Materialize Z2's visible default 1R when this plate is edited."""
    return set_plate_layout_gt(
        attributes,
        get_plate_layout_gt(attributes),
    )


def get_plate_ground_truth(attributes: MutableMapping[str, Any] | None) -> str:
    if not isinstance(attributes, MutableMapping):
        return ""
    return normalize_plate_ground_truth_text(
        attributes.get(GROUND_TRUTH_TEXT_ATTR)
    )


def set_plate_ground_truth(
    attributes: MutableMapping[str, Any],
    text: Any,
    *,
    source: str = GROUND_TRUTH_SOURCE_MANUAL_Z2,
) -> str:
    """Assign or clear GT on one concrete plate annotation."""
    ensure_plate_annotation_id(attributes)
    normalized = normalize_plate_ground_truth_text(text)
    if normalized and normalized==get_plate_ground_truth(attributes) and attributes.get('ground_truth_completeness') in ('partial','ambiguous') and source in {'manual','manual_z2','manual_z3','operator'}:
        # Enter/focus-out on an imported working sequence is not evidence that
        # previously masked characters became known.
        return normalized
    if not normalized:
        attributes.pop(GROUND_TRUTH_TEXT_ATTR, None)
        attributes.pop(GROUND_TRUTH_SOURCE_ATTR, None)
        return ""

    attributes[GROUND_TRUTH_TEXT_ATTR] = normalized
    attributes[GROUND_TRUTH_SOURCE_ATTR] = str(
        source or GROUND_TRUTH_SOURCE_MANUAL_Z2
    ).strip()
    if source in {'manual','manual_z2','manual_z3','operator'}:
        attributes['ground_truth_completeness']='full'
        attributes.pop('ground_truth_reference_issue',None)
    return normalized


def ensure_plate_detection_contract(detection) -> dict[str, Any]:
    """Ensure identity and normalize already-present GT on a Detection."""
    attributes = dict(getattr(detection, "attributes", {}) or {})
    ensure_plate_annotation_id(attributes)

    if GROUND_TRUTH_TEXT_ATTR in attributes:
        normalized = normalize_plate_ground_truth_text(
            attributes.get(GROUND_TRUTH_TEXT_ATTR)
        )
        if normalized:
            attributes[GROUND_TRUTH_TEXT_ATTR] = normalized
        else:
            attributes.pop(GROUND_TRUTH_TEXT_ATTR, None)
            attributes.pop(GROUND_TRUTH_SOURCE_ATTR, None)

    attributes[PLATE_LAYOUT_GT_ATTR] = get_plate_layout_gt(attributes)

    detection.attributes = attributes
    return attributes
