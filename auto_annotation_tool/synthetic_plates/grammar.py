"""Versioned Polish P0 grammar. Applies ONLY to procedural material."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re
from .profiles import DEFAULT_GEOMETRY,geometry_spec,geometry_families,canonical_entries

ASSETS = Path(__file__).with_name("assets")
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LETTERS = "ABCDEFGHIJKLMNOPRSTUVWXYZ"
SUFFIX_LETTERS = "".join(c for c in LETTERS if c not in "BDIOZ")
VERSION = "pl_20261210"
CATEGORIES = ("ordinary", "historic", "individual")
NAMES = dict(ordinary="Zwyczajna", historic="Zabytkowa", individual="Indywidualna")


@lru_cache(maxsize=1)
def catalog():
    return json.loads((ASSETS/"profiles_pl_20261210.json").read_text("utf-8"))


@lru_cache(maxsize=1)
def territories():
    return json.loads((ASSETS/"territories_pl_20261210.json").read_text("utf-8"))


@lru_cache(maxsize=1)
def prefixes():
    # County belongs to its province row. Secondary series are deliberately
    # not asserted to be in issuance; individual uses the statutory exception.
    return {row["province_letters"][0]+suffix: row for row in territories()["counties"] for suffix in row["suffixes"]}


def province_letters():
    return {letter for row in territories()["provinces"] for letter in row["letters"]}


@lru_cache(maxsize=1)
def words():
    return json.loads((ASSETS/"individual_terms_v1.json").read_text("utf-8"))


@dataclass(frozen=True)
class Number:
    category: str
    text: str
    prefix: str
    suffix: str
    family: str
    profile_version: str = VERSION
    geometry: str = DEFAULT_GEOMETRY


def families(category,geometry=DEFAULT_GEOMETRY):
    if category not in CATEGORIES:
        raise ValueError("Ten rodzaj tablicy nie ma sprawdzonego profilu.")
    geometry_spec(geometry,category)
    return catalog()["profiles"][category]["families"] if geometry==DEFAULT_GEOMETRY else geometry_families(geometry,category)


def _match_tokens(text, tokens):
    regex = "".join(f"([0-9]{{{int(t[1:])}}})" if t.startswith("D") else f"([{SUFFIX_LETTERS}])" for t in tokens)
    m = re.fullmatch(regex, text)
    return bool(m and all(int(v)>0 for t,v in zip(tokens,m.groups()) if t.startswith("D")))


def validate(text: str, category: str, *, allowed_prefixes=None,geometry=DEFAULT_GEOMETRY) -> Number:
    """No silent deletion, case replacement or repair of invalid input."""
    fs = families(category,geometry)
    if not isinstance(text,str) or not text or not re.fullmatch(r"[A-Z0-9]+",text):
        raise ValueError("Numer musi zawierać wyłącznie wielkie litery ASCII i cyfry, bez spacji.")
    if text[0] not in province_letters() or text[0] not in LETTERS:
        raise ValueError("Pierwszy znak musi być dozwoloną literą województwa.")
    if "Q" in text:
        raise ValueError("Polski profil nie dopuszcza litery Q. Klasy modelu pozostają bez zmian.")
    if category == "individual":
        prefix,suffix=text[:2],text[2:]
        if len(prefix)!=2 or prefix[1] not in "0123456789":
            raise ValueError("Tablica indywidualna wymaga litery województwa i cyfry.")
        if suffix not in words()["approved_terms"]:
            raise ValueError("Treść indywidualna nie znajduje się w sprawdzonym słowniku tego profilu.")
        pattern="".join("D" if c.isdigit() else "I" for c in suffix)
        matches=[f for f in fs if f["pattern"]==pattern]
    else:
        matches=[]
        prefix=suffix=""
        for f in fs:
            p=text[:f["prefix_length"]];s=text[f["prefix_length"]:]
            valid_prefixes={row['letters'][0] for row in territories()['provinces']} if geometry=='car_reduced' else prefixes()
            if p in valid_prefixes and _match_tokens(s,f["tokens"]):
                matches.append(f);prefix,suffix=p,s
    if not matches:
        raise ValueError("Numer nie pasuje do wyróżnika, układu liter lub dodatnich grup cyfr tego profilu.")
    if allowed_prefixes and prefix not in set(allowed_prefixes):
        raise ValueError("Numer nie należy do wybranych wyróżników.")
    return Number(category,text,prefix,suffix,matches[0]["id"],geometry=geometry)


def available_prefixes(category, allowed=None,geometry=DEFAULT_GEOMETRY):
    geometry_spec(geometry,category)
    values = sorted(p+str(n) for p in province_letters() for n in range(10)) if category=="individual" else sorted(prefixes())
    if geometry=='car_reduced':values=sorted(row['letters'][0] for row in territories()['provinces'])
    if allowed:
        unknown=set(allowed)-set(values)
        if unknown:raise ValueError("Nieobsługiwane wyróżniki: "+", ".join(sorted(unknown)))
        values=[p for p in values if p in allowed]
    if not values:raise ValueError("Brak wyróżników dla wybranego rodzaju tablic.")
    return values


def generate_number(category, rng, *, family=None, allowed_prefixes=None,geometry=DEFAULT_GEOMETRY):
    pool=available_prefixes(category,allowed_prefixes,geometry)
    fs=[f for f in families(category,geometry) if (family is None or f["id"]==family) and
        (category=="individual" or any(len(p)==f["prefix_length"] for p in pool))]
    if not fs:raise ValueError("Wybrana rodzina nie występuje dla tych wyróżników.")
    f=rng.choice(fs)
    if category=="individual":
        choices=[w for w in words()["approved_terms"] if "".join("D" if c.isdigit() else "I" for c in w)==f["pattern"]]
        suffix=rng.choice(choices);prefix=rng.choice(pool)
    else:
        prefix=rng.choice([p for p in pool if len(p)==f["prefix_length"]])
        suffix="".join(str(rng.randint(1,10**int(t[1:])-1)).zfill(int(t[1:])) if t.startswith("D")
                       else rng.choice(SUFFIX_LETTERS) for t in f["tokens"])
    return validate(prefix+suffix,category,allowed_prefixes=allowed_prefixes,geometry=geometry)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def plan_numbers(counts, seed, *, mode="random", targets=None, train_histogram=None, allowed_prefixes=None, target_scope="number",entries=None,
                 reserved_texts=(), unique_text=False, reserved_hashes=()):
    """Finite search; category quotas never change to meet a character target."""
    if mode not in {"random","balanced","targeted"}:raise ValueError("Nieznany sposób doboru.")
    if target_scope not in {"number","suffix"}:raise ValueError("Cel dotyczy całego numeru albo wyróżnika pojazdu.")
    mixed=entries is not None
    entries=canonical_entries(entries) if mixed else None
    if mixed:
        counts=dict(Counter({c:sum(r['count'] for r in entries if r['category']==c) for c in CATEGORIES}))
    for c,v in counts.items():
        families(c)
        if isinstance(v,bool) or int(v)!=float(v) or int(v)<0:
            raise ValueError("Liczby tablic muszą być nieujemnymi liczbami całkowitymi.")
    counts={c:int(v) for c,v in counts.items() if int(v)>0}
    if not counts or sum(counts.values())>100000:raise ValueError("Podaj od 1 do 100000 tablic bazowych.")
    for c in counts:families(c)
    for c,n in (targets or {}).items():
        if isinstance(n,bool) or int(n)!=float(n) or int(n)<0:
            raise ValueError("Cele klas muszą być nieujemnymi liczbami całkowitymi.")
    targets={str(c):int(n) for c,n in (targets or {}).items() if int(n)>0}
    if set(targets)-set(ALPHABET):raise ValueError("Cele muszą odpowiadać istniejącym 36 klasom MZ.")
    if mode=="balanced" and train_histogram is None:raise ValueError("Dobór zrównoważony wymaga histogramu części TRAIN.")
    allowed_prefixes=allowed_prefixes or {}
    entries=entries if mixed else [dict(geometry=DEFAULT_GEOMETRY,category=c,count=n,prefixes=allowed_prefixes.get(c,[])) for c,n in counts.items()]
    for row in entries:available_prefixes(row['category'],row['prefixes'],row['geometry'])
    possible=set()
    for row in entries:
        c=row['category']
        if target_scope=="number":possible.update("".join(available_prefixes(c,row['prefixes'],row['geometry'])))
        possible.update("".join(words()["approved_terms"]) if c=="individual" else SUFFIX_LETTERS+"0123456789")
    unreachable={c:n for c,n in targets.items() if c not in possible}
    rng=random.Random(int(seed));seen=set();reserved=set(reserved_texts);reserved_hashes=set(reserved_hashes)
    actual=Counter();target_actual=Counter();position_counts={};out=[]
    category_order=[row for row in entries for _ in range(row['count'])]
    rng.shuffle(category_order)
    for row in category_order:
        category=row['category'];geometry=row['geometry']
        candidates=[]
        for _ in range(64 if mode!="random" else 24):
            number=generate_number(category,rng,allowed_prefixes=row['prefixes'],geometry=geometry)
            key=(geometry,category,number.text) if mixed else number.text
            if key in seen or number.text in reserved or (reserved_hashes and canonical_hash(number.text) in reserved_hashes):continue
            h=Counter(number.text if target_scope=="number" else number.suffix)
            if mode=="targeted":
                score=sum(min(n,max(0,targets.get(c,0)-target_actual[c])) for c,n in h.items())
            elif mode=="balanced":
                score=sum(n/(1+int(train_histogram.get(c,0))+actual[c]) for c,n in h.items())
            else:score=0
            candidates.append((score,number))
            if mode=="random":break
        if not candidates:
            raise ValueError("Osiągnięto limit różnorodnych numerów dla wybranych wyróżników. Zmniejsz partię lub poszerz wybór.")
        number=max(candidates,key=lambda v:v[0])[1]
        seen.add((geometry,category,number.text) if mixed else number.text);actual.update(number.text);out.append(number)
        if unique_text:reserved.add(number.text)
        target_actual.update(number.text if target_scope=="number" else number.suffix)
        for i,c in enumerate(number.text):
            key=f"{category}:{i}:{c}";position_counts[key]=position_counts.get(key,0)+1
    return out,dict(requested_categories=counts,planned_characters=dict(actual),position_counts=position_counts,
        targets=targets,target_scope=target_scope,planned_target_characters=dict(target_actual),
        unreachable=unreachable,unmet={c:max(0,n-target_actual[c]) for c,n in targets.items() if target_actual[c]<n},
        seed=int(seed),mode=mode,search_candidates_per_plate=64 if mode!="random" else 24,
        requested_entries=entries)
