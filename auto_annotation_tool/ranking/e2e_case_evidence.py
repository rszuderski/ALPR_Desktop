"""Derived case evidence over existing native E2E and GT-crop results."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import csv
import json
import uuid
from ..training.run_evidence import file_sha


def cases(report, *, pair=None, domain="ALL", readable_only=False, include_fp=True):
    result = []
    for label, score in (report.get("scoring") or {}).items():
        if pair is not None and label != pair:
            continue
        for row in score["gt_rows"]:
            if domain != "ALL" and row["domain"] != domain:
                continue
            if readable_only and not row["readable"]:
                continue
            result.append({"pair": label, **row, "record_kind": "GT"})
        if include_fp and not readable_only:
            result.extend({"pair": label, "plate_id": "FP", **row, "record_kind": "FP"}
                          for row in score["fp_rows"] if domain == "ALL" or row["domain"] == domain)
    return result


def alignment_ambiguity(ground_truth, prediction):
    n, m = len(ground_truth), len(prediction)
    costs = [[0] * (m+1) for _ in range(n+1)]
    ways = [[0] * (m+1) for _ in range(n+1)]
    for i in range(n+1): costs[i][0], ways[i][0] = i, 1
    for j in range(m+1): costs[0][j], ways[0][j] = j, 1
    for i in range(1,n+1):
        for j in range(1,m+1):
            choices = [(costs[i-1][j-1] + (ground_truth[i-1]!=prediction[j-1]), ways[i-1][j-1]),
                       (costs[i-1][j]+1, ways[i-1][j]), (costs[i][j-1]+1, ways[i][j-1])]
            value = min(x[0] for x in choices)
            costs[i][j], ways[i][j] = value, min(2,sum(count for cost,count in choices if cost==value))
    return costs[n][m], ways[n][m]>1


def mz_records(verified_mz, label):
    if verified_mz.get("status") != "PASS":
        raise ValueError("GT-crop report is not verified")
    path = Path(verified_mz["runs_dir"]) / label / "rows.jsonl"
    expected = verified_mz["source_files"].get(str(path.resolve()))
    if not expected or file_sha(path) != expected:
        raise ValueError("GT-crop source changed or unverified")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = [(r["source_file_sha256"], r["plate_id"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate GT-crop key")
    return dict(zip(keys,rows)), {"source_path":str(path.resolve()),"file_sha256":expected}


def pair_evidence(report, verified_mz):
    result, matrices, proofs = [], [], []
    for pair in report["protocol"]["pairs"]:
        mz, proof = mz_records(verified_mz,pair["mz"]);proofs.append(proof)
        e2e_model=next(m for m in report["protocol"]["mz_models"] if m["label"]==pair["mz"])
        if verified_mz["summaries"][pair["mz"]]["checkpoint_sha256"] != e2e_model["checkpoint_sha256"]:
            raise ValueError("GT-crop and E2E checkpoint differ")
        matrix=Counter()
        for r in cases(report,pair=pair["id"],include_fp=False):
            key=r["scene_sha256"],r["plate_id"];score=r.get("scoring")
            record={**r,"gt_crop":None,"alignment_ambiguous":None,"geometry_cause":"UNKNOWN"}
            if r["readable"]:
                if key not in mz or mz[key]["ground_truth"]!=score["ground_truth"]:
                    raise ValueError("Missing or conflicting paired GT")
                if mz[key].get("checkpoint_label")!=pair["mz"]:
                    raise ValueError("Wrong GT-crop model")
                distance,ambiguous=alignment_ambiguity(score["ground_truth"],score["prediction"])
                if distance!=score["edit_distance"]:
                    raise ValueError("Native distance differs from minimal Levenshtein")
                record.update(gt_crop=mz[key],alignment_ambiguous=ambiguous)
                matrix[(bool(mz[key]["exact_match"]),bool(score["exact_match"]))]+=1
            result.append(record)
        matrices.extend({"pair":pair["id"],"gt_crop_correct":a,"e2e_correct":b,"plates":n}
                        for (a,b),n in sorted(matrix.items()))
    return {"schema":"alpr.e2e.paired_case_evidence.v1","records":result,"matrix":matrices,"proof":proofs,
            "inference_performed":False,"limitations":["Edits are not causal diagnoses","Ambiguous optimal alignments are explicit"]}


def export_case_evidence(run_dir, verified_mz, output_root):
    from .e2e_eval_runner import load_campaign
    report=load_campaign(run_dir)
    value=pair_evidence(report,verified_mz)
    root=Path(output_root).resolve();run_root=Path(run_dir).resolve()
    protected=[run_root]+[Path(p).resolve() for p in report["protocol"].get("protected_roots",[])]
    if any(root.is_relative_to(p) for p in protected):
        raise ValueError("Export inside historical source is forbidden")
    name="case_evidence_"+datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8]
    stage=root/(name+".partial");stage.mkdir(parents=True,exist_ok=False)
    (stage/"paired_cases.json").write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    rows=[]
    for r in value["records"]:
        score=r.get("scoring") or {};mz=r.get("gt_crop") or {}
        rows.append({"pair":r["pair"],"scene_sha256":r["scene_sha256"],"plate_id":r["plate_id"],"domain":r["domain"],
                     "readable":r["readable"],"ground_truth":score.get("ground_truth"),"e2e":score.get("prediction"),
                     "gt_crop":mz.get("prediction"),"native_failure":r["failure"],
                     "edit_distance":score.get("edit_distance"),"alignment_ambiguous":r["alignment_ambiguous"],
                     "geometry_cause":"UNKNOWN"})
    with (stage/"per_plate.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else []);writer.writeheader();writer.writerows(rows)
    sources={str(Path(run_dir)/n):file_sha(Path(run_dir)/n) for n in ("scoring.json","scoring_reference.json","protocol.json","completion_manifest.json")}
    (stage/"provenance.json").write_text(json.dumps({"source_run":str(run_root),"source_files":sources,
        "gt_crop_sources":value["proof"],"export_code_sha256":file_sha(__file__),"inference_performed":False},indent=2),encoding="utf-8")
    for proof in value["proof"]:
        if file_sha(proof["source_path"])!=proof["file_sha256"]:raise ValueError("GT-crop changed during export")
    export_case_images(report,value,verified_mz,stage)
    destination=root/name;stage.rename(destination)
    return destination



def export_case_images(report, value, verified_mz, output, *, limit=28, selection=None):
    """A bounded, deterministic catalogue using the same renderer as the GUI."""
    from .e2e_case_images import render_case
    from PIL import Image, ImageDraw
    if selection is not None:
        selected=list(selection)
    else:
        selected=[]; seen=set()
        for row in cases(report):
            if row["record_kind"]=="FP" and row["scene_sha256"] not in seen:
                selected.append(row);seen.add(row["scene_sha256"])
                if len(selected)==min(2,limit):break
        groups={}
        for row in value["records"]:
            score=row.get("scoring") or {};mz=row.get("gt_crop") or {}
            category=(row["pair"],row["domain"],row.get("failure") or ("CORRECT" if row["readable"] else "UNREADABLE_GT"),
                      mz.get("exact_match"),score.get("exact_match"))
            groups.setdefault(category,[]).append(row)
        queues=list(groups.values())
        while queues and len(selected)<limit:
            next_queues=[]
            for queue in queues:
                while queue and queue[0]["scene_sha256"] in seen:queue.pop(0)
                if queue:
                    row=queue.pop(0);seen.add(row["scene_sha256"]);selected.append(row)
                if queue:next_queues.append(queue)
                if len(selected)>=limit:break
            queues=next_queues
    figures=Path(output)/"figures";figures.mkdir()
    index=[]
    for i,row in enumerate(selected,1):
        scene,crop,note,proof=render_case(report,row,verified_mz)
        scene.thumbnail((1400,1000))
        width=max(scene.width,crop.width if crop else 0,700)
        if selection is not None:
            from PIL import ImageFont
            import textwrap
            try:font=ImageFont.truetype('segoeui.ttf',18)
            except OSError:font=ImageFont.load_default()
            caption=row['pair'].replace('__',' + ')+' | '+row['domain']+' | '+CATEGORY_LABELS.get(observed_category(row),observed_category(row))
            caption+='\n'+note+'\nPrzyczyna geometryczna lub obrazowa: nieustalona. Zapisany wynik, bez nowej inferencji.'
            caption='\n'.join(textwrap.fill(line,width=max(55,width//10)) for line in caption.splitlines())
            header=28*len(caption.splitlines())+16
        else:caption=note;font=None;header=35
        plate=Image.new("RGB",(width,scene.height+(crop.height if crop else 0)+header+50),"white")
        d=ImageDraw.Draw(plate);d.multiline_text((10,8),caption,fill="black",font=font,spacing=5)
        plate.paste(scene,(0,header))
        if crop:plate.paste(crop,(0,scene.height+header+10))
        name=f"case_{i:02d}.png";plate.save(figures/name)
        index.append({"figure":"figures/"+name,"note":note,**proof,"figure_sha256":file_sha(figures/name),"domain":row.get("domain"),"category":observed_category(row),"prediction_index":row.get("prediction_index"),"selection_reason":row.get("selection_reason","legacy_selection"),"caption":caption})
        scene.close()
        if crop:crop.close()
        plate.close()
    (Path(output)/"examples.json").write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding="utf-8")
    return index



CATEGORY_LABELS = {
    'CORRECT':'Poprawny cały numer',
    'MT_NO_DETECTION':'MT nie zwrócił detekcji',
    'MT_UNMATCHED_GT':'Detekcja MT niedopasowana do tej tablicy GT',
    'MZ_NO_CHARACTERS':'MZ nie zwrócił znaków',
    'OCR_MISMATCH':'Odczyt znaków różni się od GT',
    'UNREADABLE_GT':'Nieczytelny numer w GT — poza oceną tekstu',
    'FP':'Fałszywa detekcja — poza mianownikiem tekstu',
    'WRONG_UNCLASSIFIED':'Błędny odczyt bez zapisanej kategorii',
    'UNKNOWN_EVIDENCE':'Brak kompletnej oceny — wynik nieustalony',
}


def observed_category(row):
    """Name the persisted observation; never infer a geometric or image cause."""
    if row.get('record_kind')=='FP':return 'FP'
    if not row.get('readable'):return 'UNREADABLE_GT'
    score=row.get('scoring')
    if not isinstance(score,dict) or not isinstance(score.get('exact_match'),bool):return 'UNKNOWN_EVIDENCE'
    if score['exact_match']:
        if row.get('failure') not in (None,'','CORRECT'):raise ValueError('NATIVE_FAILURE_SCORE_CONFLICT')
        return 'CORRECT'
    return row.get('failure') or 'WRONG_UNCLASSIFIED'


def error_breakdown(report,paired=None):
    """Count the existing native rows and alignments, retaining all denominators."""
    from .e2e_eval_report import summary_rows
    summaries=[]
    for metric in summary_rows(report,'ALL'):
        pid=metric['pair'];rows=cases(report,pair=pid);readable=[r for r in rows if r.get('readable') and r['record_kind']=='GT']
        counts=Counter(observed_category(r) for r in rows);unknown=counts['UNKNOWN_EVIDENCE'];failures=len(readable)-counts['CORRECT']-unknown
        if len(readable)!=metric['plates'] or (not unknown and counts['CORRECT']!=metric['exact_matches']):raise ValueError('NATIVE_CATEGORY_DENOMINATOR_MISMATCH')
        edits=characters=None;operations={};ambiguous=None
        if not unknown:
            operations=dict(Counter(a['kind'] for r in readable for a in r['scoring'].get('alignment',[])))
            characters=sum(len(r['scoring']['ground_truth']) for r in readable);edits=sum(r['scoring']['edit_distance'] for r in readable)
            if characters!=metric['ground_truth_characters']:raise ValueError('NATIVE_CHARACTER_DENOMINATOR_MISMATCH')
            if sum(operations.get(k,0) for k in ('incorrect','missing','extra'))!=edits:raise ValueError('NATIVE_ALIGNMENT_COUNT_MISMATCH')
        if paired:
            joined=[r for r in paired['records'] if r['pair']==pid and r.get('readable')]
            ambiguous=sum(r['alignment_ambiguous'] is True for r in joined) if len(joined)==len(readable) and all(r.get('alignment_ambiguous') is not None for r in joined) else None
        categories=[]
        ordered=list(CATEGORY_LABELS)+sorted(set(counts)-set(CATEGORY_LABELS))
        for code in ordered:
            if not counts[code]:continue
            unit='false-positive detection' if code=='FP' else 'unreadable GT plate' if code=='UNREADABLE_GT' else 'readable GT plate'
            denominator=None if code=='FP' else len([r for r in rows if r['record_kind']=='GT']) if code=='UNREADABLE_GT' else len(readable)
            categories.append(dict(pair=pid,category=code,label=CATEGORY_LABELS.get(code,'Pozostały zapis: '+code),count=counts[code],denominator=denominator,error_denominator=failures if code not in {'FP','UNREADABLE_GT','CORRECT','UNKNOWN_EVIDENCE'} else None,unit=unit,scenes=metric['processed_scenes'],cause='UNKNOWN'))
        summaries.append(dict(pair=pid,categories=categories,readable=len(readable),correct=counts['CORRECT'],failures=failures,unknown=unknown,reference_characters=characters,edit_operations=edits,operations=operations,ambiguous_alignments=ambiguous,cer=metric['cer'],inference_performed=False))
    return summaries


def balanced_examples(report,paired,*,pairs=None,existing=(),per_pair=16):
    """Illustrative stratified catalogue; not a random or causal sample."""
    all_rows=cases(report);wanted=pairs if pairs is not None else [p['id'] for p in report['protocol']['pairs']]
    key=lambda r:(r['pair'],r['scene_sha256'],r['plate_id'])
    occupied={key(r) for r in existing};selected=[]
    joined={key(r):r for r in paired.get('records',[])}
    for pid in wanted:
        rows=sorted((r for r in all_rows if r['pair']==pid and key(r) not in occupied),key=lambda r:(r['scene_sha256'],r['plate_id'],r.get('prediction_index') if r.get('prediction_index') is not None else -1))
        groups={}
        for row in rows:groups.setdefault((observed_category(row),row['domain']),[]).append(row)
        chosen=[];seen_scenes=set()
        def take(candidates,reason):
            available=[r for r in candidates if key(r) not in occupied]
            preferred=[r for r in available if r['scene_sha256'] not in seen_scenes] or available
            if not preferred or len(chosen)>=per_pair:return
            if observed_category(preferred[0])=='OCR_MISMATCH':preferred=sorted(preferred,key=lambda r:(r['scoring']['edit_distance'],r['scene_sha256'],r['plate_id']));row=preferred[len(preferred)//2]
            else:row=preferred[0]
            chosen.append(dict(row,selection_reason=reason));occupied.add(key(row));seen_scenes.add(row['scene_sha256'])
        group_keys=sorted(groups,key=lambda k:((list(CATEGORY_LABELS).index(k[0]) if k[0] in CATEGORY_LABELS else len(CATEGORY_LABELS)),k[1]))
        if len(group_keys)>per_pair:raise ValueError('EXAMPLE_QUOTA_TOO_SMALL_FOR_CATEGORY_DOMAIN_COVERAGE')
        for group in group_keys:take(groups[group],'coverage:'+group[0]+':'+group[1])
        for gt,e2e in ((True,False),(False,True)):
            candidates=[r for r in rows if key(r) in joined and joined[key(r)].get('gt_crop') and joined[key(r)]['gt_crop']['exact_match']==gt and bool((r.get('scoring') or {}).get('exact_match'))==e2e]
            take(candidates,'contrast:gt_crop='+str(gt)+',e2e='+str(e2e))
        while len(chosen)<per_pair:
            before=len(chosen)
            for group in group_keys:take(groups[group],'balanced_extra:'+group[0]+':'+group[1])
            if len(chosen)==before:break
        selected.extend(chosen)
    return selected


Q8_READABILITY = {'CLEAR': 'Tak, wyraźnie', 'DIFFICULT': 'Tak, ale z trudem', 'UNREADABLE': 'Nie'}
Q8_CAUSES = {'CHARACTERS': 'Znaki', 'DETECTION_CROP': 'Wykrycie lub wycięcie', 'IMAGE_QUALITY': 'Jakość obrazu', 'UNKNOWN': 'Nie wiadomo'}
Q8_OUTCOMES = {'CORRECT':'Poprawny tekst', 'ERROR':'Błędny tekst lub brak odczytu',
               'FP':'Detekcja bez przypisanego GT (FP)', 'UNREADABLE_GT':'Nieczytelny GT — tekst N/A',
               'UNKNOWN_EVIDENCE':'Niekompletne dane — tekst N/A'}
Q8_CAUSE_NA = {'NOT_APPLICABLE':'Nie dotyczy', 'NOT_EVALUABLE':'N/A — tekst poza oceną'}
Q8_SAMPLE_LIMIT = 'Wybrane przykłady są materiałem jakościowym. Rozkład wskazań operatora nie jest reprezentatywnym pomiarem przyczyn wszystkich błędów EVAL396.'
Q8_REVIEW_INSTRUCTIONS = 'Poprawny tekst: jeden wybór czytelności. Błędny tekst, brak odczytu lub FP: czytelność i prawdopodobna przyczyna. Tekst poza kwalifikacją: tylko czytelność, wynik tekstowy N/A. Zapis automatyczny; opinie operatora są oddzielone od scoringu.'


def q8_gt_text_source(report,row):
    """Explain the saved text decision independently of crop appearance or Pose."""
    if row.get('record_kind')=='FP':return dict(status='NOT_APPLICABLE',label='brak przypisania',decision=None)
    plate=next((p for scene in report.get('reference',[]) if scene.get('sha256')==row.get('scene_sha256')
                for p in scene.get('plates',[]) if p.get('plate_id')==row.get('plate_id')),None)
    score=row.get('scoring') or {}
    if plate is None:
        return dict(status='SCORING_ONLY' if row.get('readable') is True and score.get('ground_truth') else 'NOT_RECORDED',
                    label=score.get('ground_truth') or 'brak zachowanego statusu tekstu GT (N/A)',decision=None)
    decision=plate.get('text_decision');text=plate.get('ground_truth_text')
    if decision=='excluded_unreadable':status,label='EXCLUDED_UNREADABLE','świadomie oznaczony jako nieczytelny (N/A)'
    elif plate.get('ocr_eligible') is True and isinstance(text,str) and text.strip():status,label='QUALIFIED',score.get('ground_truth') or text
    elif not isinstance(text,str) or not text.strip() or decision not in ('approved',None):status,label='MISSING_ANNOTATION','brak kompletnej anotacji tekstowej (N/A)'
    else:status,label='UNQUALIFIED','tekst poza kwalifikacją (N/A)'
    return dict(status=status,label=label,decision=decision,ocr_eligible=plate.get('ocr_eligible'),source_annotation_id=plate.get('source_annotation_id'))


def q8_outcome(row):
    """Reuse native qualification/exact-match; no new scoring or causal inference."""
    if row.get('record_kind')=='FP':return 'FP'
    text_state=(row.get('_gt_text_source') or {}).get('status')
    if text_state in {'MISSING_ANNOTATION','NOT_RECORDED','UNQUALIFIED'}:return 'UNKNOWN_EVIDENCE'
    if text_state=='EXCLUDED_UNREADABLE':return 'UNREADABLE_GT' if row.get('readable') is False else 'UNKNOWN_EVIDENCE'
    if row.get('readable') is False:return 'UNREADABLE_GT'
    score=row.get('scoring') or {}
    if row.get('readable') is not True or not isinstance(score.get('ground_truth'),str) or not score['ground_truth']:
        return 'UNKNOWN_EVIDENCE'
    if row.get('failure')=='UNKNOWN_EVIDENCE':return 'UNKNOWN_EVIDENCE'
    if score.get('exact_match') is True and row.get('prediction') and row.get('failure') in (None,'','CORRECT'):return 'CORRECT'
    if score.get('exact_match') is False:return 'ERROR'
    return 'UNKNOWN_EVIDENCE'


def q8_needs_cause(row):return q8_outcome(row) in {'ERROR','FP'}


def q8_cause_label(row,answer):
    outcome=q8_outcome(row)
    if not q8_needs_cause(row):return Q8_CAUSE_NA['NOT_APPLICABLE' if outcome=='CORRECT' else 'NOT_EVALUABLE']
    return Q8_CAUSES.get(answer.get('cause'),'N/A')


def q8_review_directory(repo_root,index_path):
    return Path(repo_root)/'Workspace/research_reviews/Q8'/file_sha(index_path)


class Q8ReviewStore:
    """One or two subjective choices outside immutable GT/predictions; atomic commits."""
    def __init__(self, index_path, output_dir, report, *, readonly=False):
        import hashlib
        import sqlite3
        self.index_path = Path(index_path).resolve()
        self.index_sha256 = file_sha(self.index_path)
        index = json.loads(self.index_path.read_text(encoding='utf-8-sig'))
        if index.get('schema') != 'alpr.q8.review_index.v1':
            raise ValueError('Nieprawidłowy indeks Q8.')
        if Path(index['source_run']).resolve() != Path(report['run_dir']).resolve():
            raise ValueError('Indeks Q8 należy do innego przebiegu.')
        self.entries = index['cases']
        ids = [r['case_id'] for r in self.entries]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError('Pusty lub niejednoznaczny indeks Q8.')
        native = cases(report)
        self.rows = {}
        for entry in self.entries:
            rows = [r for r in native if r['pair'] == entry['pair'] and r['scene_sha256'] == entry['scene_sha256'] and r['plate_id'] == entry['plate_id'] and r.get('prediction_index') == entry.get('prediction_index')]
            if len(rows) != 1:
                raise ValueError('Brak dokładnego rekordu Q8: ' + entry['case_id'])
            row = rows[0]
            if 'prediction' in entry and entry['prediction'] != row.get('prediction'):
                raise ValueError('Predykcja różni się od indeksu Q8.')
            if 'gt' in entry and entry['gt'] != (row.get('scoring') or {}).get('ground_truth'):
                raise ValueError('GT różni się od indeksu Q8.')
            self.rows[entry['case_id']] = row
        bound = dict(index_sha256=self.index_sha256, records=self.rows, protocol=report.get('protocol'))
        self.binding = hashlib.sha256(json.dumps(bound, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()
        # Presentation only: keep the original records and database binding byte-compatible.
        self.display_rows={cid:dict(row,_gt_text_source=q8_gt_text_source(report,row)) for cid,row in self.rows.items()}
        directory = Path(output_dir).resolve()
        protected = [Path(report['run_dir']).resolve(), self.index_path.parent]
        protected += [Path(x).resolve() for x in report.get('protocol', {}).get('protected_roots', [])]
        if any(directory.is_relative_to(x) for x in protected):
            raise ValueError('Oceny Q8 wymagają osobnego katalogu, poza historycznymi danymi.')
        self.readonly=readonly
        if not readonly:directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / 'q8_review.sqlite3'
        if readonly:
            self.snapshot()
            return
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS answers (case_id TEXT PRIMARY KEY, readability TEXT NOT NULL, cause TEXT NOT NULL, revision INTEGER NOT NULL UNIQUE)')
            db.execute('CREATE TABLE IF NOT EXISTS events (revision INTEGER PRIMARY KEY AUTOINCREMENT, operation TEXT NOT NULL, case_id TEXT NOT NULL, readability TEXT, cause TEXT)')
            meta = dict(db.execute('SELECT key,value FROM metadata'))
            expected = {'schema': 'alpr.q8.simple_review.v1', 'binding': self.binding}
            if meta and meta != expected:
                raise ValueError('Zapis ocen jest powiązany z inną wersją źródeł Q8.')
            if not meta:db.executemany('INSERT INTO metadata VALUES (?,?)', expected.items())
        self.snapshot()

    def _connect(self):
        import sqlite3
        return sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True,timeout=3) if self.readonly else sqlite3.connect(self.path, timeout=3)

    def _verify(self, db):
        if file_sha(self.index_path) != self.index_sha256:
            raise ValueError('Indeks Q8 zmienił się; oceny nie zostały zapisane.')
        metadata=dict(db.execute('SELECT key,value FROM metadata'))
        if metadata.get('binding') != self.binding or metadata.get('schema')!='alpr.q8.simple_review.v1':
            raise ValueError('Zmieniono powiązanie źródeł Q8.')

    def snapshot(self):
        if self.readonly and not self.path.exists():
            if file_sha(self.index_path)!=self.index_sha256:raise ValueError('Indeks Q8 zmienił się.')
            return dict(revision=0,answers={},order=[],database_present=False)
        with self._connect() as db:
            db.execute('BEGIN')
            self._verify(db)
            rows = db.execute('SELECT case_id,readability,cause,revision FROM answers ORDER BY revision').fetchall()
            revision = db.execute('SELECT COALESCE(MAX(revision),0) FROM events').fetchone()[0]
        answers = {cid: dict(readability=r, cause=c, revision=rev) for cid,r,c,rev in rows}
        if any(cid not in self.rows or v['readability'] not in Q8_READABILITY or v['cause'] not in {*Q8_CAUSES,*Q8_CAUSE_NA} for cid,v in answers.items()):
            raise ValueError('Niespójny zapis ręcznych ocen Q8.')
        for cid,value in answers.items():
            if value['cause']=='NOT_APPLICABLE' and q8_outcome(self.display_rows[cid])!='CORRECT':raise ValueError('Nieprawidłowa kwalifikacja NOT_APPLICABLE.')
            if value['cause']=='NOT_EVALUABLE' and q8_outcome(self.display_rows[cid]) not in {'UNREADABLE_GT','UNKNOWN_EVIDENCE'}:raise ValueError('Nieprawidłowa kwalifikacja NOT_EVALUABLE.')
        return dict(revision=revision, answers=answers, order=[r[0] for r in rows],database_present=True)

    def rate(self, case_id, readability, cause=None, *, revision):
        if self.readonly:raise PermissionError('Odczyt ocen Q8 nie pozwala na zapis.')
        if case_id not in self.rows or readability not in Q8_READABILITY:raise ValueError('Wybierz czytelność tablicy.')
        if q8_needs_cause(self.display_rows[case_id]):
            if cause not in Q8_CAUSES:raise ValueError('Wybierz prawdopodobną przyczynę; program jej nie przypisuje.')
        else:
            if cause is not None:raise ValueError('Dla tego przypadku zapisujemy tylko czytelność.')
            cause='NOT_APPLICABLE' if q8_outcome(self.display_rows[case_id])=='CORRECT' else 'NOT_EVALUABLE'
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE');self._verify(db)
            current = db.execute('SELECT COALESCE(MAX(revision),0) FROM events').fetchone()[0]
            if current != revision:raise ValueError('Oceny zmieniły się w innym oknie. Otwórz Q8 ponownie.')
            if db.execute('SELECT 1 FROM answers WHERE case_id=?', (case_id,)).fetchone():
                raise ValueError('Przypadek jest już oceniony. Cofnij ostatnią ocenę, aby ją zmienić.')
            event = db.execute('INSERT INTO events(operation,case_id,readability,cause) VALUES (?,?,?,?)', ('RATE',case_id,readability,cause))
            db.execute('INSERT INTO answers VALUES (?,?,?,?)', (case_id,readability,cause,event.lastrowid))
        return self.snapshot()

    def undo(self, *, revision):
        if self.readonly:raise PermissionError('Odczyt ocen Q8 nie pozwala na cofanie.')
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE');self._verify(db)
            current = db.execute('SELECT COALESCE(MAX(revision),0) FROM events').fetchone()[0]
            if current != revision:raise ValueError('Oceny zmieniły się w innym oknie. Otwórz Q8 ponownie.')
            last = db.execute('SELECT case_id,readability,cause FROM answers ORDER BY revision DESC LIMIT 1').fetchone()
            if not last:return None
            db.execute('INSERT INTO events(operation,case_id,readability,cause) VALUES (?,?,?,?)', ('UNDO',*last))
            db.execute('DELETE FROM answers WHERE case_id=?', (last[0],))
        return last[0]

    def summary(self):
        state = self.snapshot();answers = state['answers']
        outcomes={key:[cid for cid,row in self.display_rows.items() if q8_outcome(row)==key] for key in Q8_OUTCOMES}
        applicable=[cid for cid in answers if q8_needs_cause(self.display_rows[cid])]
        return dict(total=len(self.entries), rated=len(answers), remaining=len(self.entries)-len(answers),
                    revision=state['revision'],database_present=state['database_present'],outcomes=outcomes,
                    text_denominator=len(outcomes['CORRECT'])+len(outcomes['ERROR']),cause_denominator=len(applicable),
                    legacy_inapplicable_causes=[cid for cid,a in answers.items() if cid not in applicable and a['cause'] in Q8_CAUSES],
                    readability={key:[cid for cid,v in answers.items() if v['readability']==key] for key in Q8_READABILITY},
                    causes={key:[cid for cid in applicable if answers[cid]['cause']==key] for key in Q8_CAUSES},
                    answers=answers, interpretation=Q8_SAMPLE_LIMIT)

    def export_snapshot(self):
        import hashlib
        summary=self.summary()
        payload=dict(schema='alpr.q8.operator_snapshot.v1',index_path=str(self.index_path),index_sha256=self.index_sha256,
                     source_database=str(self.path),binding=self.binding,summary=summary,records=[])
        for entry in self.entries:
            cid=entry['case_id'];row=self.display_rows[cid];answer=summary['answers'].get(cid)
            payload['records'].append(dict(case_id=cid,pair=row['pair'],scene_sha256=row['scene_sha256'],plate_id=row['plate_id'],
                prediction_index=row.get('prediction_index'),gt=(row.get('scoring') or {}).get('ground_truth'),prediction=row.get('prediction'),
                outcome=q8_outcome(row),observed_category=observed_category(row),automatic_scoring=row.get('scoring'),gt_text_source=row['_gt_text_source'],
                assessment=answer,cause_applicable=q8_needs_cause(row),cause_label=q8_cause_label(row,answer) if answer else 'Nie oceniono'))
        payload['logical_sha_scope']='snapshot_without_illustrations'
        payload['logical_sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode('utf-8')).hexdigest()
        return payload


def q8_summary_text(payload):
    s=payload['summary'];out=s['outcomes']
    texts=(f"{len(out['CORRECT'])}/{s['text_denominator']} poprawnych tekstów i {len(out['ERROR'])}/{s['text_denominator']} błędnych lub bez odczytu" if s['text_denominator'] else 'tekst N/A — brak kwalifikowanych GT')
    return (f"Ocena jakościowa: zapisano {s['rated']}/{s['total']} ocen. W tej wybranej próbie scoring wskazuje "+texts+'; '+
            f"FP: {len(out['FP'])}/{s['total']}; nieczytelne GT: {len(out['UNREADABLE_GT'])}/{s['total']}; niekompletne dane: {len(out['UNKNOWN_EVIDENCE'])}/{s['total']}. "
            f"Mianownik ręcznych przyczyn: {s['cause_denominator']} ocenionych błędów/FP. "+Q8_SAMPLE_LIMIT)


def export_q8_review(store,report,verified_mz,stage,*,cancel=None):
    """Export a read-only logical review snapshot and real, source-checked illustrations."""
    from .e2e_case_images import render_case
    from ..training.evidence_audit import _write_csv
    stage=Path(stage);payload=store.export_snapshot();s=payload['summary'];selected=[]
    def take(ids):
        ranked=sorted(ids,key=lambda cid:(cid not in s['answers'],next(i for i,e in enumerate(store.entries) if e['case_id']==cid)))
        cid=next((cid for cid in ranked if cid not in selected),None)
        if cid and len(selected)<6:selected.append(cid)
    for key in Q8_OUTCOMES:take(s['outcomes'][key])
    take([cid for cid,row in store.rows.items() if observed_category(row) in {'MT_NO_DETECTION','MT_UNMATCHED_GT'}])
    for ids in s['causes'].values():take(ids)
    illustrations=[]
    for cid in selected:
        if cancel is not None and cancel.is_set():raise InterruptedError('Eksport anulowany')
        photo,crop,note,proof=render_case(report,store.rows[cid],verified_mz,simple=True)
        name='q8_'+str(next(i for i,e in enumerate(store.entries,1) if e['case_id']==cid)).zfill(2)
        relative='figures/'+name+'_scene.png';photo.save(stage/relative);photo.close()
        crop_relative=None
        if crop is not None:
            crop_relative='figures/'+name+'_crop.png';crop.save(stage/crop_relative);crop.close()
        illustrations.append(dict(case_id=cid,scene=relative,scene_sha256=file_sha(stage/relative),crop=crop_relative,
            crop_sha256=file_sha(stage/crop_relative) if crop_relative else None,crop_caption=note,source_proof=proof))
    payload['illustrations']=illustrations
    (stage/'sources/q8_operator_review.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    _write_csv(stage/'tables/q8_operator_cases.csv',payload['records'])
    stats=[]
    for key,ids in s['outcomes'].items():stats.append(dict(layer='AUTOMATIC_SELECTED_CASES',category=key,count=len(ids),denominator=s['text_denominator'] if key in {'CORRECT','ERROR'} else s['total'],case_ids=ids))
    for key,ids in s['readability'].items():stats.append(dict(layer='OPERATOR_READABILITY',category=key,count=len(ids),denominator=s['rated'],case_ids=ids))
    for key,ids in s['causes'].items():stats.append(dict(layer='OPERATOR_PROBABLE_CAUSE',category=key,count=len(ids),denominator=s['cause_denominator'],case_ids=ids))
    _write_csv(stage/'tables/q8_operator_counts.csv',stats)
    lines=['# Q8 — jakościowa ocena wybranych przykładów','',q8_summary_text(payload),'',
           f"Stan zapisu: rewizja {s['revision']}. Nie zmieniono scoringu EVAL396 ani kwalifikacji GT.",
           '[Snapshot ocen i ich powiązanie ze źródłami](sources/q8_operator_review.json) · [Wszystkie przypadki](tables/q8_operator_cases.csv) · [Liczności i mianowniki](tables/q8_operator_counts.csv).','',
           '| Warstwa | Wynik / wskazanie | Liczba | Mianownik |','|---|---|---:|---:|']
    for row in stats:
        label=(Q8_OUTCOMES if row['layer']=='AUTOMATIC_SELECTED_CASES' else Q8_READABILITY if row['layer']=='OPERATOR_READABILITY' else Q8_CAUSES)[row['category']]
        layer={'AUTOMATIC_SELECTED_CASES':'Scoring — wybrana próba','OPERATOR_READABILITY':'Czytelność — operator','OPERATOR_PROBABLE_CAUSE':'Prawdopodobna przyczyna — operator'}[row['layer']]
        lines.append(f"| {layer} | {label} | {row['count']} | {row['denominator']} |")
    lines += ['', 'Mianownik zero oznacza brak zapisanych ocen w tej grupie; nie jest zerową częstością błędów. Przyczyny nie są wymagane dla poprawnego tekstu ani tekstu poza kwalifikacją. FP opisano osobno od mianownika czytelnych tekstów.']
    if s['legacy_inapplicable_causes']:lines += ['',f"Zachowano {len(s['legacy_inapplicable_causes'])} wcześniejszych wpisów przyczyny dla przypadków, w których przyczyna nie dotyczy błędu tekstu/FP. Nie wliczono ich do rozkładu przyczyn; oryginalne wartości pozostają w snapshotcie."]
    for item in illustrations:
        record=next(r for r in payload['records'] if r['case_id']==item['case_id']);a=record['assessment']
        lines += ['', '## '+item['case_id'], '',f"GT: {record['gt_text_source']['label']} · model: {record['prediction'] or 'brak odczytu'} · {Q8_OUTCOMES[record['outcome']]}", '',
                  ('Czytelność: '+Q8_READABILITY[a['readability']]+' · '+record['cause_label'] if a else 'Brak ręcznej oceny tego przypadku.'), '',
                  item['source_proof']['geometry']['legend'], '',f"![Fotografia {item['case_id']}]({item['scene']})", '',item['crop_caption']]
        if item['crop']:lines += ['',f"![Wycinek {item['case_id']}]({item['crop']})"]
    (stage/'04_Q8_OCENY_OPERATORA.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return payload
