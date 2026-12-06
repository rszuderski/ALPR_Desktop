"""Readable answer tables over the existing graph facts, with row-level citations."""
from __future__ import annotations
from collections import Counter
import re


def value(v):return 'N/A' if v is None else ('tak' if v else 'nie') if isinstance(v,bool) else format(v,'.6g') if isinstance(v,float) else str(v)
def pair_name(v):return v.replace('__',' + ')


def checkpoint_rule_summary(data):
    runs=data['runs'];n=len(runs);matched=sum(r.get('best_is_maximum_within_tolerance') is True and r.get('checkpoint_fitness_consistent') is True for r in runs)
    missing=sorted({r['version'] for r in runs if not r.get('preserved_version_match')})
    stopped=sum(r.get('termination',{}).get('status') in {'DIRECT_EARLY_STOP','COMPLETED_CONFIGURED_EPOCHS'} for r in runs)
    return ('Zachowany kod Ultralytics '+data['library_version']+' wybiera best według mAP50–95 bbox dla Detect, a dla Pose według sumy mAP50–95 bbox i pose. '
            +'Zgodność liczbowa checkpointu i maksimum CSV: '+str(matched)+'/'+str(n)+'. Zakończenia udokumentowane logami: '+str(stopped)+'/'+str(n)+'. '
            +'Historyczne SHA środowisk wykonania pozostają nieustalone. '+('Nie znaleziono lokalnie kodu wersji: '+', '.join(missing)+'.' if missing else 'Zachowano kod wszystkich deklarowanych wersji; nie dowodzi to braku dawnych lokalnych zmian.'))


def present_answers(answers,graph,sources):
    nodes=graph['nodes'];refs=graph['evidence'];idx=graph.get('index',{});audit=sources.get('audit') or {'runs':[],'datasets':{},'comparisons':[]};runs=audit['runs'];labels=idx.get('labels',{})
    def claim(q,text,ids,unit=None,numerator=None,denominator=None):
        ids=list(dict.fromkeys(i for i in ids if i in nodes));evidence=list(dict.fromkeys(e for i in ids for e in nodes[i]['evidence']))
        cid=f"q{q['number']}-claim{len(q['claims'])+1}"
        q['claims'].append(dict(id=cid,text=text,node_ids=ids,evidence=evidence,unit=unit,numerator=numerator,denominator=denominator))
        q['node_ids']=list(dict.fromkeys(q['node_ids']+ids));return cid
    def table(q,title,columns,rows):
        data=[]
        for item in rows:
            cells,ids=item[:2];measure=item[2] if len(item)>2 else {}
            cells=[value(x) for x in cells];ids=list(dict.fromkeys(i for i in ids if i in nodes))
            cid=claim(q,title+': '+'; '.join(a+' = '+b for a,b in zip(columns,cells)),ids,unit=measure.get('unit',title),numerator=measure.get('numerator'),denominator=measure.get('denominator'))
            data.append(dict(cells=cells,node_ids=ids,claim_ids=[cid]))
        if data:q['tables'].append(dict(title=title,columns=columns,rows=data))
    def intro(q,text):
        q['draft']=q['thesis_draft']=text;q['intro_claim_id']=claim(q,text,q['node_ids'])
    machine=sources.get('training_machine')
    for q in answers:q['tables']=[]
    for number,target,unit in [(1,'plate','zdjęcia scen / tablice'),(2,'char','cropy tablic / znaki')]:
        q=answers[number-1];selected=[r for r in runs if r['training_target']==target];keys=list(dict.fromkeys(r['dataset_audit_key'] for r in selected));files=[];annotations=[];scenes=[]
        for key in keys:
            d=audit['datasets'][key];nid=idx['datasets'][key];names=', '.join(labels.get(r['run_id'],r['run_id']) for r in selected if r['dataset_audit_key']==key);parts={(r['split'],r['kind']):r for r in d['summary']}
            for dest,field in [(files,'files'),(annotations,'annotation_rows')]:dest.append(([names]+[parts.get((split,kind),{}).get(field) for split,kind in [('train','original'),('train','synthetic'),('val','original'),('test','original')]], [nid]))
            scene_counts=[parts.get((split,'original'),{}).get('unique_source_scenes') for split in ('train','val','test')]
            inventory=d.get('source_inventory',{}).get('source_scene_hashes')
            scenes.append(([names]+scene_counts+[len(inventory) if inventory is not None else None],[nid]))
        intro(q,('Modele MT uczono na zdjęciach scen, a modele MZ na wycinkach tablic. ' if number==1 else ('Zachowane dostrojenia MZ rozpoczynano od: '+', '.join(sorted({labels.get(r['parent_run_id'],r['parent_run_id']) for r in selected if r.get('parent_run_id')}))+'. ') if any(r.get('parent_run_id') for r in selected) else 'Tabela opisuje zachowane zbiory wycinków MZ. ')+ ('Poniżej rozdzielono oryginały, syntetyki, etykiety i unikalne źródła. Nowy audyt maszyny treningowej uzupełnia pochodzenie; pełna akwizycja i weryfikacja semantyczna pozostają nieustalone.' if machine else 'Poniżej rozdzielono oryginały, syntetyki, etykiety i unikalne źródła. Pełna historia pozyskania oraz ręcznych korekt nie została ustalona w lokalnej kopii; druga maszyna nie była audytowana.'))
        columns=['Modele','Train: oryginały','Train: syntetyki','Walidacja','Test']
        table(q,'Pliki wejściowe — '+unit.split(' / ')[0],columns,files);table(q,'Etykiety — '+unit.split(' / ')[1],columns,annotations)
        table(q,'Unikalne źródłowe sceny według SHA; syntetyki nie są nowymi scenami',['Modele','Train','Walidacja','Test','Razem w zbiorze'],scenes)
        augmentation=[]
        for n in nodes.values():
            if n['id'].startswith('augmentation:') and n['group']==('MT' if number==1 else 'MZ'):
                profile=n['details']['profile'];components=[c.get('label',c.get('id')) for c in profile.get('pipeline',{}).get('components',[]) if c.get('active')]
                augmentation.append(([n['title'],', '.join(components),'Profil globalny i seed; brak pełnego zapisu parametrów dla każdego obrazu'],[n['id']]))
        table(q,'Zapisane przekształcenia — pełne wartości profilu w karcie dowodu',['Wariant','Aktywne przekształcenia','Zakres zapisu'],augmentation)
        variants={n['title'].split()[-1].split('-')[-1]:n for n in nodes.values() if n['id'].startswith('augmentation:') and n['group']==('MT' if number==1 else 'MZ')}
        if 'DAY' in variants and 'NIGHT' in variants:
            parameters=[('night_strength','Siła transformacji nocnej'),('brightness_limit','Limit jasności'),('contrast_limit','Limit kontrastu'),('noise_strength','Siła szumu'),('blur_strength','Siła rozmycia'),('traffic_headlight_strength','Siła reflektora')]
            setting_rows=[([name,variants['DAY']['details']['profile'].get('profile',{}).get(key),variants['NIGHT']['details']['profile'].get('profile',{}).get(key)],[variants['DAY']['id'],variants['NIGHT']['id']]) for key,name in parameters]
            setting_rows.append((['Seed',variants['DAY']['details']['profile'].get('randomness',{}).get('seed'),variants['NIGHT']['details']['profile'].get('randomness',{}).get('seed')],[variants['DAY']['id'],variants['NIGHT']['id']]))
            table(q,'Wybrane ustawienia profilu; to nie pomiar warunków zdjęcia ani zapis losowania dla każdego obrazu',['Ustawienie','DAY','NIGHT'],setting_rows)
        gt=[]
        for n in nodes.values():
            if n['id'].startswith('gt_inspection:') and n['group']==('MT' if number==1 else 'MZ'):
                d=n['details'];m=d['metadata_markers'];den=d.get('metadata_items');label=next((nodes[e['target']]['title'] for e in graph['relations'] if e['source'] in [x['source'] for x in graph['relations'] if x['target']==n['id'] and x['relation']=='input_of'] and e['target'].startswith('dataset:')),n['title'])
                gt.append(([label,'Model / asysta GT',f"Znacznik gt_assist_confirmed: {m.get('gt_assist_confirmed',0)}/{den}" if den is not None else 'Brak bezpośredniego zapisu','Znacznik nie odtwarza wywołań modelu ani listy poprawek'],[n['id']]))
                gt.append(([label,'Program','Automatyczna kontrola SHA, etykiet, liczności i podziałów','Kontrola pliku nie jest ręczną oceną poprawności'],[n['id']]))
                gt.append(([label,'Operator',f"Znacznik manual_review: {m.get('manual_review',0)}/{den}" if den is not None else 'Brak rejestru czynności','Pełna kolejność korekt i zatwierdzenie każdego obiektu: nieustalone'],[n['id']]))
        grouped={}
        for cells,ids in gt:
            signature=tuple(cells[1:])
            if signature not in grouped:grouped[signature]=([cells[0]]+cells[1:],list(ids))
            else:
                grouped[signature][0][0]+=', '+cells[0];grouped[signature][1].extend(ids)
        gt=list(grouped.values())
        table(q,'Przygotowanie GT — trzy odrębne role; metadanych kopii zbiorów nie sumujemy',['Zbiór','Rola','Zachowany dowód','Granica wniosku'],gt)
    q=answers[2];cohort=sources.get('cohorts');rows=[]
    if cohort:
        populations={p['name']:p for p in cohort['populations']};aliases={name:('EVAL396' if 'included_scenes' in name else 'MT500' if 'track_manifest' in name else 'FINAL176' if 'material.json' in name else name) for name in populations}
        for r in cohort['overlaps']:
            if populations[r['left']].get('proof') and populations[r['right']].get('proof'):rows.append(([aliases[r['left']]+' ↔ '+aliases[r['right']],r['exact_source_overlap'],'Identyczne źródłowe SHA'],['audit:independence']))
        train={r['sha256'] for p in populations.values() if not p.get('proof') for r in p['records']};ev=next((p for p in populations.values() if 'included_scenes' in p['name']),None)
        if ev:rows.append((['EVAL396 ↔ zachowane źródła treningów',len(train & {r['sha256'] for r in ev['records']}),f"Zakres: {len(train)} różnych źródłowych SHA treningów"],['audit:independence']))
        cross={r['sha256'] for d in cohort['datasets'].values() for r in d['cross_split']};rows.append((['Konflikty między splitami treningów',len(cross),'Ta sama grupa SHA w kilku splitach; wariantów nie sumujemy'],['audit:independence']))
    intro(q,'Nie można uznać pełnej niezależności danych za dowiedzioną. Znamy konkretne przecięcia i konflikty; brak identycznego SHA nie wyklucza podobnych ujęć ani nieznanych danych wcześniejszego uczenia.')
    table(q,'Znany zakres rozłączności',['Porównanie','Liczba wspólnych SHA','Znaczenie / zakres'],rows)
    q=answers[3];rows=[]
    for r in runs:
        a=sources.get('architectures',{}).get(r['run_id'],{});line=a.get('summary_line') or '';params=re.search(r'([\d,]+) parameters',line);contract=audit['datasets'][r['dataset_audit_key']]['annotation_contract']
        rows.append(([labels.get(r['run_id'],r['run_id']),a.get('declared_initial_architecture'),'narożniki tablic (Pose)' if r['training_target']=='plate' else 'znaki (Detect)',params.group(1).replace(',',' ') if params else None,contract.get('nc'),labels.get(r.get('parent_run_id'),'wagi początkowe'),r['best'].get('version')],[idx['models'][r['run_id']]]))
    intro(q,'Nazwy DAY/NIGHT oznaczają wariant dostrojenia, a nie inną skalę sieci. Powiązania rodzic–potomek opierają się na zgodności wag po SHA. Identyfikatory runów, dokładne pliki i sumy pozostają w kartach dowodowych.')
    table(q,'Modele i genealogia',['Model','Architektura','Zadanie','Parametry sieci','Klasy','Punkt startowy','Wersja w checkpoint'],rows)
    q=answers[4];params=[];progress=[]
    for r in runs:
        ids=[idx['runs'][r['run_id']]];name=labels.get(r['run_id'],r['run_id']);req=r['requested'];eff=r['effective']
        params.append(([name,req.get('optimizer'),eff.get('optimizer'),req.get('lr0'),eff.get('lr0'),req.get('batch'),req.get('imgsz')],ids))
        end=sources.get('architectures',{}).get(r['run_id'],{}).get('termination',{})
        end_text='EarlyStopping — bez poprawy; dokładny komunikat w logu' if end.get('status')=='DIRECT_EARLY_STOP' else 'Log potwierdza wykonanie limitu epok' if end.get('status')=='COMPLETED_CONFIGURED_EPOCHS' else 'Przyczyna zakończenia nieustalona'
        progress.append(([name,req.get('epochs'),r['epochs_executed'],r['best'].get('best_epoch'),req.get('patience'),str(r['historical_best_epoch'])+' → '+str(r['best'].get('best_epoch')) if r['best_epoch_conflict'] else 'Brak konfliktu',end_text],ids))
    intro(q,'Odtworzono parametry, rzeczywiste krzywe i epoki checkpointów. Epokę best ustalono przez zgodność metryk zachowanych wag z CSV. Komunikaty zakończenia odczytano osobno z logów. Rekonstrukcja epoki nie jest bezpośrednim dowodem całej historycznej reguły wyboru wag.')
    table(q,'Parametry: ustawienie żądane a wykonanie odczytane z logu',['Model','Optimizer zadany','Optimizer z logu','LR zadany','LR z logu','Batch (args)','Obraz (args)'],params)
    table(q,'Plan i zachowany przebieg',['Model','Epoki planowane','Epoki wykonane','Epoka best','Patience (args)','Stary snapshot best','Zakończenie'],progress)
    q['checks']['historical_termination']=bool(runs) and all(sources.get('architectures',{}).get(r['run_id'],{}).get('termination',{}).get('status') in {'DIRECT_EARLY_STOP','COMPLETED_CONFIGURED_EPOCHS'} for r in runs)
    q['checks']['complete_historical_selection_and_stop_rule']=q['checks']['historical_termination'] and all(r.get('selection_rule_evidence',{}).get('status')=='VERIFIED' for r in runs)
    if not q['checks']['complete_historical_selection_and_stop_rule']:
        q['status']='PARTIAL';q['status_label']='Częściowe';q['gaps'].append('Dokładna historyczna reguła wyboru wag best nie jest odrębnie potwierdzona dla wszystkich wersji biblioteki. Rekonstrukcja epoki nie zastępuje tego dowodu.')
    q=answers[5];by_parameter={};group_ids={}
    names={'amp':'Mieszana precyzja (AMP)','batch':'Liczba obrazów w partii','dataset_split_sha':'Podział danych (SHA)','effective_lr0':'LR odczytany z logu','effective_optimizer':'Optimizer z logu','epochs_executed':'Wykonane epoki','fliplr':'Odbicie poziome','hsv_h':'Zmiana odcienia','hsv_s':'Zmiana nasycenia','hsv_v':'Zmiana jasności','imgsz':'Rozmiar obrazu','input_checkpoint_sha':'Wagi początkowe (SHA)','mosaic':'Mozaika','scale':'Skalowanie','seed':'Seed losowania','translate':'Przesunięcie'}
    for role in ('MT','MZ'):
        pair=[r for r in runs if labels.get(r['run_id']) in {role+'-n',role+'-s'}];group_ids[role]=[idx['runs'][r['run_id']] for r in pair];run_ids={r['run_id'] for r in pair}
        nr=next((r['run_id'] for r in pair if labels.get(r['run_id'])==role+'-n'),None)
        for r in audit.get('comparisons',[]):
            if len(run_ids)==2 and {r['left_run'],r['right_run']}==run_ids:
                state={'SAME':'Zgodne','DIFFERENT':'Różne','UNKNOWN':'Nieustalone'}.get(r['comparison'],r['comparison'])
                if 'sha' not in r['parameter']:
                    n,s=(r.get('left'),r.get('right')) if r['left_run']==nr else (r.get('right'),r.get('left'))
                    state+=': '+value(n) if r['comparison']=='SAME' else ': n='+value(n)+', s='+value(s)
                by_parameter.setdefault(r['parameter'],{})[role]=state
    intro(q,'Porównanie nie izoluje wyłącznie rozmiaru sieci. Różne są wagi początkowe, a w MZ także liczba wykonanych epok. Tabela obejmuje zachowane ustawienia; pełne SHA znajdują się w dowodach.')
    table(q,'Zgodność zachowanych warunków',['Cecha','MT-n / MT-s','MZ-n / MZ-s'],[([names.get(key,key),data.get('MT'),data.get('MZ')],group_ids.get('MT',[])+group_ids.get('MZ',[])) for key,data in by_parameter.items()])
    q=answers[6];package=sources.get('package');rows=[]
    if package:
        c=package['counts'];ch=package['characteristics'];rows.append((['EVAL396',c['images'],c['plates'],c['ocr_eligible'],c['unreadable'],', '.join(k+': '+str(v) for k,v in ch['domains'].items())],['package:eval396']))
    if cohort:
        for p in cohort['populations']:
            if p.get('proof') and 'track_manifest' in p['name']:
                ids=[i for i,n in nodes.items() if i.startswith('cohort:') and any(refs[e]['source_path']==p['proof']['source_path'] for e in n['evidence'])];rows.append((['MT500',len(p['records']),None,None,None,'Szczegółowe pochodzenie: niepełny zapis'],ids))
    f6=sources.get('f6');f6ids=[i for i,n in nodes.items() if n['group']=='F6'];fref=(f6 or {}).get('report',{}).get('reference_preflight',{})
    if f6:rows.append((['FINAL176 (historyczny)',len(f6['report']['rows']),sum(r['gt_plate_count'] for r in f6['report']['rows']) if all(r.get('gt_plate_count') is not None for r in f6['report']['rows']) else None,fref.get('full_text'),fref.get('unreadable'),str(fref.get('negative_images'))+' scen bez tablic'],f6ids))
    intro(q,'Opisano zachowane kohorty i mierzalne rozmiary tablic. Ich liczność nie dowodzi reprezentatywności. Pełna historia pozyskania, doboru oraz ręcznej oceny trudności nadal wymaga uzupełnienia.')
    table(q,'Kohorty i zakres GT',['Kohorta','Sceny','Tablice GT','Pełne teksty','Nieczytelne GT','Dodatkowy opis'],rows)
    if package:table(q,'Wysokość tablic EVAL396 w pikselach źródłowego zdjęcia',['Przedział','Tablice','Mianownik'],[([k,v,package['counts']['plates']],['package:eval396'],dict(unit='GT plate',numerator=v,denominator=package['counts']['plates'])) for k,v in package['characteristics']['bbox_height_histogram'].items()])
    q=answers[7];campaign=sources.get('campaign');paired=sources.get('paired');summaries=[]
    if campaign:
        from ..ranking.e2e_case_evidence import error_breakdown
        summaries=error_breakdown(campaign,paired)
        summaries.sort(key=lambda s:0 if '-DAY' in s['pair'] else 1 if '-NIGHT' in s['pair'] else 2)
    aggregate=[];errors=[];characters=[];matrix=[];outside=[]
    for s in summaries:
        pid=s['pair'];result=idx['pairs'][pid];pairids=[result,'paired:gt_crop_e2e'];mat=[r for r in (paired or {}).get('matrix',[]) if r['pair']==pid];gt=sum(r['plates'] for r in mat if r['gt_crop_correct']) if mat else None
        aggregate.append(([pair_name(pid),f"{s['correct']}/{s['readable']}",f"{s['failures']}/{s['readable']}",f"{value(gt)}/{s['readable']}",f"{s['cer']:.2%}" if s['cer'] is not None else None],pairids))
        for c in s['categories']:
            nid=idx.get('categories',{}).get(pid,{}).get(c['category']);ids=[nid] if nid else [result]
            if c['category'] not in {'CORRECT','UNREADABLE_GT','FP'}:errors.append(([pair_name(pid),c['label'],c['count'],f"{c['count']}/{c['error_denominator']}" if c['error_denominator'] is not None else 'Nie dotyczy',f"{c['count']}/{c['denominator']}"],ids,dict(unit=c['unit'],numerator=c['count'],denominator=c['denominator'])))
            if c['category'] in {'UNREADABLE_GT','FP'}:outside.append(([pair_name(pid),c['label'],c['count'],str(c['denominator'])+' wszystkich GT' if c['category']=='UNREADABLE_GT' else str(c['scenes'])+' scen; jednostka: detekcja'],ids))
        ops=s['operations'];characters.append(([pair_name(pid),ops.get('incorrect') if ops else None,ops.get('missing') if ops else None,ops.get('extra') if ops else None,f"{value(s['edit_operations'])}/{value(s['reference_characters'])}",s['ambiguous_alignments']],pairids,dict(unit='character edit operation per GT character',numerator=s['edit_operations'],denominator=s['reference_characters'])))
        if mat:
            lookup={(r['gt_crop_correct'],r['e2e_correct']):r['plates'] for r in mat}
            matrix.append(([pair_name(pid),lookup.get((True,True),0),lookup.get((True,False),0),lookup.get((False,True),0),lookup.get((False,False),0),s['readable']],pairids))
    intro(q,'Exact Match sprawdza zgodność całego numeru z zamrożonym GT. Poniższy podział pokazuje, na którym etapie zapisano niepowodzenie, ale sam nie dowodzi jego przyczyny. Kategorię można otworzyć w grafie i przejść do jej rzeczywistych rekordów oraz plansz.')
    q['gaps'].append('Nie wykonywano nowej ręcznej kwalifikacji GT. Niezgodność predykcji z referencją sama nie rozstrzyga, czy przyczyna leży wyłącznie po stronie modelu.')
    table(q,'Wynik całego potoku i wynik na referencyjnym cropie',['Para','Poprawne / czytelne GT','Błędne / czytelne GT','Poprawne z cropa GT','Micro-CER'],aggregate)
    table(q,'Obserwowane niepowodzenia — kategorie rozłączne wśród czytelnych GT',['Para','Zaobserwowany wynik','Liczba','Wśród błędów','Wśród czytelnych GT'],errors)
    table(q,'Różnice znaków; operacje z zapisanego wyrównania, nie diagnoza przyczyny',['Para','Zamiany','Pominięcia','Dopisania','Operacje / znaki GT','Niejednoznaczne wyrównania tablic'],characters)
    table(q,'Te same tablice: crop GT a cały potok',['Para','Dobrze w obu','Dobrze tylko z GT-cropa','Dobrze tylko w E2E','Błędnie w obu','Czytelne GT'],matrix)
    table(q,'Poza mianownikiem poprawności tekstu',['Para','Rodzaj','Liczba','Populacja / jednostka'],outside)
    q=answers[8];examples=[n['details'] for i,n in nodes.items() if i.startswith('case:')];rows=[]
    from ..ranking.e2e_case_evidence import CATEGORY_LABELS
    targets=[p['id'] for p in (campaign or {}).get('protocol',{}).get('pairs',[]) if p['mt'].endswith(('-DAY','-NIGHT'))]
    coverage=bool(targets) and all(any(e['pair']==pid and e.get('category')=='CORRECT' for e in examples) and any(e['pair']==pid and e.get('category') not in {'CORRECT','FP','UNREADABLE_GT','UNKNOWN_EVIDENCE',None} for e in examples) and {'DAY','NIGHT'}.issubset({e.get('domain') for e in examples if e['pair']==pid}) for pid in targets)
    q['checks']['day_night_examples_coverage']=coverage
    if not coverage:
        q['status']='PARTIAL';q['status_label']='Częściowe';q['gaps'].append('Nie potwierdzono przekrojowych poprawnych i błędnych przykładów dla obu par DAY/NIGHT i obu domen.')
    for pid in dict.fromkeys(e['pair'] for e in examples):
        values=[e for e in examples if e['pair']==pid];ids=[i for i,n in nodes.items() if i.startswith('case:') and n['details']['pair']==pid];domains=Counter(e.get('domain','UNKNOWN') for e in values);categories=Counter(CATEGORY_LABELS.get(e.get('category'),e.get('category') or 'Nieustalona kategoria') for e in values)
        rows.append(([pair_name(pid),len(values),len({e['scene_sha256'] for e in values}),', '.join(k+': '+str(v) for k,v in domains.items()),', '.join(k+': '+str(v) for k,v in categories.items())],ids))
    intro(q,('Katalog zawiera zachowane plansze oraz nowe przykłady DAY/NIGHT dobrane z istniejących wyników według jawnych kategorii. ' if sources.get('supplement_provenance') else 'Tabela opisuje pokrycie zachowanego katalogu przykładów. ')+ 'Jest to materiał ilustracyjny, a nie losowa próba do estymacji skuteczności.')
    table(q,'Pokrycie katalogu — liczba plansz nie jest mianownikiem metryk',['Para','Plansze','Różne sceny','Domeny','Obserwacje'],rows)
    q=answers[9];counts=(f6 or {}).get('first_counts',{});total=len(f6['report']['rows']) if f6 else None
    intro(q,'Historyczny F6 jest niepełny. MEASURED oznacza możliwość oceny pierwszej próby, a nie poprawny odczyt. Brakujące dowody pozostają N/A; kompletna odpowiedź wymaga odrębnego nowego badania.')
    table(q,'Pokrycie historycznego F6 — bez wykonywania nowego testu',['Stan dowodu','Ekspozycje','Mianownik','Znaczenie'],[([label,counts.get(code),total,meaning],f6ids) for code,label,meaning in [('MEASURED','Ocenialna pierwsza próba','Może zawierać poprawne i błędne odczyty'),('SYSTEM_FAILURE','Ocenialny błąd systemu','Udokumentowane niepowodzenie'),('N/A','Brak wystarczającego dowodu','Nie jest zerem ani błędem modelu')]])
    q=answers[10];intro(q,'Nie ma pełnego przyjętego pomiaru tego, jaki końcowy tekst użytkownik zobaczył i po jakim czasie. Zapisy pierwszego OCR, aktualizacji konsensusu i testy hosta nie mogą go zastąpić.')
    table(q,'Wynik użytkownika — stan odpowiedzi',['Wymaganie','Obecny dowód','Wniosek'],[([a,b,'Wymagany nowy pomiar'],f6ids) for a,b in [('Końcowy tekst na ekranie','N/A — brak pełnego przyjętego śladu renderu'),('Czas do końcowego odczytu','N/A — brak powiązanego pomiaru dla całej populacji'),('Skuteczność na negatywach i wszystkich tablicach','N/A — stary FIRST nie zamyka pokrycia')]])
    q=answers[11];handoff=(sources.get('closure') or {}).get('q12');rows=[]
    if handoff:
        intro(q,'EVAL396 ma integralną przenośną dystrybucję Windows do przekazania promotorowi. Autor zadeklarował uruchomienie przeglądarki na swoim komputerze. Kontrola oryginalnej paczki jest niezależna od tej deklaracji; osobny test Windows 11 nie jest warunkiem punktu 12.')
        rows += [(['Oryginalna paczka',handoff['archive_sha256'],'CRC i wewnętrzny manifest: '+handoff['inner_manifest']],['closure:q12']),
                 (['Uruchomienie u autora','AUTHOR_REPORTED','Nie podano SHA dokładnie uruchomionej kopii'],['closure:q12']),
                 (['Przekazanie promotorowi',handoff['supervisor_received'],'Gotowy plik do przekazania; odbioru jeszcze nie zapisano'],['closure:q12'])]
    else:intro(q,'Referencyjny EVAL396 można otworzyć w Desktopie. Brakuje zarejestrowanego dowodu integralnej dystrybucji i uruchomienia przeglądarki; nie zastąpiono go domysłem.')
    if package:
        c=package['counts'];rows.append((['Pakiet referencyjny',f"{c['images']} scen; {c['plates']} tablic; {c['characters']} znaków",'Lokalny odczyt zweryfikowany'],['package:eval396']))
    identity=sources.get('archive_identity')
    if identity:
        for ar in identity['archives']:rows.append(([ar['label']+' — tożsamość ZIP',ar['explanation'],'Starych sum nie zmieniano'],['archive:identity']))
    table(q,'Udostępnienie danych i dystrybucji',['Element','Potwierdzony stan','Granica kompletności'],rows)
    closure=sources.get('closure')
    if closure:
        q=answers[4];data=closure['q5']
        intro(q,checkpoint_rule_summary(data))
        table(q,'Reguła best: dowód biblioteki a odtworzenie liczb',['Model','Wersja checkpointu','Zachowany kod tej wersji','Best / maksimum CSV','Granica dowodu'],[
            ([r['model'],r['version'],'tak — zgodny z kołem instalacyjnym' if r['preserved_version_match'] else 'nie znaleziono lokalnie',str(r['best_epoch'])+' / '+','.join(map(str,r['max_epochs_with_rounding_tolerance'])),'Historyczne SHA kodu wykonania: UNKNOWN'],['closure:q5',idx['runs'][r['run_id']]]) for r in data['runs']])
        q['gaps'].append('Zachowany kod '+data['library_version']+' zapisuje best także przy remisie. Zgodność liczbowa nie poświadcza historycznych SHA środowisk wykonania; zakres dostępnych wersji podano w tabeli.')
        q=answers[2];data=closure['q3']
        intro(q,'Exact SHA nie wykazuje wspólnych źródeł EVAL396 ze znanym rodowodem treningów. Kontrola podobieństwa objęła '+str(data['unique_known_sources']-len(data['missing']))+'/'+str(data['unique_known_sources'])+' różnych źródeł i wskazała '+str(data['candidates'])+' par do oględzin. Nie jest to dowód niezależnego holdoutu: pozostają kandydaci podobieństwa, braki obrazów i nieznany upstream.')
        table(q,'Rozszerzony audyt obrazów — pokrycie',['Populacja','Znane źródła SHA','Sprawdzone obrazy','Brak lokalnego obrazu'],[([r['population'],r['known'],r['image_bytes_verified'],r['missing']],['closure:q3']) for r in data['coverage']])
        table(q,'Podobieństwo jest wskazówką do oględzin',['Próg dHash / 64','Pary kandydatów','Potwierdzone duplikaty'],[([t,n,'N/A — nie oceniono ręcznie'],['closure:q3']) for t,n in data['candidate_counts_at_threshold'].items()])
        table(q,'Rodowód i granica holdoutu',['Zakres','Wynik','Ograniczenie'],[
            (['EVAL396 ↔ wszystkie znane źródła treningów',str(data['eval_training_exact'])+' wspólnych SHA; '+str(data['eval_training_candidates'])+' kandydatów podobieństwa','Brak dokładnego SHA nie wyklucza rodzin podobnych ujęć'],['closure:q3']),
            (['Osiem treningów i rodzice checkpointów','Powiązane istniejącymi SHA wag i inwentarzami scen','Korpus pretrainingu zewnętrznego: nieustalony'],['closure:q3'])])
        table(q,'Kohorty a splity znanego rodowodu — liczby źródeł, nie cropów',['Kohorta / zbiór','Train','Val','Test','Wspólne SHA'],[([r['cohort']+' / '+r['dataset'],r['train'],r['val'],r['test'],r['unique_overlap']],['closure:q3']) for r in data.get('cohort_dataset_splits',[]) if r['unique_overlap']])
        if data.get('mt500_interpretation'):q['gaps'].append('Przecięcia MT500 z MT dotyczą splitu test. Starsza deklaracja niezależności MT500 dotyczy train/val ocenianych wtedy MT; nie obejmuje późniejszych treningów MZ, które wykorzystały część tych źródeł.')
        q=answers[7];review=closure['q8']['cases']
        table(q,'Przypadki do prostej oceny Q8 — jeden wiersz na inną fotografię',['Przypadek','Domena / para','Obserwowany etap','Wysokość GT / tablice sceny','Ocena przyczyny'],[
            ([r['case_id'],r['domain']+' / '+pair_name(r['pair']),r['observed_category'],(value(round(r['bbox_height_px'],1)) if r['bbox_height_px'] is not None else 'N/A')+' px / '+str(r['scene_plate_count']),'Osobna ocena w przeglądarce Q8'],['review:'+r['case_id']]) for r in review])
        q['gaps'].append('Indeks obejmuje '+str(len(review))+' różnych scen. Czytelność i prawdopodobna przyczyna są oceniane dwoma wyborami w Q8, bez podpisu. Rozmiar bbox jest tylko mierzalną wskazówką.')
        q=answers[6];policy=closure['q3']['mt500_policy'];sel=policy['selection'];att=policy['attestations']
        table(q,'MT500 — odnalezione zapisy doboru i kontroli',['Czynność','Zachowany zapis','Granica'],[
            (['Dobór próby',str(sel['selected_count'])+' z '+str(sel['candidate_count_before'])+'; '+sel['method'],'criteria_note jest pusty; brak szczegółowych kryteriów'],['closure:q3']),
            (['Ręczna kontrola GT','Deklaracja zatwierdzenia: '+str(att.get('manual_gt_attested_at')),'Deklaracja kompletności nie jest dziennikiem wszystkich zmian'],['closure:q3']),
            (['Niezależne pozyskanie','Deklaracja: '+str(att.get('independent_acquisition_attested_at')),'Nie zastępuje audytu rodzin ujęć i korpusu upstream'],['closure:q3'])])
        for number in (1,2,7):
            q=answers[number-1]
            q['gaps'].append('Nowy audyt drugiej maszyny omówiono jako osobną warstwę. Dawna lista poszukiwanych dowodów zachowuje stan przed jego dołączeniem.' if machine else 'Braki dotyczą dowodów odczytanych na tej maszynie. Lista do osobnego audytu drugiej maszyny znajduje się w dokumencie 05; nie stwierdzono nieistnienia tych danych w ogóle.')
            if closure.get('second_machine'):table(q,('Historyczna lista braków przed otrzymaniem nowego audytu' if machine else 'Dowody do odszukania na drugiej maszynie'),['ID','Potrzebny dowód','Stan lokalny'],[([r['id'],r['evidence'],r['local_state']],['closure:second_machine']) for r in closure['second_machine']['items'] if number in r['questions']])
    if machine:
        comp=machine['comparison'];prov=machine['provenance'];mt=prov['mt'];mz=prov['mz'];mt_total=next(r for r in mt['counts'] if r['split']=='ALL');mz_total=next(r for r in mz['counts'] if r['split']=='ALL')
        q=answers[0]
        intro(q,'Udokumentowano drogę bazowego MT od najwcześniejszej zachowanej puli SAMPLE_10K przez staging i zatwierdzenia do zbioru '+str(mt_total['images'])+' obrazów z '+str(mt_total['annotation_rows'])+' etykietami tablic. Lokalne obrazy i etykiety są bajtowo zgodne z inwentarzem maszyny treningowej. To nie ustala akwizycji sprzed puli ani nie zastępuje brakującego pierwotnego XML eksportu.')
        table(q,'Pochodzenie MT — co wnosi audyt drugiej maszyny',['Etap','Zapisany fakt','Granica dowodu'],[
            (['Pula i import',str(mt['ingest_actual_entries'])+' pozycji manifestu ingest; tryb manifest_only','To zakres puli, nie liczba przykładów treningowych'],['machine:mt']),
            (['Autoanotacje','Zapis wcześniejszego modelu '+str(prov['annotation_models']['mt_annotation_model']['path']).replace('\\','/').split('/')[-1],'Model do etykietowania nie jest rodzicem wag MT-n/s'],['machine:mt']),
            (['Zatwierdzenia',str(mt['approved_entries'])+' wpisów; manual='+str(mt['approved_origins'].get('manual')),'Nie oznacza wykonania każdej etykiety ręcznie od początku'],['machine:mt']),
            (['Staging',str(prov['version_checks']['mt_selected_staging_matches'])+' zgodnych powiązań SHA w zapisie strukturalnym','Nie podwyższono do '+str(mt_total['images'])+' na podstawie skrótowego opisu raportu'],['machine:mt','machine:archive']),
            (['Eksport XML','Pierwotny XML: nieobecny w zadeklarowanym zakresie','Późniejszy char_effective_source nie zastępuje tego ogniwa'],['machine:mt'])])
        q=answers[1];pc=mz['provenance_counts'];az=mz['az_reuse_summary'];recovery=prov['recovery_matched_local_files']
        intro(q,'Dla bazowych MZ potwierdzono '+str(mz_total['images'])+' rekordów cropów i '+str(mz_total['annotation_rows'])+' etykiet znaków z '+str(mz_total['unique_source_sha'])+' scen. GOLD oraz frozen są wersjami tej samej populacji. Nowy audyt pozwolił odnaleźć i sprawdzić SHA wcześniejszych brakujących źródeł również na tej maszynie. Zapisane etapy ręczne i wspomagane nie są nową oceną poprawności znaków.')
        table(q,'Etapy MZ — liczników wersji i ponownego użycia nie sumujemy',['Etap','Liczba / zapis','Znaczenie'],[
            (['GOLD → frozen',str(comp['gold_records'])+' → '+str(comp['frozen_records'])+'; te same SHA cropów','Dwie wersje tej samej populacji'],['machine:mz']),
            (['Metadane ręczne',pc.get('manual'),'Znacznik manual; nie pełny dziennik każdej korekty'],['machine:mz']),
            (['Asysta GT',pc.get('gt_assist_confirmed'),'Ścieżka wspomagana modelem, potwierdzona metadanymi'],['machine:mz']),
            (['Legacy bez pełnej ścieżki',pc.get('legacy_untracked'),'Luka pochodzenia anotacji mimo znanej tożsamości sceny'],['machine:mz']),
            (['Ponowne użycie AZ',str(az['reused_items'])+'; między projektami '+str(az['cross_project_import_items']),'Podzbiór istniejących cropów; lokalne zatwierdzenia zapisane w metadanych'],['machine:mz']),
            (['Odzyskane ścieżki',str(len(recovery))+' rekordów / '+str(len({r['source_sha256'] for r in recovery}))+' scen z lokalnym SHA','Zamknięto '+str(len(prov['previous_local_missing_now_locally_verified']))+' wcześniejszych lokalnych braków źródła'],['machine:recovery'])])
        table(q,'Zamrożony split MZ',['Podział','Cropy','Znaki','Sceny','Różne SHA cropów'],[([r['split'],r['images'],r['annotation_rows'],r['unique_source_sha'],r['unique_effective_sha']],['machine:mz']) for r in mz['counts']])
        q=answers[2]
        intro(q,'MT i MZ współdzielą '+str(comp['shared_original_sources'])+' oryginalnych scen. Wcześniejsze '+str(comp['shared_effective_mt_source_hashes'])+' dotyczyło bajtów efektywnych wejść MT; różnicę wyjaśniają dwie zapisane wersje JPEG. MT ma '+str(len(comp['mt_cross_split']))+' grup cross-split, a MZ '+str(comp['mz_cross_split'])+' takich grup i '+str(len(comp['mz_repeated_crops']))+' powtórzony obraz cropu wewnątrz test. To nadal nie jest certyfikat niezależnego holdoutu.')
        table(q,'Tożsamość scen a wersja pliku',['Porównanie','Wspólne źródła','Unia','Granica'],[
            (['Oryginalne sceny MT ↔ MZ',comp['shared_original_sources'],comp['original_union'],'Tożsamość przed historycznym odtworzeniem dwóch JPEG'],['machine:overlap']),
            (['Efektywne bajty MT ↔ źródła MZ',comp['shared_effective_mt_source_hashes'],comp['effective_mt_union'],'Wcześniejsza przestrzeń porównania; nie nadpisano jej wyników'],['machine:overlap'])])
        table(q,'Wspólne sceny między splitami obu zadań',['MT / MZ','train','val','test'],[([sp]+[next(r['count'] for r in comp['cross_task_matrix'] if r['mt_split']==sp and r['mz_split']==other) for other in ('train','val','test')],['machine:overlap']) for sp in ('train','val','test')])
        q['gaps'].append('Komórek macierzy nie sumujemy jako unikalnych scen: część źródeł MT występuje w wielu splitach. Wcześniejszy screening dHash nie został ponowiony na rozszerzonym mapowaniu źródeł.')
        table(q,'Powtórzenia cropów MZ — osobno od cross-split',['Split','Rekordy','Bajty obrazu','Etykiety'],[([', '.join(r['split']),', '.join(str(x['image']).replace('\\','/').split('/')[-1] for x in r['records']),'Ten sam SHA','Te same klasy; różnice współrzędnych jednego bbox'],['machine:mz_duplicate:'+str(i)]) for i,r in enumerate(comp['mz_repeated_crops'])])
        table(q,'Pełne inwentarze z tej maszyny, porównane z nową tożsamością źródeł',['Kohorta','Liczność kohorty','Druga populacja','Wspólne SHA'],[([r['cohort'],r['cohort_size'],r['training_scope'],r['overlap']],['machine:overlap']) for r in comp['reference_intersections']])
        q=answers[4];m=machine['mzn_discrepancy']
        intro(q,q['draft']+' Nowy audyt potwierdza MZ-n: best z epoki '+str(m['checkpoint_best_epoch'])+', '+str(m['csv_epochs'])+' wykonanych epok oraz '+str(m['history_records'])+' rekordów historii. Dodatkowy końcowy rekord oznaczony numerem '+str(m['max_history_epoch'])+' nie zastępuje metryk checkpointu i CSV. Rozbieżnego pola historii nie zmieniono.')
        table(q,'Cztery bazowe treningi — niezależne potwierdzenie plików',['Model','Epoki wykonane','Best z checkpointu i CSV','Historyczny best','Tożsamość logu'],[([r['label'],r['epochs_executed'],r['best_epoch'],r['history_best_epoch_remote'],'identyczny SHA' if r['log_identical'] else 'różne pliki — zachowano oba wskazania'],['machine:run:'+r['run_id']]) for r in machine['run_bindings']])
        m=machine['mzn_discrepancy'];mid='machine:run:'+m['run_id']
        table(q,'MZ-n — dlaczego nie utożsamiamy epoki best z końcem treningu',['Zapis','Wartość','Wniosek'],[
            (['Checkpoint + CSV',m['checkpoint_best_epoch'],'Jednoznaczna zgodność zachowanych metryk wag z tą epoką'],[mid]),
            (['Wykonany przebieg CSV',m['csv_epochs'],'Rzeczywista liczba epok, nie epoka najlepszego checkpointu'],[mid]),
            (['Historia aplikacji',str(m['history_records'])+' rekordów; maksimum oznaczone epoką '+str(m['max_history_epoch']),'Dodatkowy końcowy zapis metryk; log wskazuje końcową walidację best.pt'],[mid]),
            (['Historyczne best_epoch',next(r['history_best_epoch_local'] for r in machine['run_bindings'] if r['run_id']==m['run_id']),'Rozbieżny zapis pozostawiono bez zmian; źródło pola: metrics_history'],[mid])])
        q['gaps'].append('W MZ-n nie traktujemy dodatkowego końcowego rekordu metrics_history jako metryk kolejnej epoki CSV. Dokładny historyczny kod callbacku nie jest poświadczony; nie zmieniono historii ani wag.')
        for number in (1,2,3,5):
            answers[number-1]['checks']['training_machine_layer']=True
            answers[number-1]['gaps'].append('Warstwa odróżnia metadane od lokalnie sprawdzonych bajtów. Nie ustalono akwizycji sprzed SAMPLE_10K, pełnych realnych DAY/NIGHT ani całego upstream.')
    available={1:any(r['training_target']=='plate' for r in runs),2:any(r['training_target']=='char' for r in runs),3:bool(cohort),4:bool(runs),5:bool(runs),6:bool(by_parameter),7:bool(package or cohort or f6),8:bool(summaries),9:bool(examples),10:bool(f6),12:bool(package)}
    for q in answers:
        if not available.get(q['number'],True):
            q['draft']=q['thesis_draft']='Brak zarejestrowanych źródeł pozwalających podać pełną odpowiedź liczbową. Nie zastąpiono braków wartościami zerowymi.'
            next(c for c in q['claims'] if c['id']==q['intro_claim_id'])['text']=q['draft']
    history=sources.get('preparation_history')
    if history:
        author=history['author'];selection=history.get('selection');manual=history.get('manual');scan=history.get('scan') or {}
        for number in (1,2):
            q=answers[number-1]
            intro(q,author['base_origin']+' Jest to deklaracja autora o puli; nie mapa pochodzenia każdego pliku. '+q['draft'])
            table(q,'Pula i przygotowanie — źródło twierdzenia',['Etap','Co wiadomo','Rodzaj dowodu / ograniczenie'],[
                (['Pozyskanie',author['base_origin'],'AUTHOR_STATEMENT; brak mapy źródło → każdy plik'],['history:base_pool']),
                (['Materiały z pracy Wasilewskiego','Część materiałów promotora zaadaptowana do projektu','AUTHOR_STATEMENT; tytuł i rzeczywisty przypis bibliograficzny nieustalone'],['history:base_pool']),
                (['Przygotowanie GT','Z2 → MT; PZ1 → PZ2/AZ → GOLD/PZ3 → MZ','Propozycje modelu, kontrole programu i decyzje operatora opisano oddzielnie; brak pełnego dziennika'],['history:base_preparation','machine:'+('mt' if number==1 else 'mz')]),
                (['Maszyna treningowa i migracja',author['base_training_and_migration'],'AUTHOR_STATEMENT; dokument repo potwierdza procedurę i konkretną migrację MT'],['history:base_preparation'])])
            selected=[r for r in runs if r['training_target']==('plate' if number==1 else 'char') and r.get('parent_run_id')]
            table(q,'Rodzic dostrojenia i osobna augmentacja',['Wariant','Wagi rodzica','Zakres'],[
                ([labels.get(r['run_id']),labels.get(r['parent_run_id']),'Offline syntetyki tylko w train; zapisane profile oddzielnie od online augmentacji Ultralytics'],[idx['runs'][r['run_id']],idx['models'][r['parent_run_id']],idx['datasets'][r['dataset_audit_key']]]) for r in selected])
            q['gaps']=[g.replace('nie ustalono pierwotnej akwizycji przed SAMPLE_10K','nie potwierdzono przypisania pochodzenia do poszczególnych plików przed SAMPLE_10K').replace('Nie ustalono akwizycji sprzed SAMPLE_10K','Pochodzenie puli sprzed SAMPLE_10K znamy z deklaracji autora; brak mapy źródło → każdy plik') for g in q['gaps']]
            q['gaps'].insert(0,'Do uzupełnienia pozostaje rzeczywista bibliografia pracy Wasilewskiego oraz mapowanie pierwotnych źródeł na konkretne fotografie.')
        pz=history.get('pz2')
        if pz:
            table(answers[1],'Rozliczenie PZ2/AZ i końcowy eksport',['Miara','Licznik','Mianownik / jednostka','Podstawa'],[
                (['Zaakceptowane',pz['approved'],str(pz['records'])+' rekordów PZ2/AZ','HISTORICAL_RECORD; zgodne z exportable_plate_count'],['history:pz2'],dict(unit='PZ2/AZ record',numerator=pz['approved'],denominator=pz['records'])),
                (['Wykluczone',pz['excluded'],str(pz['records'])+' rekordów PZ2/AZ','HISTORICAL_RECORD'],['history:pz2'],dict(unit='PZ2/AZ record',numerator=pz['excluded'],denominator=pz['records'])),
                (['Oczekujące',pz['pending'],str(pz['records'])+' rekordów PZ2/AZ','HISTORICAL_RECORD'],['history:pz2'],dict(unit='PZ2/AZ record',numerator=pz['pending'],denominator=pz['records'])),
                (['Wyeksportowane etykiety znaków',pz['characters'],str(pz['approved'])+' cropów','DIRECT_RECORD; GOLD/frozen nie są sumowane'],['history:pz2'],dict(unit='character annotation',numerator=pz['characters'],denominator=pz['approved']))])
        class_rows=[]
        for key,d in audit['datasets'].items():
            base_runs=[r for r in runs if r['training_target']=='char' and r['dataset_audit_key']==key and not r.get('parent_run_id')]
            if base_runs:
                contract=d.get('annotation_contract') or {};names=contract.get('names') or []
                class_rows.append(([', '.join(labels.get(r['run_id'],r['run_id']) for r in base_runs),contract.get('nc'),', '.join(str(v) for v in (names.values() if isinstance(names,dict) else names))],[idx['datasets'][key]]))
        table(answers[1],'Klasy znaków w bazowym zbiorze',['Modele','Liczba klas','Zapisane nazwy klas'],class_rows)
        if selection:
            s=selection['counts']['scenes'];c=selection['counts']['plates']['ALL']
            table(answers[2],'Kiedy usunięto kolizje ze zbiorem MT',['Etap','Liczba scen','Znaczenie'],[
                (['Przed wykluczeniami',selection['gt_counts']['scenes'],'Zachowana referencja i GT'],['history:gt_reference']),
                (['Późniejsze wykluczenia',len(selection['excluded']),'Kolizje source SHA ze wskazanym rodowodem MT'],['history:mt_exclusions']),
                (['EVAL396',s['ALL'],'Selekcja do oceny modeli; exact SHA nie wyklucza podobnych ujęć'],['cohort:eval396','history:mt_exclusions'])])
            q=answers[6]
            intro(q,author['eval_origin']+' To deklaracja autora o pochodzeniu puli. Zachowane pliki Sortowni potwierdzają automatyczne filtry i ręczny DAY/NIGHT. '+
                (f"Operator wybrał {manual['domains'].get('DAY')} DAY i {manual['domains'].get('NIGHT')} NIGHT. " if manual else 'Pełne powiązanie zapisów ręcznego wyboru nie zostało potwierdzone. ')+
                f"Najpierw zamrożono GT dla {selection['gt_counts']['scenes']} scen, potem wykluczono {len(selection['excluded'])} kolizji MT. Pozostało {s['ALL']} scen ({s['DAY']} DAY / {s['NIGHT']} NIGHT). Dobór był ręczny; zbiór służył ocenie i wyborowi konfiguracji, nie niezależnemu testowi końcowemu.")
        q=answers[6]
        if 'history:eval_preparation' in nodes:
            for t in nodes['history:eval_preparation']['details']['tables']:
                table(q,t['title'],t['columns'],[(r['cells'],r['node_ids']) for r in t['rows']])
        table(q,'Historyczny zakres kontroli Sortowni',['Zapis','Wniosek','Granica'],[
            (['Inventory w sesji',', '.join(str(m.get('model_id')) for m in scan.get('models',[])) or 'Nieustalone','Zakres tego skanu, nie wszystkich późniejszych wersji programu'],['history:sorter_scan']),
            (['Kontrakt eksperymentu','Brak zapisu w sesji' if not scan.get('experiment_contract') else 'Obecny w sesji','Późniejszy kontrakt MT/MZ nie certyfikuje pierwotnego skanu wstecz'],['history:sorter_scan']),
            (['Indywidualne obejrzenie całej puli','Nieustalone',str(scan.get('eligible','N/A'))+' dopuszczonych nie oznacza tylu ręcznych ocen'],['history:sorter_scan'])])
        mt=history.get('mt_assist');mz=history.get('mz_assist')
        if mt and mz:
            table(q,'GT — model, program i operator',['Rola','Zachowany zapis','Czego zapis nie dowodzi'],[
                (['Model MT',str(mt.get('plate_model_identity'))+'; surowe propozycje: '+str(mt.get('result_total_plates')),'Propozycje nie są końcowym GT'],['history:gt_reference']),
                (['Model MZ','Zapisany model: '+str(mz.get('model_path') or mz.get('model')),'Liczba wykrytych znaków nie jest liczbą końcowych etykiet GT'],['history:gt_reference']),
                (['Program','Ekstrakcja PZ1, manifesty źródeł, zamrożenie i selekcja','SHA nie potwierdza treści odczytu ani źródła publikacji'],['history:gt_reference','history:mt_exclusions']),
                (['Operator','Run MT: has_manual_edits='+str(mt.get('has_manual_edits'))+'; frozen GT przechowuje końcowe decyzje','Brak pełnego dziennika korekt i indywidualnego zatwierdzania każdego bbox'],['history:gt_reference'])])
        if package:
            c=package['counts']
            table(q,'Jednostki końcowego EVAL396',['Jednostka','Liczba','Mianownik i użycie'],[
                (['Scena',c['images'],'Fotografie referencyjne'],['package:eval396'],dict(unit='scene',numerator=c['images'])),
                (['Tablica GT',c['plates'],str(c['images'])+' scen; lokalizacja MT'],['package:eval396'],dict(unit='plate',numerator=c['plates'],denominator=c['images'])),
                (['Geometria Pose',c['pose_eligible'],str(c['plates'])+' tablic GT'],['package:eval396'],dict(unit='pose',numerator=c['pose_eligible'],denominator=c['plates'])),
                (['Czytelny tekst GT',c['ocr_eligible'],str(c['plates'])+' tablic GT; ocena MZ/E2E'],['package:eval396'],dict(unit='readable plate',numerator=c['ocr_eligible'],denominator=c['plates'])),
                (['Nieczytelny tekst GT',c['unreadable'],str(c['plates'])+' tablic; nadal należą do oceny lokalizacji MT'],['package:eval396'],dict(unit='unreadable plate',numerator=c['unreadable'],denominator=c['plates'])),
                (['Znak GT',c['characters'],str(c['ocr_eligible'])+' czytelnych tekstów; bez fikcyjnych znaków dla nieczytelnych'],['package:eval396'],dict(unit='character',numerator=c['characters'],denominator=c['ocr_eligible']))])
        q['gaps']=[g for g in q['gaps'] if not g.startswith('Pierwotna akwizycja')]
        q['gaps'].insert(0,'Facebook jest deklaracją autora; brak przypisania plik → post. Zachowane decyzje nie odtwarzają pełnego dziennika oględzin i korekt. Szczegółowa historia doboru MT500 i FINAL176 pozostaje odrębna.')
    # Concrete thesis drafts reuse the same cells; their own claims preserve provenance.
    for q in answers:
        number=q['number'];extra=''
        if number in (1,2) and q['tables'] and q['tables'][0]['title'].startswith('Pliki wejściowe'):
            first=q['tables'][0]['rows'];base=first[0]['cells'];unit='fotografii' if number==1 else 'wycinków tablic'
            extra=f" Dla {base[0]} zachowano podział train/walidacja/test równy {base[1]}/{base[3]}/{base[4]} {unit}."
            augmented=[r['cells'] for r in first if r['cells'][2] not in ('0','N/A')]
            if augmented:extra+=' Rozszerzenia części treningowej: '+', '.join(r[0]+' — '+r[2]+' syntetyków' for r in augmented)+'.'
        elif number==3 and q['tables']:
            extra=' Zestawienie znanych przecięć: '+'; '.join(r['cells'][0]+' — '+r['cells'][1] for r in q['tables'][0]['rows'])+'.'
        elif number==4 and runs:
            extra=' Zidentyfikowano '+str(len(runs))+' modeli: '+', '.join(labels.get(r['run_id'],r['run_id']) for r in runs)+'.'
        elif number==5 and runs:
            epochs=[r['epochs_executed'] for r in runs if r.get('epochs_executed') is not None]
            if epochs:extra=f" W zachowanych przebiegach wykonano od {min(epochs)} do {max(epochs)} epok. Liczba konfliktów starego snapshotu epoki best z rekonstrukcją z checkpointu i CSV: {sum(bool(r['best_epoch_conflict']) for r in runs)}."
        elif number==6:
            extra=' '+ '; '.join(role+': '+', '.join(labels.get(r['run_id'],r['run_id'])+' — '+str(r['epochs_executed'])+' epok' for r in runs if labels.get(r['run_id']) in {role+'-n',role+'-s'}) for role in ('MT','MZ'))+'.' if by_parameter else ''
        elif number==7 and package:
            c=package['counts'];ch=package['characteristics'];extra=f" EVAL396 obejmuje {c['images']} scen i {c['plates']} tablic, z czego {c['ocr_eligible']} ma pełny tekst referencyjny. Mediana wysokości bbox tablic w oryginalnych zdjęciach wynosi {value(ch['bbox_height_px']['median'])} px."
        elif number==8 and summaries:
            fragments=[]
            for s in summaries:
                mat=[r for r in (paired or {}).get('matrix',[]) if r['pair']==s['pair']];gt=sum(r['plates'] for r in mat if r['gt_crop_correct']) if mat else None
                fragments.append(pair_name(s['pair'])+f": poprawny cały numer {s['correct']}/{s['readable']}, na cropie GT {value(gt)}/{s['readable']}, operacje edycyjne {value(s['edit_operations'])}/{value(s['reference_characters'])} znaków GT")
            extra=' '+ '; '.join(fragments)+'. Różnica między torami obejmuje zarówno pogorszenia, jak i poprawy; nie jest liczbą błędów wyłącznie rektyfikacji.'
        elif number==9 and examples:
            counts_by_pair=Counter(e['pair'] for e in examples);extra=f" Łącznie {len(examples)} plansz dla {len({e['scene_sha256'] for e in examples})} różnych scen: "+', '.join(pair_name(k)+' — '+str(v) for k,v in counts_by_pair.items())+'. Ta sama scena może być pokazana dla kilku par modeli.'
        elif number==10 and f6:
            extra=' Zachowany raport FIRST: '+', '.join(k+' — '+str(v) for k,v in f6['first_counts'].items())+'; mianownik '+str(len(f6['report']['rows']))+' ekspozycji. Globalna skuteczność pozostaje N/A.'
        elif number==12 and package:
            c=package['counts'];extra=f" Pakiet referencyjny zawiera {c['images']} scen, {c['plates']} tablic i {c['characters']} znaków GT."
        q['thesis_draft']=q['draft']+extra
        q['thesis_claim_id']=claim(q,q['thesis_draft'],q['node_ids'])
    methods={1:'Manifesty zbiorów, etykiety i genealogia SHA',2:'Manifesty cropów, profile syntetyków i metadane GT',3:'Exact SHA źródeł; dHash jako wskazówka do oględzin',4:'Checkpointy, logi architektury i powiązania SHA rodziców',5:'Logi zakończenia, args, CSV, metryki checkpointu i zachowany kod',6:'Zestawienie ustawień i wykonanych przebiegów n/s',7:'Manifesty kohort, geometria GT i zapisane deklaracje',8:'Natywne rekordy GT/pred; rozłączne kategorie etapów; osobna ocena czytelności i prawdopodobnej przyczyny',9:'Plansze z zachowanych wyników i źródłowe fotografie',10:'Odczyt istniejącego raportu, bez wykonywania F6',11:'Kontrola zakresu zachowanych dowodów renderu',12:'CRC, SHA członków ZIP i pakietu oraz deklaracja autora'}
    public={'SUPPORTED':'POTWIERDZONE','PARTIAL':'CZĘŚCIOWE','NEW_TEST_REQUIRED':'NOWY_POMIAR'}
    for q in answers:
        q['status_label']=public[q['status']]
        table(q,'Fakt → metoda → wynik → dowód → ograniczenie',['Fakt','Metoda','Wynik','Ograniczenie'],[
            ([q['title'],methods[q['number']],q['draft'],(q['gaps'][0]+' Pozostałe ograniczenia w wykazie braków.' if q['gaps'] else 'Zakres ograniczony do wskazanych źródeł.')],q['node_ids'])])
        q['tables'].insert(0,q['tables'].pop())
    return answers


def question_markdown(question,graph,link):
    lines=[question['draft'],'Podstawa: '+link('claims/'+question['intro_claim_id']+'.md','dowód wyjaśnienia')+'.']
    for t in question.get('tables',[]):
        lines+=['','### '+t['title'],'','| '+' | '.join(t['columns']+['Dowód'])+' |','|'+'---|'*(len(t['columns'])+1)]
        for row in t['rows']:
            cells=[str(c).replace('|','\\|').replace('\n',' ') for c in row['cells']]
            links='; '.join(link('claims/'+c+'.md','źródło') for c in row['claim_ids'])
            lines.append('| '+' | '.join(cells+[links])+' |')
    return lines
