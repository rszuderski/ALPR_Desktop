"""Acceptance regressions use test-only native-shaped records, never historical outputs."""
import copy,json,csv
from pathlib import Path
import pytest
from auto_annotation_tool.ranking.e2e_case_evidence import cases,observed_category,error_breakdown,balanced_examples
from auto_annotation_tool.training.research_graph_sources import attach_acceptance_sources
from auto_annotation_tool.training.run_evidence import file_sha
from auto_annotation_tool.training.research_answers import export_answers,verify_export
from test_research_graph import graph_for


def report_fixture():
    pairs=[dict(id='MT-DAY__MZ-DAY',mt='MT-DAY',mz='MZ-DAY'),dict(id='MT-NIGHT__MZ-NIGHT',mt='MT-NIGHT',mz='MZ-NIGHT')]
    report=dict(status='COMPLETE',protocol=dict(pairs=pairs),scoring={});joined=[]
    for pair in pairs:
        rows=[]
        for i,(domain,gt,pred,failure) in enumerate([('DAY','AB','AB',''),('NIGHT','CD','CE','OCR_MISMATCH'),('DAY','FG','','MT_NO_DETECTION'),('NIGHT','HI','','MZ_NO_CHARACTERS')]):
            align=[dict(kind='correct' if a==b else 'incorrect',ground_truth=a,prediction=b) for a,b in zip(gt,pred)] if pred else [dict(kind='missing',ground_truth=a,prediction='') for a in gt]
            score=dict(exact_match=gt==pred,ground_truth=gt,prediction=pred,edit_distance=sum(a['kind']!='correct' for a in align),alignment=align)
            row=dict(scene_sha256='scene'+str(i),plate_id='plate'+str(i),domain=domain,readable=True,prediction=pred,prediction_index=i,failure=failure,scoring=score);rows.append(row)
            joined.append(dict(pair=pair['id'],**row,gt_crop=dict(exact_match=i==1),alignment_ambiguous=False))
        rows.append(dict(scene_sha256='unreadable',plate_id='unreadable',domain='DAY',readable=False,prediction='',prediction_index=None,failure='UNREADABLE_GT',scoring=None))
        metric=dict(processed_scenes=6,plates=4,ground_truth_characters=8,exact_matches=1,exact_match_rate=.25,cer=5/8,no_read=2,box_tp=3,box_fp=2,box_fn=2,box_precision=.6,box_recall=.6,box_f1=.6,conditional_plates=3,conditional_exact_matches=1,conditional_exact_rate=1/3,fp_ocr=2,box_iou=dict(mean=.7,median=.7,p90=.8,p95=.9))
        fp=[dict(scene_sha256='fp-scene',domain='NIGHT',prediction_index=i,prediction='XY',failure='') for i in (2,3)]
        report['scoring'][pair['id']]=dict(gt_rows=rows,fp_rows=fp,domains={'ALL':metric})
    return report,dict(records=joined)


def test_category_partition_and_character_denominators_are_separate():
    report,paired=report_fixture();items=error_breakdown(report,paired)
    for summary in items:
        c={x['category']:x for x in summary['categories']}
        assert summary['correct']==1 and summary['failures']==3 and summary['readable']==4
        assert c['OCR_MISMATCH']['count']==1 and c['OCR_MISMATCH']['error_denominator']==3 and c['OCR_MISMATCH']['denominator']==4
        assert c['UNREADABLE_GT']['count']==1 and c['UNREADABLE_GT']['denominator']==5
        assert c['FP']['count']==2 and c['FP']['denominator'] is None
        assert summary['edit_operations']==5 and summary['reference_characters']==8
        assert all(x['cause']=='UNKNOWN' for x in c.values())


def test_missing_score_is_not_model_failure_or_zero_characters():
    report,paired=report_fixture();report['scoring']['MT-DAY__MZ-DAY']['gt_rows'][1]['scoring']=None
    summary=error_breakdown(report,paired)[0]
    assert summary['unknown']==1 and summary['failures']==2
    assert summary['reference_characters'] is None and summary['edit_operations'] is None
    assert observed_category(dict(record_kind='GT',readable=True,scoring={'exact_match':False},failure=''))=='WRONG_UNCLASSIFIED'


def test_bad_native_totals_and_conflicting_correct_labels_are_rejected():
    report,paired=report_fixture();report['scoring']['MT-DAY__MZ-DAY']['domains']['ALL']['plates']=99
    with pytest.raises(ValueError,match='DENOMINATOR'):error_breakdown(report,paired)
    with pytest.raises(ValueError,match='CONFLICT'):observed_category(dict(record_kind='GT',readable=True,scoring={'exact_match':True},failure='OCR_MISMATCH'))


def test_balanced_selection_covers_each_pair_and_preserves_input_and_existing():
    report,paired=report_fixture();before=copy.deepcopy((report,paired));existing=[cases(report)[0]]
    rows=balanced_examples(report,paired,existing=existing,per_pair=10)
    keys=lambda rs:{(r['pair'],r['scene_sha256'],r['plate_id']) for r in rs}
    assert not keys(rows)&keys(existing) and len(keys(rows))==len(rows)
    for p in report['protocol']['pairs']:
        selected=[r for r in rows if r['pair']==p['id']]
        assert any(observed_category(r)=='OCR_MISMATCH' for r in selected)
        assert {'DAY','NIGHT'}=={r['domain'] for r in selected}
    assert (report,paired)==before
    assert balanced_examples(report,paired,existing=existing,per_pair=10)==rows
    with pytest.raises(ValueError,match='QUOTA'):balanced_examples(report,paired,per_pair=1)


def seal(directory):
    with (directory/'MANIFEST_SHA256.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','sha256']);w.writeheader();w.writerows(dict(path=p.name,sha256=file_sha(p)) for p in directory.iterdir() if p.is_file() and p.name!='MANIFEST_SHA256.csv')


def test_archive_explanation_cannot_rebind_old_digest_or_survive_new_change(tmp_path):
    archive=tmp_path/'archive.zip';archive.write_bytes(b'test container');doc=tmp_path/'identity';doc.mkdir();path=doc/'archive_identity.json'
    path.write_text(json.dumps(dict(schema='alpr.archive.identity.v1',source_files={str(archive):file_sha(archive)},archives=[])),encoding='utf-8');seal(doc)
    old=dict(source_path=str(archive),file_sha256='old binding',actual_sha256=file_sha(archive),status='CHANGED')
    state=dict(paths={'archive_identity':str(path)},proof={str(archive.resolve()):old.copy()},issues=[])
    attach_acceptance_sources(state);assert state['archive_identity'] and state['proof'][str(archive.resolve())]==old
    archive.write_bytes(b'changed again');state=dict(paths={'archive_identity':str(path)},proof={},issues=[]);attach_acceptance_sources(state)
    assert not state.get('archive_identity') and 'SOURCE_CHANGED' in state['issues'][0]['reason']


def test_readable_table_exports_have_row_claims_and_honest_training_status(tmp_path):
    graph,sources=graph_for(tmp_path)
    assert graph['questions'][4]['status']=='PARTIAL'
    assert all(q.get('tables') for q in graph['questions'] if q['number'] in (2,4,5,10,11,12))
    result=export_answers(graph,sources,tmp_path/'exports');verify_export(result)
    md=(result/'01_ODPOWIEDZI_DO_PROMOTORA.md').read_text(encoding='utf-8')
    assert '| Dowód |' in md or ' | Dowód |' in md
    for q in graph['questions']:
        for table in q['tables']:
            for row in table['rows']:
                assert row['claim_ids'] and all((result/'claims'/(cid+'.md')).is_file() for cid in row['claim_ids'])
    (result/'claims'/graph['questions'][1]['intro_claim_id']).with_suffix('.md').write_text('tampered',encoding='utf-8')
    with pytest.raises(ValueError,match='SHA_MISMATCH'):verify_export(result)

def test_training_end_messages_are_source_bound_and_not_guessed(tmp_path):
    from test_research_graph import graph_sources
    from auto_annotation_tool.training.research_graph_sources import enrich_training_ends
    state=graph_sources(tmp_path);enrich_training_ends(state)
    end=state['architectures']['fixture']['termination']
    assert end['status']=='DIRECT_EARLY_STOP' and end['early_stopping_lines'][0]['line']>0
    path=Path(end['source_log']);path.write_text(path.read_text(encoding='utf-8')+'changed',encoding='utf-8')
    enrich_training_ends(state)
    assert state['architectures']['fixture']['termination']['status']=='UNKNOWN'
