import hashlib
import json
from pathlib import Path
import pytest
from auto_annotation_tool.ranking.e2e_case_evidence import cases, alignment_ambiguity, pair_evidence


def context(tmp_path):
    root=tmp_path/"MZ";root.mkdir()
    mz=[{"plate_id":"a","source_file_sha256":"scene1","ground_truth":"AA","prediction":"AA","exact_match":True,"checkpoint_label":"MZ"},
        {"plate_id":"b","source_file_sha256":"scene2","ground_truth":"B","prediction":"C","exact_match":False,"checkpoint_label":"MZ"}]
    path=root/"rows.jsonl";path.write_text("\n".join(json.dumps(r) for r in mz))
    verified={"status":"PASS","runs_dir":str(tmp_path),"source_files":{str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest()},
              "summaries":{"MZ":{"checkpoint_sha256":"weights"}}}
    rows=[{"scene_sha256":"scene1","plate_id":"a","domain":"DAY","readable":True,"prediction":"A","failure":"OCR_MISMATCH",
           "scoring":{"ground_truth":"AA","prediction":"A","exact_match":False,"edit_distance":1}},
          {"scene_sha256":"scene2","plate_id":"b","domain":"NIGHT","readable":True,"prediction":"B","failure":"",
           "scoring":{"ground_truth":"B","prediction":"B","exact_match":True,"edit_distance":0}},
          {"scene_sha256":"scene3","plate_id":"c","domain":"DAY","readable":False,"prediction":"","failure":"UNREADABLE_GT","scoring":None}]
    report={"protocol":{"pairs":[{"id":"MT__MZ","mt":"MT","mz":"MZ"}],"mz_models":[{"label":"MZ","checkpoint_sha256":"weights"}]},
            "scoring":{"MT__MZ":{"gt_rows":rows,"fp_rows":[{"scene_sha256":"scene1","prediction_index":3,"domain":"DAY","failure":"","prediction":"X"}]}}}
    return report,verified,path


def test_denominator_drilldown_is_readable_gt_not_errors_or_fp(tmp_path):
    report,_,_=context(tmp_path)
    rows=cases(report,pair="MT__MZ",readable_only=True)
    assert len(rows)==2 and {r["plate_id"] for r in rows}=={"a","b"}
    assert len(cases(report,domain="DAY",readable_only=True))==1
    assert len(cases(report))==4


def test_paired_matrix_and_ambiguity_keep_unreadable_separate(tmp_path):
    report,verified,_=context(tmp_path)
    result=pair_evidence(report,verified)
    assert len(result["records"])==3
    assert sum(r["plates"] for r in result["matrix"])==2
    assert result["records"][0]["alignment_ambiguous"] is True
    assert result["records"][2]["alignment_ambiguous"] is None
    assert result["records"][2]["gt_crop"] is None
    assert all(r["geometry_cause"]=="UNKNOWN" for r in result["records"])


def test_changed_gt_crop_source_and_wrong_checkpoint_rejected(tmp_path):
    report,verified,path=context(tmp_path)
    verified["summaries"]["MZ"]["checkpoint_sha256"]="other"
    with pytest.raises(ValueError,match="checkpoint"):pair_evidence(report,verified)
    verified["summaries"]["MZ"]["checkpoint_sha256"]="weights"
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError,match="changed"):pair_evidence(report,verified)


@pytest.mark.parametrize("a,b,d,ambiguous",[("AB","AC",1,False),("AA","A",1,True),("","ABC",3,False),("ABC","ABC",0,False)])
def test_minimal_alignment_ambiguity(a,b,d,ambiguous):
    assert alignment_ambiguity(a,b)==(d,ambiguous)
