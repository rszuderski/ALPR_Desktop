"""Synthetic renderer fixtures; not additional ALPR measurements."""
from pathlib import Path
from PIL import Image
import pytest
from auto_annotation_tool.training import research_answers as native
from auto_annotation_tool.training.run_evidence import file_sha


def training_source(tmp_path):
    csv=tmp_path/'train/results.csv';csv.parent.mkdir();csv.write_text('epoch,train/box_loss,val/box_loss,metrics/mAP50-95(B)\n1,1.5,1.4,0.4\n2,1.1,1.3,0.7\n3,0.9,1.6,0.6\n',encoding='utf-8')
    weights=tmp_path/'weights.fixture';weights.write_bytes(b'SYNTHETIC TEST CHECKPOINT IDENTITY')
    proof={k:dict(source_path=str(p),file_sha256=file_sha(p)) for k,p in [('results_csv',csv),('checkpoint',weights)]}
    return dict(best=dict(status='VERIFIED',best_epoch=2,proof=proof)),csv


def test_saved_curves_best_marker_and_sources_are_preserved(tmp_path,monkeypatch):
    run,csv=training_source(tmp_path);before=csv.read_bytes()
    from matplotlib.axes import Axes
    original=Axes.axvline;marks=[]
    def mark(self,x,*args,**kwargs):marks.append(x);return original(self,x,*args,**kwargs)
    monkeypatch.setattr(Axes,'axvline',mark)
    p=tmp_path/'figures/training.png';proof=native.export_reader_training_figure(run,'Model testowy',p)
    assert marks==[2,2] and csv.read_bytes()==before and all(c['points']==3 for c in proof['curves'])
    with Image.open(p) as im:assert im.width>=1600 and im.height>=1200
    assert proof['figure_sha256']==file_sha(p) and proof['inference_performed'] is False
    with pytest.raises(FileExistsError):native.export_reader_training_figure(run,'Model testowy',p)


@pytest.mark.parametrize('fault',['hash','unverified','epoch'])
def test_no_figure_for_changed_source_or_unqualified_epoch(tmp_path,fault):
    run,csv=training_source(tmp_path)
    if fault=='hash':csv.write_text('changed',encoding='utf-8')
    elif fault=='unverified':run['best']['status']='UNKNOWN'
    else:run['best']['best_epoch']=99
    p=tmp_path/'figures/wrong.png'
    with pytest.raises(ValueError):native.export_reader_training_figure(run,'Model testowy',p)
    assert not p.exists()


def test_case_export_uses_existing_simple_renderer_and_preserves_missing_crop(tmp_path,monkeypatch):
    from auto_annotation_tool.ranking import e2e_case_images
    calls=[]
    def render(report,row,verified,**options):
        calls.append(options);return Image.new('RGB',(400,300),'white'),None,'Brak zapisanego wycinka',dict(crop={'kind':'ABSENT'},geometry={'legend':'GT: ramka bbox; brak MT'})
    monkeypatch.setattr(e2e_case_images,'render_case',render)
    row=dict(pair='MT-DAY__MZ-DAY',domain='DAY',readable=True,failure='MT_NO_DETECTION',prediction=None,scoring={'ground_truth':'TEST','exact_match':False})
    proof=native.export_reader_case_figure({'protocol':{'source_root':str(tmp_path/'sources')}},row,None,tmp_path/'case.png')
    assert calls==[{'simple':True}] and proof['prediction'] is None and proof['proof']['crop']['kind']=='ABSENT'
    assert proof['category']=='MT_NO_DETECTION'


@pytest.mark.parametrize('crop_kind,expected_count',[('MT_RECTIFICATION_PIXEL_VERIFIED',1),('SAVED_GT_CROP',None)])
def test_reader_characters_are_source_bound_and_do_not_replace_gt(tmp_path,monkeypatch,crop_kind,expected_count):
    import copy
    from auto_annotation_tool.ranking import e2e_case_images
    raw=dict(index=4,character='T',bbox=[2,2,18,25],confidence=.8)
    record=dict(mt={'index':0},characters=[raw],reading={'ordered_predictions':[{**raw,'reading_index':1}]},record_sha256='TEST_ONLY')
    report=dict(protocol={'source_root':str(tmp_path/'source')},pairs={'MT__MZ':[{'scene_sha256':'TEST_ONLY','detections':[record]}]})
    before=copy.deepcopy(report)
    def render(*args,**kwargs):return Image.new('RGB',(300,200),'white'),Image.new('RGB',(80,30),'white'),'Zapisany wycinek',dict(crop={'kind':crop_kind},geometry={})
    monkeypatch.setattr(e2e_case_images,'render_case',render)
    row=dict(pair='MT__MZ',scene_sha256='TEST_ONLY',prediction_index=0,domain='DAY',readable=True,prediction='T',failure='',scoring={'ground_truth':'T','exact_match':True})
    result=native.export_reader_case_figure(report,row,None,tmp_path/'case.png',include_characters=True)
    assert report==before
    if expected_count is None:assert result['characters']['status']=='N/A' and 'detections' not in result['characters']
    else:
        assert len(result['characters']['detections'])==expected_count
        assert result['characters']['ordered_predictions'][0]['reading_index']==1
        assert result['characters']['record_sha256']=='TEST_ONLY'
