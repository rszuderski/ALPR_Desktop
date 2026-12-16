import json
from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path

from test_dynamic_mz_readout_v6 import measure
from auto_annotation_tool.training import dynamic_mz_history as history
from auto_annotation_tool.training.training_report import TrainingReportGenerator as Reports


class Sections(HTMLParser):
    def __init__(self):super().__init__();self.words=[]
    def handle_data(self,data):self.words.append(data)


def test_html_contains_single_error_classes_and_zero_denominator():
    result,_=measure([('AB12','AB12'),('B18','818'),('A08','AO8'),('CE4','C4'),('F5','F55'),('K7','')])
    html=history.readout_html({'readout':result});parsed=Sections();parsed.feed(html)
    assert 'Jedyny błąd w numerze' in parsed.words
    assert 'Jedna wstawka: 1 · Wiele błędów: 1' in ''.join(parsed.words)
    assert '1/6' in html and '35.29%' in html and 'Brak danych' in html
    result['excluded_reasons']={'missing_or_incomplete_ground_truth':2};result['excluded_images']=2
    assert 'Brak lub niepełny tekst wzorcowy: 2' in history.readout_html({'readout':result})
    assert 'Brak pomiaru' in history.readout_html({})


def test_usage_does_not_promote_pending_gradient_into_an_update():
    pending={'first_gradients':{'a'*64:{'epoch':2,'batch':33,'global_batch':65}},'first_updates':{}}
    before=history.usage_image_lines(pending)
    assert 'pierwszy gradient: epoka 2, partia 33' in before[0] and 'pierwszy krok' not in before[0]
    later=deepcopy(pending);later['first_updates']={'a'*64:{'epoch':3,'batch':1,'optimizer_step':33}}
    assert 'pierwszy krok 33: epoka 3, partia 1' in history.usage_image_lines(later)[0]
    assert history.usage_image_lines(pending)==before


def test_upgrade_dynamic_report_uses_new_cache_and_preserves_old_bytes(tmp_path,monkeypatch):
    old=tmp_path/'native.html';old.write_text('<html data-alpr-report-schema="alpr.training_report.v2">old</html>','utf-8')
    run={'id':'saved','report_html':str(old),'output_dir':str(tmp_path),'training_protocol_requested':{'dynamic_mz':{'policy':{'enabled':True}}}}
    payload={'dynamic_mz':{'measurements':[{'readout':{'plates':6}}]},'dynamic_mz_view_version':history.DYNAMIC_VIEW_VERSION}
    monkeypatch.setattr(Reports,'report_payload',lambda r:deepcopy(payload))
    written=[]
    def render(run,destination,plots,_payload=None):
        destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(json.dumps(_payload),'utf-8');written.append(destination)
    monkeypatch.setattr(Reports,'generate_html',render)
    new=Reports.openable_report(run,tmp_path/'cache')
    assert new!=old and old.read_text('utf-8').endswith('old</html>')
    assert history.DYNAMIC_VIEW_VERSION in new.read_text('utf-8')
    assert Reports.openable_report(run,tmp_path/'cache')==new and len(written)==1
    monkeypatch.setattr(Reports,'report_payload',lambda r:{'dynamic_mz_read_error':'lost local evidence'})
    assert Reports.openable_report(run,tmp_path/'cache')==old
