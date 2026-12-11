"""Native Tk: a filter never replaces the selected source image or trial."""
from types import SimpleNamespace as NS
from copy import deepcopy
from PIL import Image
from test_mobile_report_loading import host,native_root,pump,bundle
from test_mobile_image_path import sample_session
from auto_annotation_tool.ranking import mobile_tv_bbox_evidence as tv


def open_assessment(host,tmp_path,monkeypatch):
    browser=host.create();s=sample_session(tmp_path);b=bundle(host.rows[0])
    s.bundle=NS(**{**b.__dict__,'manifest':s.bundle.manifest,'collection_session':s.bundle.collection_session})
    s.attempts['a1'].update(raw_prediction='7',mt_status='VALID_QUAD');s.attempts['a2'].update(raw_prediction='AK9889',mt_status='VALID_QUAD')
    source=dict(session=s,originals={},selection={});source['assessment']=tv.build_image_path_assessment(source)
    browser._image_path_cache[b.source_archive_sha256]=source;reads=[]
    def read(session,step):reads.append(step['entry']);return Image.new('RGB',(640,480),'navy')
    monkeypatch.setattr(tv,'read_image_path_step',read)
    browser._show_report(host.rows[0],b);browser.notebook.select(browser.image_path_tab)
    pump(host.root,lambda:getattr(browser,'_image_path_image_ready',False));return browser,source,reads


def test_filter_retains_same_attempt_and_zoom_or_clears_without_fallback(host,tmp_path,monkeypatch):
    b,source,reads=open_assessment(host,tmp_path,monkeypatch)
    assert b._image_path_case['attempt_id']=='a1';b.image_path_canvas.zoom_level=2.0
    before=len(reads);b.image_path_short_check.invoke();host.root.update()
    assert len(b.image_path_table.get_children())==1 and b._image_path_case['attempt_id']=='a1'
    assert b.image_path_canvas.zoom_level==2.0 and len(reads)==before
    b.image_path_mt_filter.set('Trafne MT');b._refresh_image_path_table();host.root.update()
    assert not b.image_path_table.get_children() and b._image_path_case is None and b.image_path_canvas.original_image is None
    assert len(reads)==before
    b.image_path_mt_filter.set('Wszystkie');b.image_path_short.set(False);b._refresh_image_path_table();host.root.update()
    assert b._image_path_case is None  # No automatic substitute after changing a filter.
    row=next(r for r in source['assessment']['diagnostic_rows'] if r['attempt_id']=='a2')
    b.image_path_table.selection_set(row['row_id']);pump(host.root,lambda:b._image_path_image_ready)
    assert b._image_path_case['attempt_id']=='a2' and b._image_path_case['result']['prediction']=='AK9889'
    b.image_path_buttons['plate'].invoke();pump(host.root,lambda:b._image_path_image_ready)
    assert reads[-1].endswith('a2.jpg')
    b.image_path_buttons['result'].invoke();host.root.update()
    assert '6 znaków w zapisie' in b.image_path_result.get('1.0','end') and 'tylko zapisane statusy programu' in b.image_path_result.get('1.0','end')


def test_official_unassigned_row_cannot_show_later_diagnostic_success(host,tmp_path,monkeypatch):
    b,source,reads=open_assessment(host,tmp_path,monkeypatch);a=source['assessment']
    row=deepcopy(a['diagnostic_rows'][0]);row.update(row_id='OFFICIAL:0',scope='OFFICIAL',unit='GT',attempt_id=None,frame_key=None,
           prediction=None,gt_text='FROZEN',na_reason='EXPOSURE_UNASSIGNED',na_label='Brak przypisania ekspozycji',verification='N/A')
    a.update(official_rows=[row],official_available=True,official_summary=dict(planned_exposures=1,exposure_status_counts={'N/A':1},
          detection=dict(tp=None,fp=None,fn=None),conditional_mz=dict(correct=None,denominator=0)))
    b.image_path_mode.set(tv.IMAGE_PATH_MODES[0]);b._refresh_image_path_table();host.root.update()
    b.image_path_table.selection_set('OFFICIAL:0');host.root.update()
    assert b.image_path_canvas.original_image is None and b._image_path_case is None
    assert b.image_path_result.winfo_ismapped() and 'Nie podstawiono innej próby' in b.image_path_caption.get()
    assert str(b.image_path_buttons['camera'].cget('state'))=='disabled'


def test_initial_official_selection_uses_first_exposure_not_first_missing_frame(host,tmp_path,monkeypatch):
    b,source,_=open_assessment(host,tmp_path,monkeypatch);a=source['assessment']
    first=deepcopy(a['diagnostic_rows'][0]);first.update(row_id='OFFICIAL:0',scope='OFFICIAL',exposure_id='e0001')
    missing=deepcopy(first);missing.update(row_id='OFFICIAL:1',exposure_id='e0002',frame_key=None,attempt_id=None)
    a.update(official_rows=[first,missing],official_available=True,official_summary=dict(planned_exposures=2,
             exposure_status_counts={'N/A':2},detection=dict(tp=None,fp=None,fn=None),conditional_mz=dict(correct=None,denominator=0)))
    b._image_path_active_assessment=None;b.image_path_mode.set(tv.IMAGE_PATH_MODES[0]);b._refresh_image_path_table(initial=True)
    pump(host.root,lambda:b._image_path_image_ready)
    assert b._image_path_active_assessment['row_id']=='OFFICIAL:0' and b._image_path_case['attempt_id']=='a1'


def test_controls_remain_visible_and_report_switch_clears_assessments(host,tmp_path,monkeypatch):
    b,source,_=open_assessment(host,tmp_path,monkeypatch);host.root.update()
    dimensions={k:(w.winfo_width(),w.winfo_height()) for k,w in dict(canvas=b.image_path_canvas,table=b.image_path_table,panes=b.image_path_panes,notebook=b.notebook).items()}
    assert b.image_path_canvas.winfo_height()>200,dimensions
    assert b.image_path_mode_choice.winfo_ismapped() and b.image_path_mt_choice.winfo_ismapped() and b.image_path_ocr_choice.winfo_ismapped()
    assert not b.page_heading.winfo_ismapped() and b.navigation.winfo_ismapped()
    b._show_report(host.rows[1],None);host.root.update()
    assert b._image_path_active_assessment is None and not b.image_path_table.get_children()
    b.notebook.select(0);host.root.update();assert b.page_heading.winfo_ismapped() and b.navigation.grid_info()['row']==1
