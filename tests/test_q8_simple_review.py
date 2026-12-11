"""Two-choice Q8: durable, source-bound human opinions, never model metrics."""
import copy,json,sqlite3
from pathlib import Path
import pytest
from PIL import Image
from auto_annotation_tool.ranking.e2e_case_evidence import Q8ReviewStore,Q8_READABILITY,Q8_CAUSES,cases
from test_research_graph_acceptance import report_fixture


def context(tmp_path):
    report,_=report_fixture();report['protocol']['evidence_kind']='TEST_FIXTURE_ONLY';report['run_dir']=str(tmp_path/'historical_run')
    selected=cases(report,pair='MT-DAY__MZ-DAY')[:3]
    index=dict(schema='alpr.q8.review_index.v1',source_run=report['run_dir'],cases=[dict(case_id=f'Q8-{i:02}',pair=r['pair'],scene_sha256=r['scene_sha256'],plate_id=r['plate_id'],prediction_index=r.get('prediction_index'),prediction=r['prediction'],gt=(r.get('scoring') or {}).get('ground_truth')) for i,r in enumerate(selected,1)])
    folder=tmp_path/'index';folder.mkdir();path=folder/'q8_case_index.json';path.write_text(json.dumps(index),encoding='utf-8')
    return report,path,tmp_path/'reviews'


def test_atomic_save_undo_resume_and_automatic_scores_unchanged(tmp_path):
    report,index,folder=context(tmp_path);before=copy.deepcopy(report);source=index.read_bytes();s=Q8ReviewStore(index,folder,report)
    state=s.rate('Q8-01','CLEAR',revision=0);assert state['order']==['Q8-01']
    state=s.rate('Q8-02','DIFFICULT','CHARACTERS',revision=state['revision'])
    reopened=Q8ReviewStore(index,folder,report);assert reopened.summary()['rated']==2
    assert reopened.undo(revision=state['revision'])=='Q8-02'
    state=reopened.snapshot();assert state['order']==['Q8-01']
    reopened.rate('Q8-02','UNREADABLE','IMAGE_QUALITY',revision=state['revision'])
    summary=reopened.summary();assert summary['causes']['UNKNOWN']==[] and summary['readability']['UNREADABLE']==['Q8-02']
    assert summary['answers']['Q8-01']['cause']=='NOT_APPLICABLE'
    assert report==before and index.read_bytes()==source
    with sqlite3.connect(s.path) as db:
        assert [r[0] for r in db.execute('SELECT operation FROM events ORDER BY revision')]==['RATE','RATE','UNDO','RATE']
        assert [r[1] for r in db.execute('PRAGMA table_info(answers)')]==['case_id','readability','cause','revision']


@pytest.mark.parametrize('choice',['bad_readability','bad_cause','missing_case','double_save','stale_revision','changed_index'])
def test_invalid_or_stale_submission_never_adds_an_assessment(tmp_path,choice):
    report,index,folder=context(tmp_path);s=Q8ReviewStore(index,folder,report);rev=0;cid='Q8-01';r='CLEAR';c=None;expected=0
    if choice=='bad_readability':r='YES'
    if choice=='bad_cause':c='definite model error'
    if choice=='missing_case':cid='absent'
    if choice in ('double_save','stale_revision'):
        state=s.rate(cid,r,c,revision=0);expected=1;rev=state['revision'] if choice=='double_save' else 0
    if choice=='changed_index':index.write_text(index.read_text()+' ')
    with pytest.raises(ValueError):s.rate(cid,r,c,revision=rev)
    with sqlite3.connect(s.path) as db:assert db.execute('SELECT COUNT(*) FROM answers').fetchone()[0]==expected


def test_foreign_source_or_historical_destination_is_rejected(tmp_path):
    report,index,folder=context(tmp_path);s=Q8ReviewStore(index,folder,report)
    changed=copy.deepcopy(report);changed['protocol']['changed_model']='different SHA'
    with pytest.raises(ValueError,match='inną wersją'):Q8ReviewStore(index,folder,changed)
    changed=copy.deepcopy(report);changed['scoring']['MT-DAY__MZ-DAY']['gt_rows'][0]['prediction']='different'
    with pytest.raises(ValueError,match='Predykcja'):Q8ReviewStore(index,folder,changed)
    for output in (index.parent/'reviews',Path(report['run_dir'])/'reviews'):
        with pytest.raises(ValueError,match='osobnego katalogu'):Q8ReviewStore(index,output,report)
        assert not output.exists()


@pytest.fixture
def review_ui(tmp_path,monkeypatch):
    import tkinter as tk
    import gc
    from auto_annotation_tool.gui.z4_e2e_results import E2EMeasurementPanel
    gc.collect();report,index,folder=context(tmp_path);before=copy.deepcopy(report)
    root=tk.Tk();root.withdraw();window=tk.Toplevel(root);window.geometry('1260x850');errors=[];root.report_callback_exception=lambda *a:errors.append(a)
    panel=E2EMeasurementPanel(window,tmp_path/'selection');panel.pack(fill='both',expand=True);panel.campaign=report
    def render(*args,**kwargs):
        assert kwargs.get('simple') is True
        return Image.new('RGB',(640,480),'navy'),Image.new('RGB',(240,55),'white'),'Wycinek modelu',{'inference_performed':False}
    monkeypatch.setattr('auto_annotation_tool.ranking.e2e_case_images.render_case',render)
    root.update();panel.start_q8_review(index,folder);root.update()
    yield root,window,panel,report,index,folder,monkeypatch
    assert report==before
    window.destroy();root.update();root.destroy();assert not errors


def test_one_or_two_choices_autosave_advance_undo_and_summary(review_ui):
    root,window,p,report,index,folder,patch=review_ui
    assert p.q8_rendered and p.scene_canvas.original_image and p.crop_canvas.original_image
    assert [b.cget('text') for b in p.q8_readability_buttons.values()]==list(Q8_READABILITY.values())
    assert [b.cget('text') for b in p.q8_cause_buttons.values()]==list(Q8_CAUSES.values())
    assert not p.signature_frame.winfo_ismapped() and not p.operator_entry.winfo_ismapped()
    assert all(str(b.cget('state'))=='disabled' for b in p.q8_cause_buttons.values())
    assert not p.q8_cause_label.winfo_ismapped()
    p.q8_readability_buttons['CLEAR'].invoke();root.update();assert p.q8_current=='Q8-02' and p.q8_store.summary()['rated']==1
    assert p.q8_cause_label.winfo_ismapped()
    p.q8_choose_cause('UNKNOWN');assert p.q8_store.summary()['rated']==1  # queued double click cannot rate next case
    p.q8_readability_buttons['DIFFICULT'].invoke();p.q8_cause_buttons['CHARACTERS'].invoke();root.update()
    assert p.q8_current=='Q8-03'
    p.q8_undo_button.invoke();root.update();assert p.q8_current=='Q8-02' and p.q8_store.summary()['rated']==1 and p.q8_readability is None
    for cid in ('Q8-02','Q8-03'):
        assert p.q8_current==cid;p.q8_readability_buttons['UNREADABLE'].invoke();p.q8_cause_buttons['IMAGE_QUALITY'].invoke();root.update()
    assert p.views.select()==str(p.q8_summary_frame) and p.q8_store.summary()['rated']==3
    p.q8_counts.selection_set('causes:IMAGE_QUALITY');p.q8_filter_examples();assert len(p.q8_examples.get_children())==2
    p.q8_examples.selection_set('Q8-02');p.q8_open_example();root.update()
    assert p.q8_current=='Q8-02' and p.q8_rendered and not p.q8_controls.winfo_ismapped()
    p.q8_undo_button.invoke();root.update();assert p.q8_current=='Q8-03' and p.q8_controls.winfo_ismapped()
    assert Q8ReviewStore(index,folder,report).summary()['rated']==2


def test_save_failure_keeps_current_case_and_render_failure_is_not_blank(review_ui):
    root,w,p,_,_,_,patch=review_ui
    def fail(*a,**kw):raise OSError('disk unavailable')
    patch.setattr(p.q8_store,'rate',fail);p.q8_readability_buttons['CLEAR'].invoke();p.q8_cause_buttons['UNKNOWN'].invoke();root.update()
    assert p.q8_current=='Q8-01' and 'Nie zapisano' in p.q8_notice.get() and p.q8_store.summary()['rated']==0
    patch.setattr('auto_annotation_tool.ranking.e2e_case_images.render_case',fail);p.q8_show_case('Q8-02');root.update()
    assert not p.q8_rendered and 'Nie można wyświetlić' in p.preview_note.get()
    assert any(p.scene_canvas.type(i)=='text' for i in p.scene_canvas.find_all())
    assert all(str(b.cget('state'))=='disabled' for b in p.q8_readability_buttons.values())


def test_constructor_failure_shows_error_instead_of_empty_window(tmp_path,monkeypatch):
    import tkinter as tk
    from tkinter import ttk
    from auto_annotation_tool.gui.z4_augmentation_evidence import open_saved_e2e
    from auto_annotation_tool.gui.z4_e2e_results import E2EMeasurementPanel
    def fail(self,parent,*a,**kw):ttk.Frame.__init__(self,parent);raise OSError('fixture read error')
    monkeypatch.setattr(E2EMeasurementPanel,'__init__',fail)
    root=tk.Tk();root.withdraw();w=open_saved_e2e(root,{'selection_dir':str(tmp_path),'source_run':str(tmp_path)})
    try:
        root.update();assert w.initialization_error=='fixture read error'
        assert any('Nie można otworzyć podglądu' in c.cget('text') for c in w.winfo_children())
    finally:w.destroy();root.destroy()


def test_starting_at_specific_case_advances_in_index_order_and_partial_summary_returns(review_ui):
    root,w,p,*_=review_ui
    p.q8_resume('Q8-02');p.q8_readability_buttons['CLEAR'].invoke();p.q8_cause_buttons['UNKNOWN'].invoke();root.update()
    assert p.q8_current=='Q8-03'
    p.views.select(p.q8_summary_frame);root.update();assert p.q8_resume_button.winfo_ismapped()
    p.q8_examples.selection_set('Q8-02');p.q8_open_example();root.update();assert p.q8_inspecting
    p.q8_resume_button.invoke();root.update();assert p.q8_current=='Q8-01' and p.q8_controls.winfo_ismapped()
