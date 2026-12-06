"""The existing browser: source switching, missing steps and a large preview."""
from types import SimpleNamespace as NS
from dataclasses import replace
from PIL import Image
from test_mobile_report_loading import host,native_root,pump,bundle
from test_mobile_image_path import sample_session
from auto_annotation_tool.ranking import mobile_tv_bbox_evidence as tv


def test_existing_browser_image_path_missing_result_zoom_and_source_switch(host,tmp_path,monkeypatch):
    browser=host.create();s=sample_session(tmp_path);b=bundle(host.rows[0]);s.bundle=NS(**{**b.__dict__,'manifest':s.bundle.manifest,'collection_session':s.bundle.collection_session})
    source=dict(session=s,originals={},selection={});browser._image_path_cache[b.source_archive_sha256]=source
    monkeypatch.setattr(tv,'read_image_path_step',lambda *args:Image.new('RGB',(640,480),'navy'))
    browser._show_report(host.rows[0],b);browser.notebook.select(browser.image_path_tab)
    pump(host.root,lambda:getattr(browser,'_image_path_image_ready',False))
    assert not browser.phone_note_text.master.winfo_ismapped() and not browser.source_strip.winfo_ismapped()
    assert browser.image_path_buttons['original'].cget('text')=='1. Oryginał\nBrak dowodu'
    pump(host.root,lambda:browser.image_path_canvas.winfo_height()>200)
    browser.image_path_buttons['original'].invoke();host.root.update();assert 'brak dowodu' in browser.image_path_caption.get().lower()
    assert browser.image_path_canvas.original_image is None
    browser.image_path_buttons['result'].invoke();host.root.update();assert 'Faktycznie narysowany tekst: brak dowodu' in browser.image_path_result.get('1.0','end')
    browser.image_path_buttons['camera'].invoke();pump(host.root,lambda:browser._image_path_image_ready)
    browser.image_path_enlarge.invoke();host.root.update();assert browser.image_path_preview.canvas.original_image.size==(640,480)
    browser.image_path_preview.destroy()
    oldtoken=browser._image_path_token;browser._show_report(host.rows[1],None);host.root.update()
    assert not browser._image_path_rows and browser._image_path_case is None
    assert browser.image_path_canvas.original_image is None and not browser.image_path_result.winfo_ismapped()
    image=Image.new('RGB',(8,8));browser._finish_image_path_image(oldtoken,{'label':'stale'},image,None)
    assert browser.image_path_canvas.original_image is None
    browser.notebook.select(0);host.root.update();assert browser.phone_note_text.master.winfo_ismapped() and browser.source_strip.winfo_ismapped()
