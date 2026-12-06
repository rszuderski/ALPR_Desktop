from pathlib import Path
import hashlib,io,zipfile,tkinter as tk
from PIL import Image
from test_final180_reference_aware import scored_report
from auto_annotation_tool.ranking import final180_mobile as mobile,photo_reference as photo
from auto_annotation_tool.gui import final180_tv as tv


def test_existing_f6_window_keeps_first_score_and_opens_hashed_display_pixels(tmp_path,monkeypatch):
    _,report=scored_report(tmp_path)
    image=Image.new('RGB',(80,100),'#123456');buffer=io.BytesIO();image.save(buffer,'JPEG');raw=buffer.getvalue()
    pixel=dict(entry='samples/frames/f6-display-synthetic.jpg',sha256=hashlib.sha256(raw).hexdigest())
    with zipfile.ZipFile(report['source_archive_path'],'a') as archive:archive.writestr(pixel['entry'],raw)
    report['source_archive_sha256']=photo.digest(report['source_archive_path']);before=report['source_archive_sha256']
    report['rows'][0]['display_result']=dict(status='MEASURED',reason='',source_pixel_evidence=pixel,
        plates=[dict(plate_id='p',text_state='FULL_TEXT',gt_text='TEST',displayed_texts=['TEST'],outcome='EXACT',time_to_terminal_read_ms=59,confirmed_consensus_texts=['TEST'],time_to_confirmed_consensus_ms=259)])
    report['display_evidence']=dict(summary=dict(measured_exposures=1,planned_exposures=3,unknown_exposures=2),rows=[],draws=[],contexts=[])
    output=mobile.export_report(report,tmp_path/'results');root=tk.Tk();root.withdraw();errors=[];root.report_callback_exception=lambda *a:errors.append(a)
    panel=tv.FinalResultsWindow(root,output);panel.window.withdraw()
    try:
        panel.tree.selection_set('e0001');panel.select();root.update()
        assert 'TESX' in panel.details.get('1.0','end') and 'EXACT' in panel.details.get('1.0','end')
        assert 'Potwierdzony konsensus:' in panel.details.get('1.0','end') and '259 ms' in panel.details.get('1.0','end')
        window=panel.show_display_evidence();root.update();assert window._source_pixel_sha==pixel['sha256'];window.destroy()
        denied=[];monkeypatch.setattr(tv.messagebox,'showerror',lambda *a,**kw:denied.append(a))
        panel.rows['e0001']['display_result']['source_pixel_evidence']['sha256']='0'*64
        assert panel.show_display_evidence() is None and denied
        assert panel.report['summary']['conditional_mz_cer']['value']==.25
        assert photo.digest(report['source_archive_path'])==before
        assert not errors
    finally:panel.window.destroy();root.destroy()
