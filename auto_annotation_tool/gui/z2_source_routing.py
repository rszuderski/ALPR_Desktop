"""One-action source destinations, separate from the existing OK quality bit."""
from collections import Counter
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from ..config import CONFIG
from ..gt_pack import _atomic_write_json
from ..registry.source_purpose import current_store
from ..ranking import photo_reference as photo,source_routing,sorter_bridge


def _saved_bindings(host):
    run=getattr(host,'current_annotation_run_dir',None)
    path=Path(run)/'run_manifest.json' if run else None
    if not path or not path.is_file():return {},path,{}
    data=json.loads(path.read_text('utf-8-sig'))
    return data.get('source_sha_by_name',{}),path,data


def refresh_counts(host):
    label=getattr(host,'source_route_counts',None)
    if label is None:return
    bindings,path,manifest= _saved_bindings(host)
    # Large imported project pools already have verified identities in the
    # native ingest manifest; list counters must not re-read gigabytes in Tk.
    from ..campaign_manager import CAMPAIGN
    if CAMPAIGN.get_active_project_name():
        native=CAMPAIGN.load_ingest_manifest()
        if native.get('external_resource_import'):
            for row in native.get('selected_images',[]):
                bindings.setdefault(row['name'],row.get('source_identity_sha256') or row['content_sha256'])
    hashes=set();changed=False
    for ann in getattr(host,'current_annotations',[]):
        sha=getattr(ann,'_source_purpose_sha','') or bindings.get(ann.filename,'')
        if not sha:
            try:
                image=host._resolve_preview_image_path(ann)
                if image is not None:sha=photo.digest(image)
            except OSError:
                continue
            if sha:bindings[ann.filename]=sha;changed=True
        if sha:ann._source_purpose_sha=sha;hashes.add(sha)
    if changed and path and path.resolve().is_relative_to(Path(CONFIG.WORKSPACE_DIR).resolve()):
        manifest['source_sha_by_name']=bindings;_atomic_write_json(path,manifest)
    host._resource_destinations=current_store().destinations(hashes) if hashes else {}
    counts=Counter(host._resource_destinations.values())
    label.configure(text=f"Trening: {counts['train']} · Test: {counts['test']} · Sortownia: {counts['sorter']} · Odłożone: {counts['defer']} · Odrzucone: {counts['reject']}")


def route_selected(host, destination, *, negative=False):
    indices=host._get_selected_preview_actual_indices()
    if not indices and getattr(host,'current_preview_index',None) is not None:indices=[host.current_preview_index]
    if not indices:
        host._update_preview_edit_status('Najpierw wybierz fotografię lub serię fotografii.');return False
    annotations=[host.current_annotations[int(i)] for i in indices]
    try:
        policy=current_store();bindings,path,manifest=_saved_bindings(host);image_paths={}
        for ann in annotations:
            image=host._resolve_preview_image_path(ann)
            if image is None:raise ValueError('Nie znaleziono oryginalnej fotografii.')
            image_paths[ann.filename]=image
            sha=photo.digest(image);ann._source_purpose_sha=sha;bindings[ann.filename]=sha
            if destination=='test':policy.reserve([sha],track='Z2_RESERVED_TEST')
            if negative and host._get_plate_detections(ann):raise ValueError('Negatyw nie może mieć anotacji tablicy. Najpierw rozstrzygnij obiekty.')
            if destination=='train' and not host._preview_annotation_can_be_approved_for_export(ann):raise ValueError('Anotacja nie spełnia istniejących warunków OK. Popraw ją przed skierowaniem do treningu.')
        if destination in ('defer','reject'):
            for ann in annotations:policy.assign(ann._source_purpose_sha,destination)
            if destination=='reject':host._set_selected_preview_images_approved(False,actual_indices=indices,persist_immediately=True)
        else:
            material=source_routing.publish_z2_selection(annotations,destination=destination,workspace=CONFIG.WORKSPACE_DIR,negatives=[a.filename for a in annotations] if negative else [],image_paths=image_paths)
            if not negative:host._set_selected_preview_images_approved(True,actual_indices=indices,persist_immediately=True)
            host._last_routed_material=material.directory
            if destination=='sorter':
                project=source_routing.sorter_project(material,workspace=CONFIG.WORKSPACE_DIR)
                host._last_routed_sorter_project=project
                sorter_bridge.launch(project_path=project)
        if path and path.resolve().is_relative_to(Path(CONFIG.WORKSPACE_DIR).resolve()):
            manifest['source_sha_by_name']=bindings;_atomic_write_json(path,manifest)
        refresh_counts(host)
        names={'train':'treningu','test':'testu (trwała rezerwacja)','sorter':'Sortowni','defer':'odłożenia','reject':'odrzucenia'}
        host._update_preview_edit_status(f"Skierowano {len(annotations)} fotografii do {names[destination]}. Jakość anotacji i przeznaczenie źródła są zapisane oddzielnie.")
        if len(indices)==1:host._on_preview_next_shortcut()
        return True
    except (ValueError,OSError) as exc:
        refresh_counts(host);host._update_preview_edit_status(str(exc));return False


def install(host, parent):
    def view_features():
        from ..campaign_manager import CAMPAIGN
        from .resource_list_presentation import photo_index
        from .project_resource_import_ui import launch_sorter
        if not CAMPAIGN.get_active_project_name():
            host._update_preview_edit_status('Wybierz projekt Desktopu, aby przekazać zakres bez kopiowania fotografii.');return
        selected=host._get_selected_preview_actual_indices()
        if not selected and host.current_preview_index is not None:selected=[host.current_preview_index]
        rows=photo_index(host)
        hashes=[rows[host.current_annotations[int(i)].filename]['content_sha256'] for i in selected]
        if not hashes:return
        return launch_sorter(host,host.frame,source_sha256=hashes)
    host._view_selected_features_in_sorter=view_features
    host.preview_list_context_menu.add_command(label='Przegląd cech zaznaczonych w Sortowni…',command=view_features)
    menu=tk.Menu(host.preview_list_context_menu,tearoff=False)
    host.source_route_menu=menu
    host.preview_list_context_menu.add_cascade(label='Skieruj materiał',menu=menu)
    for label,role in [('Do treningu','train'),('Do zarezerwowanego testu','test'),('Do Sortowni','sorter')]:
        menu.add_command(label=label,command=lambda role=role:route_selected(host,role))
    menu.add_separator()
    menu.add_command(label='Potwierdź brak tablic → test',command=lambda:route_selected(host,'test',negative=True))
    menu.add_command(label='Odłóż',command=lambda:route_selected(host,'defer'))
    menu.add_command(label='Odrzuć',command=lambda:route_selected(host,'reject'))
    # Ctrl+Shift+F10 opens the native destination menu; ordinary Space remains
    # the quality approval action and never writes source destinations.
    def open_routing_menu(event):
        if not host._preview_shortcuts_enabled(event,allow_when_fullscreen=True):return None
        box=host.preview_listbox
        menu.tk_popup(box.winfo_rootx()+24,box.winfo_rooty()+24)
        return 'break'
    host.frame.bind_all('<Control-Shift-F10>',open_routing_menu,add='+')
    host.source_route_counts=ttk.Label(parent,text='Trening: 0 · Test: 0 · Sortownia: 0 · Odłożone: 0 · Odrzucone: 0',wraplength=550)
    # Counts stay available to the menu and list data, without canvas chrome.
    parent.bind('<Configure>',lambda e:host.source_route_counts.configure(wraplength=max(180,e.width-12)),add='+')
