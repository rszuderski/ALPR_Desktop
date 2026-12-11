"""Transient Z2 view preparation feedback and verified identity memoization."""
from pathlib import Path
import os,re
from tkinter import ttk


def verified_image_identity(host, path):
    """Reuse a verified SHA only while the same raster and manifest are unchanged."""
    from ..campaign_manager import CAMPAIGN
    if path is None:return ''
    path=Path(path)
    try:
        stat=path.stat()
        # The manifest path is resolved once per view, not once per table cell.
        project=CAMPAIGN.get_active_project_name()
        scope=(project,CAMPAIGN.get_current_iteration_num() if project else 0)
        context=getattr(host,'_view_identity_context',None)
        if not context or context[0]!=scope:
            context=(scope,CAMPAIGN.get_ingest_manifest_path())
            host._view_identity_context=context
        manifest_stat=context[1].stat() if context[1] else None
        stamp=(stat.st_size,stat.st_mtime_ns,
               (manifest_stat.st_mtime_ns,manifest_stat.st_size) if manifest_stat else None)
        key=(scope,str(path))
        cache=getattr(host,'_view_identity_cache',None)
        if cache is None:cache={};host._view_identity_cache=cache
        cached=cache.get(key)
        if cached and cached[0]==stamp:return cached[1]
        # Native fingerprint proofs already contain size/mtime/SHA. Reuse an
        # exact canonical-path hit without resolving project/index paths again
        # for every row. Aliases still come from the native manifest SHA map.
        indexes=getattr(CAMPAIGN,'_photograph_identity_indexes',{})
        native=indexes.get(str(context[1].parent.parent)) if context[1] else None
        aliases=getattr(CAMPAIGN,'_photograph_identity_aliases',{})
        proof=(native.data.get('path_cache',{}).get(os.path.normcase(str(path))) or {}) if native else {}
        digest=str(proof.get('sha256') or '')
        if (proof.get('size'),proof.get('mtime_ns'))==(stat.st_size,stat.st_mtime_ns) and re.fullmatch('[0-9a-f]{64}',digest) and aliases.get('stamp')==(str(context[1]),manifest_stat.st_mtime_ns):
            identity='img-sha256-'+aliases.get('by_sha',{}).get(digest,digest)
        else:identity=CAMPAIGN.photograph_identity_key(source_image_path=path)
        cache[key]=(stamp,identity)
        return identity
    except OSError:return ''


def begin(host):
    """Worker publishes plain state; only the Tk poll touches widgets."""
    state={'stage':'Odczyt zasobów i anotacji', 'done':None, 'total':None, 'active':True}
    host._view_loading_state=state
    shell=getattr(host,'_view_loading_shell',None)
    if shell is None:
        parent=host.preview_list_section
        shell=ttk.Frame(parent);host._view_loading_shell=shell
        host._view_loading_label=ttk.Label(shell,anchor='w')
        host._view_loading_label.pack(fill='x')
        host._view_loading_bar=ttk.Progressbar(shell,mode='indeterminate')
        host._view_loading_bar.pack(fill='x',pady=(2,4))
    shell.pack(fill='x',before=host.preview_list_frame)
    def poll():
        if getattr(host,'_view_loading_state',None) is not state:return
        done,total=state.get('done'),state.get('total')
        label=state['stage']
        bar=host._view_loading_bar
        if total:
            bar.stop();bar.configure(mode='determinate',maximum=total,value=done or 0)
            label+=f" · {done or 0}/{total} ({100*(done or 0)/total:.0f}%)"
        elif str(bar.cget('mode'))!='indeterminate':
            bar.configure(mode='indeterminate');bar.start(12)
        else:bar.start(12)
        host._view_loading_label.configure(text=label)
        if state['active']:shell.after(60,poll)
        else:bar.stop();shell.pack_forget()
    poll()


def progress(host,stage,done=None,total=None):
    state=getattr(host,'_view_loading_state',None)
    if state is not None:state.update(stage=stage,done=done,total=total)


def finish(host):
    state=getattr(host,'_view_loading_state',None)
    if state is not None:state['active']=False
