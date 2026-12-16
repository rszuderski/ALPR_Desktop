"""PZ2 layout: one configuration column, one results area, existing controls."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk,font

from .form_scroll import FormScroll


def get(host):return getattr(host,'_pz2_design',None)


def refresh(host):
    view=get(host)
    if view:view.refresh()


def theme(host):
    view=get(host)
    if view:view.theme()


def quality(host):
    view=get(host)
    if view:view.quality()


def recommendation(host):
    view=get(host)
    if view:view.recommendation()


def model_identity(host):
    view=get(host)
    if view:view.model_identity()


def build_results(host):
    host.right_nb=ttk.Notebook(host.right)
    host.right_nb.pack(fill='both',expand=True)
    host.hist_tab=ttk.Frame(host.right_nb)
    host.ranking_tab=ttk.Frame(host.right_nb)
    host.monitor_tab=ttk.Frame(host.right_nb,padding=12)
    host.right_nb.add(host.hist_tab,text='Historia treningów')
    host.right_nb.add(host.ranking_tab,text='Ranking')
    host.right_nb.add(host.monitor_tab,text='Monitorowanie treningu')
    host._step4_ranking_tab_visible=True
    host.right_nb.bind('<<NotebookTabChanged>>',host._sync_step4_analysis_nav_buttons)
    host.monitor_tab.columnconfigure(0,weight=1);host.monitor_tab.rowconfigure(0,weight=1)
    canvas=host._pz2_monitor_canvas=tk.Canvas(host.monitor_tab,highlightthickness=0,bd=0,
        bg=host.app.palette.get('panel','#252526'))
    canvas.grid(row=0,column=0,sticky='nsew')
    bar=ttk.Scrollbar(host.monitor_tab,orient='vertical',command=canvas.yview)
    bar.grid(row=0,column=1,sticky='ns');canvas.configure(yscrollcommand=bar.set)
    host._pz2_monitor_body=ttk.Frame(canvas)
    item=canvas.create_window(0,0,window=host._pz2_monitor_body,anchor='nw')
    canvas.bind('<Configure>',lambda e:canvas.itemconfigure(item,width=e.width))
    host._pz2_monitor_body.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
    host._pz2_monitor_scroll=FormScroll(host._pz2_monitor_body,canvas)
    host._pz2_monitor_empty=ttk.Label(host._pz2_monitor_body,text='Czekam na start…',style='PanelMuted.TLabel')
    host._pz2_monitor_empty.pack(anchor='w',pady=8)


def install(host):
    host._pz2_design=TrainingDesign(host)
    return host._pz2_design


class TrainingDesign:
    def __init__(self,host):
        self.host=host;self.closed=False;self.pending=None;self.history_pending=None;self.was_running=False
        self.scale=host.frame.winfo_fpixels('1i')/96
        self.gap=max(6,round(8*self.scale));self.pad=max(10,round(12*self.scale))
        self.fonts=[];self._pane_width=None
        host._train_left_content_inset=self.pad
        host._train_left_content_max_width=10000
        host._train_left_section_gap=self.pad
        host.train_left_settings_col.pack_configure(pady=(0,self.pad))
        host.train_dataset_section_frame.configure(style='PZ2.Section.TLabelframe',padding=(0,8,0,0))
        dynamic=getattr(host,'_dynamic_mz_panel',None)
        if dynamic:dynamic.frame.configure(style='PZ2.Section.TLabelframe',padding=(0,8,0,8))
        host.dataset_variant_row.configure(highlightthickness=0)
        host.dataset_variant_row.pack_configure(pady=(0,4))
        host.dataset_variant_combo.pack_configure(padx=0,pady=0)
        host.train_dataset_quality_title_row.grid_remove()
        host.train_dataset_quality_shell.configure(highlightthickness=0)
        host.train_dataset_quality_shell.pack_configure(pady=(4,self.gap))
        host.train_dataset_quality_grid.pack_configure(padx=0,pady=0)
        host.train_base_shell.configure(highlightthickness=0)
        host.train_base_shell.pack_configure(pady=(self.pad,self.pad))
        for w in (host.train_base_title_lbl,host.training_model_choice_row,host.train_base_summary_shell):w.pack_configure(padx=0)
        host.train_base_title_lbl.pack_configure(pady=(0,self.gap))
        host.train_base_summary_shell.configure(highlightthickness=0)
        host.train_base_summary_shell.pack_configure(pady=(0,0))
        for _,cell,_ in host.train_base_summary_cells:cell.grid_remove()
        self.model_caption=ttk.Label(host.train_base_summary_shell,justify='left',wraplength=360,style='PanelMuted.TLabel')
        self.model_caption.grid(row=0,column=0,columnspan=2,sticky='ew')
        from .z4_pz1_help import Hint
        self.model_hint=Hint(host.train_base_summary_shell,host,'tr_train_base',command=self.model_help,tip_text='Model startowy treningu')
        self.model_hint.grid(row=0,column=2,sticky='ne',padx=(8,0))
        host.train_recommendation_table_shell.configure(highlightthickness=0)
        host.train_recommendation_table_shell.pack_configure(pady=(0,self.pad))
        host.train_recommendation_grid.pack_configure(padx=0,pady=0)
        host.train_recommendation_title_row.grid_configure(padx=0,pady=(0,self.gap))
        host.train_recommendation_title_label.configure(padx=0,pady=0)
        host.btn_apply_training_recommendation.grid_configure(row=1,column=0,sticky='w',padx=0,pady=(self.gap,0))
        host.btn_apply_training_recommendation.configure(width=0)
        host.train_recommendation_hardware_label.configure(padx=0,pady=0)
        host.train_recommendation_hardware_label.grid_configure(padx=0,pady=(0,self.gap))
        host.train_recommendation_hardware_label.grid_remove()
        host.train_recommendation_cards_grid.grid_configure(padx=0,pady=(0,0))
        for i,row in enumerate(host._train_recommendation_cells):
            card=row['card'];card.configure(highlightthickness=0,padx=0,pady=0)
            card.grid_configure(padx=(0,self.gap) if i%2==0 else (self.gap,0),pady=(0,self.gap))
            row['key'].grid_configure(row=0,column=0,columnspan=2,sticky='w')
            row['editor_host'].grid_configure(row=1,column=0,columnspan=2,sticky='ew',padx=0,pady=(4,0))
            row['editor_host'].columnconfigure(0,weight=0);row['editor_host'].columnconfigure(1,weight=1);row['editor_host'].columnconfigure(2,weight=0)
            row['editor'].grid_configure(sticky='ew',padx=0)
            row['editor'].configure(justify='right',width=9)
            row['recommended'].grid_configure(row=2,column=0,columnspan=2,sticky='w',pady=(3,0))
            row['recommended'].grid_remove()
        host.train_start_gate_shell.configure(highlightthickness=0)
        host.train_start_gate_shell.grid_configure(pady=(self.gap,0))
        host.train_start_gate_title_lbl.grid_remove()
        host.train_start_gate_header.pack_configure(padx=self.pad,pady=(self.gap,4))
        host.train_start_gate_status_lbl.grid_configure(column=0,sticky='w',padx=0)
        host.train_start_gate_hint_lbl.pack_configure(padx=self.pad,pady=(0,self.gap))
        host.btn_step4_start_train_frame.pack_configure(padx=self.pad,pady=(0,self.pad))
        host.btn_step4_start_train_pulse_frame.configure(highlightthickness=0)
        host.btn_step4_start_train_pulse_frame.grid_configure(row=0,column=0,columnspan=2,sticky='ew')
        host.btn_pause_train.grid_configure(row=1,column=0,sticky='ew',padx=(0,4),pady=(self.gap,0))
        host.btn_stop_train.grid_configure(row=1,column=1,sticky='ew',padx=(4,0),pady=(self.gap,0))
        host.btn_step4_start_train_frame.columnconfigure(0,weight=1,uniform='control')
        host.btn_step4_start_train_frame.columnconfigure(1,weight=1,uniform='control')
        host.training_monitor.header.pack_forget()
        for w in (host.train_epoch_progress_hint_lbl,host.train_progress_hint_lbl):w.pack_forget()
        host._pz2_monitor_scroll.attach()
        self.form_scroll=FormScroll(host.train_left_settings_col,host.train_left_canvas)
        host.train_pane.bind('<Configure>',self.pane_resize,add='+')
        host.train_left_canvas.bind('<Configure>',self.fit,add='+')
        host.tree.bind('<Configure>',self.fit_history,add='+')
        host.tree.bind('<<ThemeChanged>>',self.fit_history,add='+')
        host.tree.bind('<<TreeviewSelect>>',lambda _:self.selection(),add='+')
        host.frame.bind('<Destroy>',self.destroy,add='+')
        self.theme();self.refresh();self.history_loaded();self.model_identity()

    def destroy(self,event):
        if event.widget is self.host.frame:
            self.closed=True
            for value in (self.pending,self.history_pending):
                if value:
                    try:self.host.frame.after_cancel(value)
                    except tk.TclError:pass

    def pane_resize(self,event=None):
        h=self.host;total=h.train_pane.winfo_width()
        if total<600 or self.closed:return
        # A resize preserves the operator's last sash width. The initial width
        # is task-sized; increasing the window gives space to the result table.
        if self._pane_width is None:
            desired=min(round(460*self.scale),round(total*.40))
        else:desired=h.train_pane.sashpos(0)
        minimum=min(round(400*self.scale),round(total*.45))
        maximum=max(minimum,total-round(470*self.scale))
        h.train_pane.sashpos(0,max(minimum,min(desired,maximum)))
        self._pane_width=total;h._train_pane_layout_initialized=True

    def fit(self,event=None):
        if self.closed:return
        if self.pending:self.host.frame.after_cancel(self.pending)
        self.pending=self.host.frame.after_idle(self._fit)

    def _fit(self):
        self.pending=None
        if self.closed:return
        h=self.host;width=max(120,h.train_left_canvas.winfo_width()-2*self.pad-8)
        for label in (h.train_base_title_lbl,h.train_recommendation_title_label,h.train_recommendation_hardware_label):label.configure(wraplength=width)
        self.model_caption.configure(wraplength=max(140,width-self.model_hint.winfo_reqwidth()-self.gap))
        title_width=font.Font(root=h.frame,font=h.train_recommendation_title_label.cget('font')).measure(h.train_recommendation_title_label.cget('text'))
        inline=width>=title_width+h.btn_apply_training_recommendation.winfo_reqwidth()+self.gap
        h.train_recommendation_title_label.grid_configure(columnspan=1 if inline else 2)
        h.btn_apply_training_recommendation.grid_configure(row=0 if inline else 1,column=1 if inline else 0,
            columnspan=1 if inline else 2,sticky='e' if inline else 'w',padx=(self.gap,0) if inline else 0,pady=0 if inline else (self.gap,0))
        for row in h._train_recommendation_cells:
            for key in ('key','recommended'):row[key].configure(wraplength=max(100,width//2-self.gap))
        for label in (h.train_start_gate_hint_lbl,):label.configure(wraplength=max(120,h.left.winfo_width()-2*self.pad-10))
        self.quality()

    def model_identity(self):
        h=self.host;values=h.train_base_summary_values
        self.model_caption.configure(text=' · '.join(str(values[k].cget('text')) for k in ('selected','origin')))
        h.train_base_identity_lbl.pack_forget()
        self._fill_model_help()

    def _fill_model_help(self):
        window=getattr(self,'model_info_window',None)
        if window is None or not window.winfo_exists():return
        h=self.host;text=self.model_info_text
        text.configure(state='normal',font=self.body_font,bg=h.app.palette.get('panel','#252526'),fg=h.app.palette.get('fg','#eee'))
        text.delete('1.0','end');text.insert('1.0',self.model_caption.cget('text')+'\n\n'+str(h.train_base_identity_lbl.cget('text') or ''))
        text.configure(state='disabled')

    def model_help(self):
        h=self.host;old=getattr(self,'model_info_window',None)
        if old is not None and old.winfo_exists():self._fill_model_help();old.lift();return
        window=self.model_info_window=tk.Toplevel(h.frame);window.title('Model startowy treningu')
        window.columnconfigure(0,weight=1);window.rowconfigure(0,weight=1)
        body=ttk.Frame(window,padding=12);body.grid(row=0,column=0,sticky='nsew')
        body.columnconfigure(0,weight=1);body.rowconfigure(0,weight=1)
        text=tk.Text(body,wrap='word',font=self.body_font,bd=0,highlightthickness=0,
            bg=h.app.palette.get('panel','#252526'),fg=h.app.palette.get('fg','#eee'))
        text.grid(row=0,column=0,sticky='nsew')
        self.model_info_text=text
        bar=ttk.Scrollbar(body,command=text.yview);bar.grid(row=0,column=1,sticky='ns');text.configure(yscrollcommand=bar.set)
        text.insert('1.0',self.model_caption.cget('text')+'\n\n'+str(h.train_base_identity_lbl.cget('text') or ''))
        text.configure(state='disabled')
        ttk.Button(window,text='Zamknij',command=window.destroy,width=16).grid(row=1,column=0,sticky='e',padx=12,pady=12)
        window.bind('<Escape>',lambda e:window.destroy())
        from .z4_dialog_geometry import fit_dialog
        fit_dialog(window,h.frame.winfo_toplevel(),width=640,height=350,scale=True)
        text.focus_set()

    def quality(self):
        h=self.host;p=h.app.palette;bg=p.get('panel','#252526');fg=p.get('fg','#eee');muted=p.get('muted',fg)
        for widget in (h.train_dataset_quality_shell,h.train_dataset_quality_grid):widget.configure(bg=bg,highlightthickness=0)
        h.train_dataset_quality_title_row.grid_remove()
        rows=getattr(h,'_train_dataset_quality_row_widgets',[])
        for row in rows:
            row['key'].configure(bg=bg,fg=muted,font=self.body_font,padx=0,pady=3)
            row['value'].configure(bg=bg,font=self.body_font,padx=0,pady=3)
            if not row['key'].cget('text') and not row['value'].cget('text'):
                row['key'].grid_remove();row['value'].grid_remove();continue
            if row['key'].cget('text')=='Wybór':
                row['key'].grid_remove();row['value'].grid_configure(column=0,columnspan=2)
            else:
                row['value'].grid_configure(column=1,columnspan=1,padx=(self.gap,0))
        width=max(100,h.train_dataset_quality_grid.winfo_width()-110)
        for row in rows:row['value'].configure(wraplength=width if row['key'].cget('text')!='Wybór' else width+100)
        if h._character_class_distribution_button_visible:h.btn_character_class_distribution.pack_configure(fill='none',anchor='w',pady=(4,8))

    def recommendation(self):
        h=self.host;p=h.app.palette;bg=p.get('panel','#252526')
        for w in (h.train_recommendation_table_shell,h.train_recommendation_grid,h.train_recommendation_title_row,h.train_recommendation_cards_grid):w.configure(bg=bg,highlightthickness=0)
        for row in h._train_recommendation_cells:
            for key in ('card','editor_host','key','recommended'):row[key].configure(bg=bg)
            row['key'].configure(font=self.body_font)
            row['recommended'].configure(font=self.body_font)

    def theme(self):
        h=self.host;p=h.app.palette;bg=p.get('panel','#252526');fg=p.get('fg','#eee')
        style=ttk.Style(h.frame)
        self.body_font=style.lookup('TLabel','font') or 'TkDefaultFont'
        title=font.Font(root=h.frame,font=self.body_font);title.configure(weight='bold');self.fonts=[title]
        style.configure('PZ2.Section.TLabelframe',background=bg,borderwidth=0,relief='flat')
        style.configure('PZ2.Section.TLabelframe.Label',background=bg,foreground=fg,font=title)
        h.left.configure(style='PZ2.Section.TLabelframe')
        h.train_dataset_section_frame.configure(style='PZ2.Section.TLabelframe')
        for w in (h.train_base_shell,h.train_base_summary_shell,h.dataset_variant_row):w.configure(bg=bg,highlightthickness=0)
        for w in (h.train_base_title_lbl,h.train_recommendation_title_label):w.configure(font=title,bg=bg,fg=fg)
        for _,w,kind in h.train_base_summary_cells:w.configure(bg=bg,font=self.body_font,fg=p.get('muted',fg) if kind=='key' else fg,padx=0,pady=2)
        h.train_base_summary_shell.grid_columnconfigure(0,minsize=96)
        h._pz2_monitor_canvas.configure(bg=bg)
        self.quality();self.recommendation()
        self._fill_model_help()
        self.fit()

    def refresh(self):
        if self.closed:return
        h=self.host
        custom=h._is_custom_base_model_key(h.base_model_var.get())
        if not custom:h.custom_row.pack_forget()
        elif h.custom_row.winfo_manager():h.custom_row.pack_configure(padx=0,pady=(0,self.gap))
        panel=h.app.palette.get('panel','#252526')
        for fold in (h.ft_protocol_frame,getattr(h,'augmentation_fold',None)):
            if fold:
                fold.configure(bg=panel,highlightthickness=0)
                fold.header.configure(bg=panel,highlightthickness=0)
        for widget in self.form_scroll.owner.winfo_children():
            # Existing form handlers set takefocus=0; restore normal keyboard use.
            self._focusable(widget)
        self.form_scroll.attach();h._pz2_monitor_scroll.attach()
        busy=bool(getattr(h,'_training_start_in_progress',False) or getattr(h.trainer,'is_training',False))
        if busy and not self.was_running:h.right_nb.select(h.monitor_tab)
        self.was_running=busy
        if h.training_monitor.winfo_manager():h._pz2_monitor_empty.pack_forget()
        elif not h._pz2_monitor_empty.winfo_manager():h._pz2_monitor_empty.pack(anchor='w',pady=8)
        h.training_monitor.header.pack_forget()
        self.fit()

    def _focusable(self,w):
        if w.winfo_class() in ('TButton','TCheckbutton','TRadiobutton','TSpinbox','TCombobox','TEntry'):w.configure(takefocus=True)
        for child in w.winfo_children():self._focusable(child)

    def history_loaded(self):
        self.all_rows=list(self.host.tree.get_children())
        self.filter_history();self.fit_history()

    def filter_history(self,*_):
        if self.closed:return
        h=self.host;query=h.history_filter_var.get().casefold().strip();visible=[]
        for iid in getattr(self,'all_rows',[]):
            if not h.tree.exists(iid):continue
            run=(h._history_row_refs.get(iid) or {}).get('run')
            text=' '.join(map(str,h.tree.item(iid,'values')))+' '+str(getattr(run,'name',''))
            if query in text.casefold():h.tree.move(iid,'','end');visible.append(iid)
            else:h.tree.detach(iid)
        h.tree.selection_set([iid for iid in h.tree.selection() if iid in visible])
        h.history_count.configure(text=f'{len(visible)} / {len(getattr(self,"all_rows",[]))}')
        self.selection()

    def selection(self):
        h=self.host;selected=h.tree.selection()
        if not selected:h.history_selection.pack_forget();return
        iid=selected[0];values=h.tree.item(iid,'values')
        shown=tuple(h.tree['displaycolumns'])
        missing=[] if '#all' in shown else [f'{key}: {values[index]}' for key,index in (('Run',3),('Dataset',2)) if key not in shown]
        if not missing:h.history_selection.pack_forget();return
        h.history_selection.configure(text=' · '.join(missing),wraplength=max(200,h.tree.winfo_width()-12))
        h.history_selection.pack(fill='x',pady=(0,8),before=h._pz2_history_actions)

    def fit_history(self,event=None):
        if self.closed:return
        if self.history_pending:self.host.frame.after_cancel(self.history_pending)
        self.history_pending=self.host.frame.after_idle(self._fit_history)

    def _fit_history(self):
        self.history_pending=None
        if self.closed:return
        h=self.host;tree=h.tree;available=tree.winfo_width()-4
        if available<100:return
        from .z4_training_runtime import _fit_history_columns
        _fit_history_columns(h)
        columns=list(tree['columns']);check=tree.column('#0','minwidth')
        for key in ('Run','Dataset'):
            if sum(tree.column(c,'minwidth') for c in columns)+check>available:columns.remove(key)
        if tuple(tree['displaycolumns'])!=tuple(columns):tree.configure(displaycolumns=columns)
        self.selection()
        buttons=h._pz2_history_buttons
        need=max(b.winfo_reqwidth() for b in buttons)
        cols=4 if h._pz2_history_actions.winfo_width()>=4*need+3*self.gap else 2
        for i,b in enumerate(buttons):b.grid_configure(row=i//cols,column=i%cols,padx=(0,self.gap),pady=(0,self.gap if i//cols==0 and cols==2 else 0))
        for i in range(4):h._pz2_history_actions.columnconfigure(i,minsize=need+self.gap if i<cols else 0,weight=0,uniform='actions' if i<cols else '')
