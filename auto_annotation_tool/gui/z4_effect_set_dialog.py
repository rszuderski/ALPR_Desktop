"""PZ2's transactional share selection over the existing PZ1 profile library."""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal,InvalidOperation
from pathlib import Path
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk,filedialog,messagebox,font

from PIL import Image,ImageTk,ImageDraw

from ..training import pz1_effect_sets as sets
from ..training.dataset_augmentation import augmentation_profile_from_mapping,iter_augmentation_preset_files,get_augmentation_presets_dir
from ..training.plate_scene_profile import current_scene,scene_record
from .form_scroll import FormScroll
from .z4_dialog_geometry import fit_dialog
from .z4_preset_preview import fit
from .z4_pz1_help import decorate

TITLE='Wygląd nowych tablic'
HELP=('Wyniki modelu wskazują, które znaki dodać. Profil określa wygląd całej nowej tablicy. '
      'Możesz połączyć kilka efektów w jednym profilu albo wybierać różne profile dla kolejnych obrazów.')


class EffectSetDialog:
    def __init__(self,panel,*,preview=False):
        self.panel=panel;self.host=panel.host;self.app=panel.app
        self.window=w=tk.Toplevel(panel.frame);w.title(TITLE);w.transient(panel.frame.winfo_toplevel())
        self.draft=sets.Draft(panel.effect_set);self.result=None;self.closed=False;self.generator=None
        self.preview_only=preview
        self.entries={};self.selected=0;self.cards=[];self.photos=[];self.queue=queue.Queue();self.generation=0
        self.preview_index=0;self.preview_round=0;self.rendered=[];self.extra=set(getattr(self.host,'_pz1_effect_files',set()))
        self.preview_source='selection'
        self.preview_cancel=threading.Event()
        self.row_buttons={};self.thumb_cache={};self.row_photos=[];self.preview_profiles=[]
        self.active_profile=None
        self.saved_path=None;self.name=tk.StringVar(w,value=self.draft.name);self.query=tk.StringVar(w)
        self.annotations=tk.BooleanVar(w,value=False);self.ready=False;self.share_vars=[]
        shell=ttk.Frame(w,padding=12);shell.pack(fill='both',expand=True)
        shell.columnconfigure(0,weight=1);shell.rowconfigure(1,weight=1)
        top=ttk.Frame(shell);top.grid(row=0,column=0,sticky='ew',pady=(0,8));top.columnconfigure(1,weight=1)
        ttk.Label(top,text='Szukaj:').grid(row=0,column=0,sticky='w',padx=(0,8))
        ttk.Entry(top,textvariable=self.query,width=1).grid(row=0,column=1,sticky='ew')
        decorate(ttk.Button(top,text='Wczytaj profil…',command=self.import_profile),'pick',self.app).grid(row=0,column=2,padx=(8,0))
        self.middle=ttk.Frame(shell);self.middle.grid(row=1,column=0,sticky='nsew')
        self.middle.columnconfigure(0,weight=1,uniform='sections');self.middle.columnconfigure(1,weight=1,uniform='sections');self.middle.rowconfigure(0,weight=1)
        left=ttk.Frame(self.middle);left.grid(row=0,column=0,sticky='nsew',padx=(0,12));left.columnconfigure(0,weight=1);left.rowconfigure(1,weight=1)
        ttk.Label(left,text='Profile PZ1',font=('Segoe UI Semibold',10)).grid(row=0,column=0,sticky='w',pady=(0,6))
        self.library=ttk.Treeview(left,columns=('name','source'),show='headings',selectmode='browse',height=9)
        self.library.heading('name',text='Nazwa',anchor='w');self.library.heading('source',text='Źródło',anchor='w')
        self.library.column('name',width=270,minwidth=130);self.library.column('source',width=145,minwidth=85)
        self.library.grid(row=1,column=0,sticky='nsew')
        sb=ttk.Scrollbar(left,orient='vertical',command=self.library.yview);sb.grid(row=1,column=1,sticky='ns');self.library.configure(yscrollcommand=sb.set)
        self.library.bind('<<TreeviewSelect>>',self.library_selected);self.library.bind('<Double-Button-1>',lambda e:self.add_selected())
        buttons=ttk.Frame(left);buttons.grid(row=2,column=0,sticky='ew',pady=(8,0))
        for i,(text,command) in enumerate((('Dodaj',self.add_selected),('Utwórz profil…',lambda:self.edit(create=True)),('Edytuj…',self.edit))):
            buttons.columnconfigure(2*i,weight=1,uniform='library_actions')
            buttons.columnconfigure(2*i+1,minsize=8 if i<2 else 0)
            ttk.Button(buttons,text=text,command=command).grid(row=0,column=2*i,sticky='ew')
        right=ttk.Frame(self.middle);right.grid(row=0,column=1,sticky='nsew');right.columnconfigure(0,weight=1);right.rowconfigure(1,weight=1)
        title=ttk.Frame(right);title.grid(row=0,column=0,sticky='ew',pady=(0,6));title.columnconfigure(1,weight=1)
        ttk.Label(title,text='Zestaw:').grid(row=0,column=0,padx=(0,8));ttk.Entry(title,textvariable=self.name,width=1).grid(row=0,column=1,sticky='ew')
        self.selected_canvas=tk.Canvas(right,highlightthickness=0,width=1,height=180,bg=self.app.palette['bg'])
        self.selected_canvas.grid(row=1,column=0,sticky='nsew')
        self.rows=ttk.Frame(self.selected_canvas);self.rows.columnconfigure(1,weight=1)
        self.row_window=self.selected_canvas.create_window(0,0,window=self.rows,anchor='nw')
        self.rows.bind('<Configure>',lambda e:self.selected_canvas.configure(scrollregion=self.selected_canvas.bbox('all')))
        self.selected_canvas.bind('<Configure>',lambda e:self.selected_canvas.itemconfigure(self.row_window,width=e.width))
        scroll=ttk.Scrollbar(right,orient='vertical',command=self.selected_canvas.yview);scroll.grid(row=1,column=1,sticky='ns');self.selected_canvas.configure(yscrollcommand=scroll.set)
        self.form_scroll=FormScroll(self.rows,self.selected_canvas)
        self.form_scroll.attach(self.selected_canvas)
        line=ttk.Frame(right);line.grid(row=2,column=0,sticky='ew',pady=(8,0));line.columnconfigure(0,weight=1)
        self.sum=ttk.Label(line);self.sum.grid(row=0,column=0,sticky='w')
        self.equal_button=ttk.Button(line,text='Podziel po równo',command=self.equal);self.equal_button.grid(row=0,column=1,sticky='e')
        previews=ttk.Frame(shell);previews.grid(row=2,column=0,sticky='ew',pady=(12,0));previews.columnconfigure(1,weight=1)
        ttk.Label(previews,text='Podgląd',font=('Segoe UI Semibold',10)).grid(row=0,column=0,sticky='w')
        controls=ttk.Frame(previews);controls.grid(row=0,column=1,sticky='e')
        self.previous=ttk.Button(controls,text='Poprzednie',command=lambda:self.page(-3));self.previous.pack(side='left',padx=(0,8))
        self.next=ttk.Button(controls,text='Następne',command=lambda:self.page(3));self.next.pack(side='left',padx=(0,8))
        self.shuffle=ttk.Button(controls,text='Pokaż inne próbki',command=self.reroll);self.shuffle.pack(side='left',padx=(0,12))
        ttk.Checkbutton(controls,text='Ramki znaków',variable=self.annotations,command=self.paint).pack(side='left')
        self.preview_frame=ttk.Frame(shell);self.preview_frame.grid(row=3,column=0,sticky='ew',pady=(8,0))
        for i in range(4):
            self.preview_frame.columnconfigure(2*i,weight=1,uniform='images')
            self.preview_frame.columnconfigure(2*i+1,minsize=8 if i<3 else 0)
            cell=ttk.Frame(self.preview_frame);cell.grid(row=0,column=2*i,sticky='nsew')
            cell.columnconfigure(0,weight=1)
            label=ttk.Label(cell,anchor='center',wraplength=230);label.grid(row=0,column=0,sticky='ew')
            label.bind('<Configure>',lambda e,label=label:label.configure(wraplength=max(60,e.width)))
            canvas=tk.Canvas(cell,height=100,width=1,highlightthickness=0,bg=self.app.palette['bg']);canvas.grid(row=1,column=0,sticky='ew')
            canvas.bind('<Configure>',lambda e:self.paint())
            self.cards.append((label,canvas))
        self.notice=ttk.Label(shell,text='Przygotowywanie podglądu PZ1…',wraplength=1000,justify='left')
        self.notice.grid(row=4,column=0,sticky='ew',pady=(8,8))
        footer=ttk.Frame(shell);footer.grid(row=5,column=0,sticky='ew');footer.columnconfigure(2,weight=1)
        ttk.Button(footer,text='Wczytaj zestaw…',command=self.load_set).grid(row=0,column=0,padx=(0,8))
        ttk.Button(footer,text='Zapisz zestaw…',command=self.save_set).grid(row=0,column=1)
        self.cancel=ttk.Button(footer,text='Anuluj',command=self.close);self.cancel.grid(row=0,column=3,sticky='ew')
        self.apply=ttk.Button(footer,text='Zastosuj',command=self.accept,style='Accent.TButton');self.apply.grid(row=0,column=5,sticky='ew')
        footer.columnconfigure(3,uniform='actions');footer.columnconfigure(4,minsize=8);footer.columnconfigure(5,uniform='actions')
        self.query.trace_add('write',lambda *_:self.populate())
        self.window.protocol('WM_DELETE_WINDOW',self.close);w.bind('<Escape>',lambda e:self.close())
        if preview:
            top.grid_remove();self.middle.grid_remove();shell.rowconfigure(1,weight=0)
            for child in footer.grid_slaves():
                if child not in (self.cancel,):child.grid_remove()
            self.cancel.configure(text='Zamknij')
            footer.columnconfigure(3,uniform='');footer.columnconfigure(5,uniform='')
            self.cancel.grid_configure(column=5)
        fit_dialog(w,panel.frame.winfo_toplevel(),width=1140,height=360 if preview else 740,scale=True)
        w.grab_set()
        self.refresh_rows();self.start_preview();self.poll_id=w.after(40,self.poll)

    def start_preview(self):
        from .synthetic_plate_generator import open_plate_generator,default_plan_config
        try:
            current=getattr(self.host,'_procedural_plate_window',None)
            if current is not None and current.winfo_exists():raise ValueError('Zamknij bieżący edytor PZ1 przed otwarciem kolejnego podglądu.')
            recipe=self.panel.override or (self.panel.info or {}).get('recipe') or default_plan_config(self.host)
            # A hidden instance of the existing generator owns its camera,
            # buffers and GL thread. No dataset or number reservation is made.
            self.generator=open_plate_generator(self.host,initial_config=recipe,direct_preset=True)
            self.generator._direct_editor_parent=self.window
            self.generator._preset_saved_callback=lambda path:setattr(self,'saved_path',Path(path))
            if not self.preview_only:self.reload_library()
        except Exception as exc:self.notice.configure(text=str(exc))

    def reload_library(self):
        if not self.generator:return
        paths=list(dict.fromkeys([*iter_augmentation_preset_files('char'),*self.extra,*getattr(self.host,'_pz1_effect_files',set())]))
        def load():
            values=[sets.clean_profile()];errors=[]
            for path in paths:
                try:values.append(sets.load_profile(path))
                except Exception as exc:errors.append(f'{Path(path).name}: {exc}')
            self.queue.put(('library',values,errors))
        self.generator.worker.submit(load)

    def populate(self):
        self.library.delete(*self.library.get_children())
        query=self.query.get().strip().casefold()
        for key,p in self.entries.items():
            if query not in (p['name']+' '+p['origin']).casefold():continue
            source='Wbudowany' if p['origin'].startswith('builtin:') else Path(p['origin']).name+' · '+p['id'][-6:]
            self.library.insert('',tk.END,iid=key,values=(p['name'],source))

    def library_selected(self,event=None):
        selection=self.library.selection()
        if selection:
            self.preview_source='library';self.active_profile=self.entries[selection[0]];self.render_profiles([self.active_profile])

    def add_selected(self):
        selected=self.library.selection()
        if selected:
            self.selected=self.draft.add(self.entries[selected[0]]);self.refresh_rows();self.show_selection(self.selected)

    def refresh_rows(self):
        for child in self.rows.winfo_children():child.destroy()
        self.share_vars=[];self.row_buttons={};self.row_photos=[];multi=len(self.draft.rows)>1
        for i,row in enumerate(self.draft.rows):
            button=ttk.Button(self.rows,text='Podgląd',command=lambda i=i:self.show_selection(i))
            button.grid(row=i,column=0,padx=(0,8),pady=4)
            self.row_buttons[row['profile']['sha256']]=button
            label=ttk.Label(self.rows,text=row['profile']['name'],width=1,wraplength=230,justify='left')
            label.grid(row=i,column=1,sticky='ew',pady=4)
            label.bind('<Configure>',lambda e,label=label:label.configure(wraplength=max(40,e.width)))
            value=tk.StringVar(self.window,value=row['share']);self.share_vars.append(value)
            if multi:
                entry=ttk.Entry(self.rows,textvariable=value,width=7,justify='right');entry.grid(row=i,column=2,padx=(8,4),pady=4)
                ttk.Label(self.rows,text='%').grid(row=i,column=3)
                value.trace_add('write',lambda *_,i=i,var=value:self.edit_share(i,var.get()))
            ttk.Button(self.rows,text='Usuń',command=lambda i=i:self.remove(i)).grid(row=i,column=4,padx=(8,0),pady=4)
        self.equal_button.grid() if multi else self.equal_button.grid_remove()
        self.paint_thumbnails();self.form_scroll.attach();self.status()

    def paint_thumbnails(self):
        self.row_photos=[]
        for key,button in self.row_buttons.items():
            if key not in self.thumb_cache:continue
            image=self.thumb_cache[key];photo=ImageTk.PhotoImage(image,master=self.window)
            button.configure(image=photo,text='');self.row_photos.append(photo)

    def edit_share(self,index,value):self.draft.edit_share(index,value);self.status()
    def equal(self):
        if self.draft.rows:self.draft.equal();self.refresh_rows()
    def remove(self,index):
        self.draft.remove(index);self.selected=min(self.selected,max(0,len(self.draft.rows)-1));self.refresh_rows();self.show_selection(self.selected)

    def status(self):
        try:
            # A newly added manual row may have zero left to allocate. Keep
            # the total visible while that draft is invalid for application.
            shares=[0 if Decimal(str(r['share']).replace(',','.'))==0 else sets.units(r['share']) for r in self.draft.rows]
            total=sum(shares)
            self.sum.configure(text=('Jeden profil · wszystkie nowe obrazy' if len(self.draft.rows)==1 else
                                     f'Suma: {total/100:.2f}% · pozostało: {(10000-total)/100:.2f}%'))
            self.apply.configure(state='normal' if shares and all(shares) and total==10000 else 'disabled')
        except (ValueError,InvalidOperation):self.sum.configure(text='Popraw udziały profili.');self.apply.configure(state='disabled')

    def show_selection(self,index=0):
        self.preview_source='selection'
        self.selected=index;self.preview_index=min(index,max(0,len(self.draft.rows)-1))
        if self.draft.rows:self.active_profile=self.draft.rows[self.preview_index]['profile']
        if self.library.selection():self.library.selection_remove(*self.library.selection())
        self.render_profiles([r['profile'] for r in self.draft.rows[self.preview_index:self.preview_index+3]])
    def page(self,offset):self.show_selection(max(0,min(self.preview_index+offset,len(self.draft.rows)-1)))
    def reroll(self):
        self.preview_round+=1
        if self.preview_source=='library' and self.active_profile:self.render_profiles([self.active_profile])
        else:self.show_selection(self.preview_index)

    def render_profiles(self,profiles):
        if not self.ready:return
        self.preview_cancel.set();self.preview_cancel=cancel=threading.Event()
        self.generation+=1;generation=self.generation;self.rendered=[]
        self.preview_profiles=profiles
        self.layout_cards(len(profiles)+1);self.paint()
        gen=self.generator;base=gen.clean;counter=self.preview_round
        self.notice.configure(text='Przygotowywanie podglądu…')
        browsing_selection=self.preview_source=='selection'
        self.previous.configure(state='normal' if browsing_selection and self.preview_index>0 else 'disabled')
        self.next.configure(state='normal' if browsing_selection and self.preview_index+3<len(self.draft.rows) else 'disabled')
        self.shuffle.configure(state='normal' if any(p['effects']['randomness_mode']!='fixed' for p in profiles) else 'disabled')
        def draw():
            from ..synthetic_plates.render import with_effects,inspect_quality
            if cancel.is_set():return
            try:
                values=[('Bez efektów',base,inspect_quality(base,gen.qualification_policy))]
                for p in profiles:
                    if cancel.is_set():return
                    seed=910001 if p['effects']['randomness_mode']=='fixed' else 910001+counter*101
                    profile=augmentation_profile_from_mapping(p['effects'],target='char')
                    result=base if p['no_effects'] else with_effects(base,profile,seed,backend=gen.render_backend,cancel=cancel)
                    values.append((p['name'],result,inspect_quality(result,gen.qualification_policy)))
                if not cancel.is_set():self.queue.put(('preview',generation,values))
            except Exception as exc:
                if not cancel.is_set():self.queue.put(('error',generation,str(exc)))
        gen.worker.submit(draw)

    def layout_cards(self,count):
        for i,(label,canvas) in enumerate(self.cards):
            cell=label.master
            if i<count:
                cell.grid()
            else:cell.grid_remove()
            self.preview_frame.columnconfigure(2*i,weight=1 if i<count else 0,uniform='images' if i<count else '',minsize=0)
            self.preview_frame.columnconfigure(2*i+1,weight=0,minsize=8 if i<count-1 else 0)

    def paint(self):
        if self.closed:return
        self.photos=[]
        for i,(label,canvas) in enumerate(self.cards):
            canvas.delete('all')
            if i>=len(self.rendered):label.configure(text='');continue
            name,sample,quality=self.rendered[i];label.configure(text=name)
            image=Image.fromarray(sample.image[:,:,::-1])
            if self.annotations.get():
                draw=ImageDraw.Draw(image)
                for glyph in sample.reference['glyphs']:draw.rectangle(tuple(glyph['bbox']),outline=self.app.palette['accent'],width=1)
            size=fit(image.size,(max(1,canvas.winfo_width()),max(1,canvas.winfo_height())))
            photo=ImageTk.PhotoImage(image.resize(size,Image.Resampling.LANCZOS),master=self.window)
            canvas.create_image(canvas.winfo_width()/2,canvas.winfo_height()/2,image=photo);self.photos.append(photo)

    def poll(self):
        if self.closed:return
        if self.generator and not self.generator.closed and not self.generator.preview_running and self.generator.clean is not None and not self.ready:
            self.ready=True;self.show_selection(self.preview_index)
        try:
            while True:
                kind,key,value=self.queue.get_nowait()
                if kind=='library':
                    self.entries={p['id']+'@'+p['version']:p for p in key};self.populate()
                    if value:self.notice.configure(text=' · '.join(value))
                elif key==self.generation:
                    if kind=='error':self.notice.configure(text=value)
                    else:
                        self.rendered=value;self.paint()
                        for profile,(_,sample,_) in zip(self.preview_profiles,value[1:]):
                            image=Image.fromarray(sample.image[:,:,::-1])
                            self.thumb_cache[profile['sha256']]=image.resize(fit(image.size,(84,34)),Image.Resampling.LANCZOS)
                        self.paint_thumbnails()
                        self.notice.configure(text=' · '.join(name+': '+('przyjęta' if q['status']=='qualified' else q.get('reason','odrzucona')) for name,_,q in value[1:]))
        except queue.Empty:pass
        self.poll_id=self.window.after(40,self.poll)

    def edit(self,*,create=False):
        if not self.ready:return
        current=self.active_profile
        if not create and current is None:return
        create=create or bool(current and current['no_effects'])
        gen=self.generator;self.saved_path=None
        if current:gen.profile=augmentation_profile_from_mapping(current['effects'],target='char')
        changed=gen.edit_effects(create=create)
        if not self.closed:self.window.grab_set()
        if self.saved_path:
            self.extra.add(self.saved_path);self.reload_library()
            if create:
                self.selected=self.draft.add(sets.load_profile(self.saved_path));self.refresh_rows();self.show_selection(self.selected)
        if changed and current:
            try:
                updated=sets.snapshot(scene_record(gen.profile),name=self.saved_path.stem if self.saved_path else current['name'],
                                      origin=str(self.saved_path.resolve()) if self.saved_path else current['origin'])
                self.selected=self.draft.replace(current,updated)
            except ValueError as exc:
                messagebox.showerror(TITLE,str(exc),parent=self.window)
                return
            self.active_profile=updated
            self.refresh_rows();self.show_selection(self.selected)

    def import_profile(self):
        path=filedialog.askopenfilename(parent=self.window,title='Wczytaj profil',filetypes=[('Profile PZ1','*.json *.yaml *.yml')])
        if not path:return
        try:
            p=sets.load_profile(path);self.extra.add(Path(path));key=p['id']+'@'+p['version'];self.entries[key]=p
            self.populate();self.library.selection_set(key);self.library.see(key)
        except Exception as exc:messagebox.showerror(TITLE,str(exc),parent=self.window)

    def load_set(self):
        path=filedialog.askopenfilename(parent=self.window,title='Wczytaj zestaw',filetypes=[('Zestawy profili','*.json')])
        if not path:return
        try:
            cfg=sets.validate(json.loads(Path(path).read_text('utf-8-sig')),resources=True)
            self.draft=sets.Draft(cfg);self.name.set(self.draft.name);self.refresh_rows();self.show_selection()
        except Exception as exc:messagebox.showerror(TITLE,str(exc),parent=self.window)

    def save_set(self):
        try:
            self.draft.name=self.name.get().strip()
            if not self.draft.name:raise ValueError('Wpisz nazwę zestawu.')
            cfg=self.draft.collect()
            directory=get_augmentation_presets_dir('char')/'sets';directory.mkdir(exist_ok=True)
            path=filedialog.asksaveasfilename(parent=self.window,title='Zapisz zestaw jako',initialdir=str(directory),
                                             initialfile=self.draft.name+'.json',defaultextension='.json',filetypes=[('Zestawy profili','*.json')],confirmoverwrite=True)
            if path:
                from alpr_worker.common import atomic_json
                atomic_json(path,cfg)
        except Exception as exc:messagebox.showerror(TITLE,str(exc),parent=self.window)

    def accept(self):
        try:self.draft.name=self.name.get().strip();self.result=self.draft.collect();self.close()
        except Exception as exc:messagebox.showerror(TITLE,str(exc),parent=self.window)

    def close(self):
        if self.closed:return
        self.closed=True
        self.preview_cancel.set()
        if getattr(self,'poll_id',None):self.window.after_cancel(self.poll_id)
        if self.generator and not self.generator.closed:self.generator._close()
        self.window.destroy()


def choose(panel,*,preview=False):
    dialog=EffectSetDialog(panel,preview=preview)
    panel.frame.wait_window(dialog.window)
    return dialog.result
