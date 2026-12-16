"""Read-only text metrics and a matrix with pinned row/column headings."""
import tkinter as tk
from tkinter import ttk,font,messagebox

from ..training.dynamic_mz_history import readout_line,percent
from .z4_dialog_geometry import fit_dialog
from .form_scroll import FormScroll


def help_readout(parent):
    w=tk.Toplevel(parent);w.title('Poprawnie odczytane tablice');w.transient(parent.winfo_toplevel())
    w.bind('<Escape>',lambda e:w.destroy())
    box=ttk.Frame(w,padding=16);box.pack(fill='both',expand=True)
    ttk.Label(box,text='Poprawnie odczytane tablice',font=('Segoe UI Semibold',11)).pack(anchor='w')
    ttk.Label(box,text='Cała tablica jest poprawna tylko wtedy, gdy wszystkie znaki i ich kolejność są zgodne z wzorcem.',wraplength=520,justify='left').pack(fill='x',pady=8)
    sample=tk.Text(box,height=4,width=40,wrap='word',font=('Consolas',14),borderwidth=0)
    sample.pack(fill='x');sample.insert('end','Przykład\nWzorzec: AB12\nOdczyt:  AB1')
    sample.insert('end','∅','missing');sample.tag_configure('missing',underline=True)
    sample.configure(state='disabled')
    ttk.Label(box,text='Niepoprawna tablica: pominięto 2. CER = 1/4 = 25%. Pusty odczyt również jest błędem. CER liczymy łącznie po wszystkich znakach wzorcowych.',wraplength=520,justify='left').pack(fill='x',pady=8)
    ttk.Button(box,text='Zamknij',command=w.destroy).pack(anchor='e')
    fit_dialog(w,parent.winfo_toplevel(),width=580,height=300,scale=True)


def show_usage(parent,decision):
    from ..training.dynamic_mz_history import usage_lines,usage_image_lines
    w=tk.Toplevel(parent);w.title('Użycie obrazów');w.transient(parent.winfo_toplevel())
    w.bind('<Escape>',lambda e:w.destroy())
    box=ttk.Frame(w,padding=12);box.pack(fill='both',expand=True);box.rowconfigure(0,weight=1);box.columnconfigure(0,weight=1)
    text=tk.Text(box,wrap='word',font=font.nametofont('TkDefaultFont'),width=1,height=1,borderwidth=0)
    text.grid(row=0,column=0,sticky='nsew');scroll=ttk.Scrollbar(box,orient='vertical',command=text.yview);scroll.grid(row=0,column=1,sticky='ns');text.configure(yscrollcommand=scroll.set)
    for line,row in zip(usage_lines(decision),decision.get('usage_at_measurements',[])):
        text.insert('end',line+'\n')
        for value in usage_image_lines(row):text.insert('end','  '+value+'\n')
        text.insert('end','\n')
    text.configure(state='disabled');ttk.Button(box,text='Zamknij',command=w.destroy).grid(row=1,column=0,sticky='e',pady=(8,0))
    fit_dialog(w,parent.winfo_toplevel(),width=800,height=500,scale=True);return w


def show_profiles(parent,profiles):
    w=tk.Toplevel(parent);w.title('Profile efektów — cały przebieg');w.transient(parent.winfo_toplevel())
    w.bind('<Escape>',lambda e:w.destroy())
    box=ttk.Frame(w,padding=12);box.pack(fill='both',expand=True);box.rowconfigure(0,weight=1);box.columnconfigure(0,weight=1)
    keys=('name','plan','assignments','trials','rejected','accepted','share','used')
    tree=ttk.Treeview(box,columns=keys,show='headings',height=10);tree.grid(row=0,column=0,sticky='nsew')
    for key,label in zip(keys,('Profil','Plan','Przydziały','Próby','Odrzuty','Przyjęte','Udział w dodatkach','Użyte obrazy')):
        width=max(72,font.nametofont('TkHeadingFont').measure(label)+24)
        tree.heading(key,text=label);tree.column(key,width=220 if key=='name' else width,minwidth=width,anchor='w' if key=='name' else 'e')
    vertical=ttk.Scrollbar(box,orient='vertical',command=tree.yview);vertical.grid(row=0,column=1,sticky='ns')
    horizontal=ttk.Scrollbar(box,orient='horizontal',command=tree.xview);horizontal.grid(row=1,column=0,sticky='ew');tree.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set)
    for i,r in enumerate(profiles):tree.insert('',tk.END,iid=str(i),values=(r['name'],f'{r["planned_units"]/100:.2f}%',r['assignments'],r['render_attempts'],
        r['rejected_attempts'],r['accepted'],percent(r['accepted_share']) if r['accepted_share'] is not None else 'Brak danych',r['used_unique_images']))
    detail=tk.StringVar(w);ttk.Entry(box,textvariable=detail,state='readonly').grid(row=2,column=0,sticky='ew',pady=(8,0))
    def selected(event):
        if tree.selection():
            r=profiles[int(tree.selection()[0])];detail.set(r['name']+' · '+r['id']+' · '+r['version'])
    tree.bind('<<TreeviewSelect>>',selected)
    ttk.Button(box,text='Zamknij',command=w.destroy).grid(row=3,column=0,sticky='e',pady=(8,0))
    fit_dialog(w,parent.winfo_toplevel(),width=1080,height=480,scale=True);return w


def show(parent,measurement):
    value=measurement.get('readout')
    if not value:return messagebox.showinfo('Ocena odczytu tablic','Brak pomiaru.',parent=parent)
    w=tk.Toplevel(parent);w.title('Ocena odczytu tablic');w.transient(parent.winfo_toplevel())
    w.bind('<Escape>',lambda e:w.destroy())
    frame=ttk.Frame(w,padding=12);frame.pack(fill='both',expand=True);frame.columnconfigure(0,weight=1);frame.rowconfigure(2,weight=1)
    label=ttk.Label(frame,text=readout_line(measurement),wraplength=1000,justify='left');label.grid(row=0,column=0,sticky='ew',pady=(0,8))
    label.bind('<Configure>',lambda e:label.configure(wraplength=max(200,e.width)))
    from ..training.dynamic_mz_history import excluded_lines
    counts=ttk.Label(frame,text=f'Zamiany: {value["incorrect_characters"]} · pominięcia: {value["missing_characters"]} · wstawki: {value["extra_characters"]} · '
                     f'wykluczone tablice: {value["excluded_images"]} · niejednoznaczne wyrównania: {value["ambiguous_alignments"]}',wraplength=1000,justify='left')
    if value.get('excluded_reasons'):counts.configure(text=counts.cget('text')+'\n'+' · '.join(excluded_lines(value)))
    counts.grid(row=1,column=0,sticky='ew',pady=(0,8));counts.bind('<Configure>',lambda e:counts.configure(wraplength=max(200,e.width)))
    notebook=ttk.Notebook(frame);notebook.grid(row=2,column=0,sticky='nsew')
    mistakes=ttk.Frame(notebook,padding=8);notebook.add(mistakes,text='Najczęstsze pomyłki')
    mistakes.columnconfigure(0,weight=3);mistakes.columnconfigure(1,weight=2);mistakes.rowconfigure(0,weight=1)
    def table(parent,columns,titles,widths):
        box=ttk.Frame(parent);box.columnconfigure(0,weight=1);box.rowconfigure(0,weight=1)
        tree=ttk.Treeview(box,columns=columns,show='headings',height=10)
        tree.grid(row=0,column=0,sticky='nsew')
        for key,title,width in zip(columns,titles,widths):
            tree.heading(key,text=title);tree.column(key,width=width,minwidth=font.nametofont('TkDefaultFont').measure(title)+18,anchor='e' if key in ('n','share') else 'w')
        scroll=ttk.Scrollbar(box,orient='vertical',command=tree.yview);scroll.grid(row=0,column=1,sticky='ns');tree.configure(yscrollcommand=scroll.set)
        return box,tree
    box,tree=table(mistakes,('gt','read','n','share'),('Wzorzec','Odczyt','Liczba','Udział we wzorcu'),(90,90,90,145))
    box.grid(row=0,column=0,sticky='nsew',padx=(0,12))
    for row in value['confusions']:tree.insert('',tk.END,values=(row['expected'],row['predicted'],row['count'],percent(row['share']) if row['share'] is not None else 'Brak danych'))
    solo=ttk.Frame(mistakes);solo.grid(row=0,column=1,sticky='nsew');solo.rowconfigure(1,weight=1);solo.columnconfigure(0,weight=1)
    ttk.Label(solo,text='Jedyny błąd w numerze',font=('Segoe UI Semibold',10)).grid(row=0,column=0,sticky='w',pady=(0,6))
    box,tree=table(solo,('char','n'),('Znak wzorcowy','Tablice'),(145,90));box.grid(row=1,column=0,sticky='nsew')
    for char,count in sorted(value['single_error_by_gt'].items(),key=lambda p:(-p[1],p[0])):tree.insert('',tk.END,values=(char,count))
    ttk.Label(solo,text=f'Jedna wstawka: {value["single_insertion_plates"]}\nWiele błędów: {value["multiple_error_plates"]}',justify='left').grid(row=2,column=0,sticky='w',pady=(8,0))
    matrix=ttk.Frame(notebook,padding=8);notebook.add(matrix,text='Macierz pomyłek odczytu')
    matrix.rowconfigure(1,weight=1);matrix.columnconfigure(1,weight=1)
    f=font.nametofont('TkDefaultFont');cell=max(36,f.measure(str(max(n or 0 for row in value['confusion_matrix'] for n in row)))+18);height=f.metrics('linespace')+12
    bg=ttk.Style(w).lookup('TEntry','fieldbackground') or w.cget('background');fg=ttk.Style(w).lookup('TLabel','foreground') or 'black'
    header=tk.Canvas(matrix,height=height,width=1,highlightthickness=0,bg=bg)
    side=tk.Canvas(matrix,width=f.measure('Wzorzec')+18,height=1,highlightthickness=0,bg=bg)
    body=tk.Canvas(matrix,width=1,height=1,highlightthickness=0,bg=bg,xscrollincrement=cell,yscrollincrement=height)
    ttk.Label(matrix,text='Wzorzec').grid(row=0,column=0);header.grid(row=0,column=1,sticky='ew');side.grid(row=1,column=0,sticky='ns');body.grid(row=1,column=1,sticky='nsew')
    horizontal=ttk.Scrollbar(matrix,orient='horizontal',command=body.xview);horizontal.grid(row=2,column=1,sticky='ew')
    vertical=ttk.Scrollbar(matrix,orient='vertical',command=body.yview);vertical.grid(row=1,column=2,sticky='ns')
    def sx(first,last):horizontal.set(first,last);header.xview_moveto(first)
    def sy(first,last):vertical.set(first,last);side.yview_moveto(first)
    body.configure(xscrollcommand=sx,yscrollcommand=sy,scrollregion=(0,0,37*cell,37*height))
    header.configure(scrollregion=(0,0,37*cell,height));side.configure(scrollregion=(0,0,f.measure('Wzorzec')+18,37*height))
    for i,char in enumerate(value['matrix_classes']):
        header.create_text((i+.5)*cell,height/2,text=char,font=f,fill=fg)
        side.create_text((f.measure('Wzorzec')+18)/2,(i+.5)*height,text=char,font=f,fill=fg)
        for j,n in enumerate(value['confusion_matrix'][i]):body.create_text((j+.5)*cell,(i+.5)*height,text='—' if n is None else str(n),font=f,fill=fg)
    matrix._scroll=FormScroll(matrix,body)
    footer=ttk.Frame(frame);footer.grid(row=3,column=0,sticky='ew',pady=(8,0));footer.columnconfigure(1,weight=1)
    ttk.Button(footer,text='Pomoc…',command=lambda:help_readout(w)).grid(row=0,column=0)
    ttk.Button(footer,text='Zamknij',command=w.destroy).grid(row=0,column=2)
    fit_dialog(w,parent.winfo_toplevel(),width=1080,height=660,scale=True)
    return w
