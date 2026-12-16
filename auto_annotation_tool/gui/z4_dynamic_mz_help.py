"""Read-only teaching diagrams; no model, validation or generator execution."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from PIL import Image,ImageTk
from . import z4_dynamic_mz_copy as words
from .z4_dialog_geometry import fit_dialog
from .form_scroll import FormScroll


def show(panel,key):
    window=tk.Toplevel(panel.frame);title=words.FIELDS[key];window.title(title)
    window.columnconfigure(0,weight=1);window.rowconfigure(0,weight=1)
    shell=ttk.Frame(window,padding=12);shell.grid(row=0,column=0,sticky='nsew')
    shell.columnconfigure(0,weight=1);shell.rowconfigure(0,weight=1)
    canvas=tk.Canvas(shell,highlightthickness=0,bg=panel.app.palette['bg']);canvas.grid(row=0,column=0,sticky='nsew')
    bar=ttk.Scrollbar(shell,command=canvas.yview);bar.grid(row=0,column=1,sticky='ns');canvas.configure(yscrollcommand=bar.set)
    body=ttk.Frame(canvas);item=canvas.create_window(0,0,window=body,anchor='nw')
    heading=ttk.Label(body,text=title,font=('Segoe UI Semibold',11),wraplength=560);heading.pack(anchor='w',pady=(0,8))
    text=words.METRIC_HELP if key=='metric' else words.TOP_CLASSES_HELP if key=='top_classes' else words.THRESHOLD_HELP
    description=ttk.Label(body,text=text,justify='left',wraplength=560);description.pack(fill='x')
    palette=panel.app.palette;truth=palette.get('success',palette['fg']);prediction=palette.get('warning',palette['fg'])
    scale=panel.m['scale'];w=round(520*scale);h=round((235 if key=='metric' else 190 if key=='top_classes' else 130)*scale)
    diagram=tk.Canvas(body,width=w,height=h,highlightthickness=0,bg=palette['bg']);diagram.pack(fill='x',pady=12)
    def rect(*xy,**kw):return diagram.create_rectangle(*(x*scale for x in xy),**kw)
    def label(x,y,text,**kw):return diagram.create_text(x*scale,y*scale,text=text,fill=palette['fg'],**kw)
    if key=='metric':
        path=Path(__file__).parents[1]/'assets/pz2_examples/dynamic_plate.png'
        with Image.open(path) as original:
            # B from the existing documented offline PZ1/PZ2 example WB9801V.
            glyph=original.convert('RGB').crop((62,9,89,55)).resize((round(100*scale),round(160*scale)))
        window._example=ImageTk.PhotoImage(glyph,master=window)
        diagram.create_image(45*scale,35*scale,image=window._example,anchor='nw')
        rect(45,35,145,195,outline=truth,width=3);rect(65,35,165,195,outline=prediction,width=3,dash=(5,3))
        label(205,60,'Wzorzec',anchor='w');rect(180,52,194,66,outline=truth,width=3)
        label(205,98,'Model: przesunięcie 2 px',anchor='w');rect(180,90,194,104,outline=prediction,width=3,dash=(5,3))
        label(45,215,'Przykład powiększony · szerokość każdej ramki: 10 px',anchor='w')
        caption=('Ta sama wysokość ramek. IoU = 8/12 ≈ 0,667. Przy poprawnej klasie i jednoznacznym dopasowaniu '
                 'spełniony jest warunek dla 4 z 10 progów IoU. To przykład dopasowania, nie wartość AP pojedynczej detekcji.')
    elif key=='top_classes':
        for i,(name,ap,count) in enumerate((('A','0%',3),('B','12%',3),('C','18%',2))):
            label(30,35+i*55,name,anchor='w');label(180,35+i*55,ap,anchor='w');label(340,35+i*55,str(count)+' żądania',anchor='w')
        caption='Przykład: 3 klasy o najniższym wiarygodnym AP, do 8 nowych obrazów. Przydział 3, 3 i 2. Wiarygodne AP = 0 bierze udział w wyborze.'
    else:
        for y,bound,name in ((35,70,'10 p.p. → 70%'),(95,72,'10% mediany → 72%')):
            diagram.create_line(150*scale,y*scale,470*scale,y*scale,fill=palette['fg'])
            x=150+(bound-60)*12
            rect(x-1,y-12,x+1,y+12,outline=truth,fill=truth)
            dot=150+11*12;diagram.create_oval((dot-4)*scale,(y-4)*scale,(dot+4)*scale,(y+4)*scale,fill=prediction,outline=prediction)
            label(8,y,name,anchor='w');label(dot,y+20,'wynik 71%')
        caption='Mediana 80%. Ten sam wynik 71%: nie spełnia 10 p.p., spełnia 10% mediany.'
    note=ttk.Label(body,text=caption,wraplength=560,justify='left');note.pack(fill='x')
    def resize(event):
        canvas.itemconfigure(item,width=event.width)
        for widget in (heading,description,note):widget.configure(wraplength=max(160,event.width-12))
    canvas.bind('<Configure>',resize);body.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
    FormScroll(body,canvas)
    ttk.Button(window,text='Zamknij',command=window.destroy,width=16).grid(row=1,column=0,sticky='e',padx=12,pady=8)
    window.bind('<Escape>',lambda e:window.destroy());fit_dialog(window,panel.frame.winfo_toplevel(),width=640,height=620,scale=True)
    return window
