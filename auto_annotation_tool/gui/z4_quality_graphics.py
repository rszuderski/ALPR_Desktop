"""Visual explanations use the selected production raster and the exact measured pixels."""
from tkinter import ttk
import tkinter as tk
import numpy as np
from PIL import Image,ImageTk
from . import z4_pz1_copy as copy
from .z4_pz1_help import artwork,card,paragraph,px,status
from .z4_quality_measurements import display,display_pair,result

GREEN='#368B55'
BLUE='#438AC2'
RED='#B83D3D'


def draw_views(body,sample,row,data,key,passed):
    core,ring=data['core'],data['ring']
    left,top,right,bottom=row['bbox']
    x0=max(0,left-6);y0=max(0,top-5)
    x1=min(core.shape[1],right+6);y1=min(core.shape[0],bottom+5)
    crop=np.s_[y0:y1,x0:x1]
    rgb=sample.image[crop][:,:,::-1]
    w,h=px(body,185),px(body,165)
    scale=min((w-32)/(x1-x0),(h-32)/(y1-y0))
    iw,ih=round((x1-x0)*scale),round((y1-y0)*scale)
    sx,sy=iw/(x1-x0),ih/(y1-y0)
    grid=ttk.Frame(body);grid.pack(pady=(5,2))
    names=['Znak','Wnętrze','Tło wokół']
    views=[None,core,ring]
    line_color=RED if passed is False else GREEN
    examples=[]
    if key in ('min_width','min_height'):
        views=[None,'box'];names=['Znak','Ramka znaku']
    elif key=='min_core_pixels':views=views[:2];names=names[:2]
    elif key=='min_ring_pixels':views=[None,ring];names=['Znak','Tło wokół']
    elif key in ('pixel_contrast','min_contrasting_fraction') and passed is not None:
        clear=np.zeros_like(core);clear[core]=data['clear']
        views=[None,ring,'contrast'];names=['Znak','Tło wokół','Wyraźne i pozostałe piksele']
        ys,xs=np.where(core)
        for group in (True,False):
            group_ids=np.flatnonzero(data['clear']==group)
            if group_ids.size:
                idx=group_ids[np.argmax(data['contrast'][group_ids])]
                examples.append((group,xs[idx],ys[idx],float(data['contrast'][idx])))
    for col,(label,layer) in enumerate(zip(names,views)):
        frame=ttk.Frame(grid);frame.grid(row=0,column=col,sticky='n',padx=5)
        canvas=tk.Canvas(frame,width=w,height=h,highlightthickness=0,bd=0,background=ttk.Style(body).lookup('TFrame','background') or '#eeeeee')
        canvas.pack()
        pixels=rgb.copy()
        if isinstance(layer,np.ndarray):
            pixels[layer[crop]]=(54,139,85) if layer is core else (67,138,194)
        elif layer=='contrast':
            pixels[clear[crop]]=(54,139,85);pixels[(core & ~clear)[crop]]=(184,61,61)
        picture=ImageTk.PhotoImage(Image.fromarray(pixels).resize((iw,ih),Image.Resampling.NEAREST),master=canvas)
        canvas.image=picture;ox=(w-iw)//2;oy=(h-ih)//2
        canvas.create_image(ox,oy,image=picture,anchor='nw')
        u=ox+(left-x0)*sx;v=oy+(top-y0)*sy;u2=ox+(right-x0)*sx;v2=oy+(bottom-y0)*sy
        if isinstance(layer,str) and layer=='box':
            canvas.create_rectangle(u,v,u2,v2,outline=line_color,width=2)
            coords=(u,v2+8,u2,v2+8) if key=='min_width' else (u2+8,v,u2+8,v2)
            canvas.create_line(*coords,fill=line_color,width=2,arrow='both',arrowshape=(5,6,3))
        elif isinstance(layer,str) and layer=='contrast':
            for ok,x,y,value in examples:
                cx=ox+(x-x0+.5)*sx;cy=oy+(y-y0+.5)*sy
                canvas.create_rectangle(cx-3,cy-3,cx+3,cy+3,outline='white',width=2)
        if passed is False and col and ((isinstance(layer,str) and layer=='contrast') or
                key not in ('pixel_contrast','min_contrasting_fraction','min_width','min_height')):
            canvas.create_rectangle(ox,oy,ox+iw,oy+ih,outline=RED,width=2)
        ttk.Label(frame,text=label,anchor='center',padding=0).pack(fill='x',pady=(3,5))
    if key in ('pixel_contrast','min_contrasting_fraction'):
        if passed is not None:
            paragraph(body,'Zielone piksele spełniają próg, czerwone go nie spełniają. Niebieskie pole to mierzone tło.')
        return examples
    elif key=='min_core_pixels':paragraph(body,'Zielony — wnętrze znaku.')
    elif key=='min_ring_pixels':paragraph(body,'Niebieski — pobliskie tło. Sąsiednie znaki są wyłączone z pomiaru.')
    elif key=='min_median_contrast':
        paragraph(body,'Zielony — wnętrze znaku. Niebieski — pobliskie tło.')
        if row['contrast_median'] is not None:
            bars=ttk.Frame(body);bars.pack(fill='x')
            for i,(name,level,color) in enumerate((('Wnętrze',float(np.median(data['gray'][core])),GREEN),('Tło',row['background_median'],BLUE))):
                ttk.Label(bars,text=name,width=11).grid(row=i,column=0,sticky='w')
                width=px(body,310)
                bar=tk.Canvas(bars,width=width,height=px(body,12),bd=0,highlightthickness=0)
                bar.grid(row=i,column=1,padx=8)
                bar.create_rectangle(0,0,width*level/255,px(body,12),fill=color,outline='')
                ttk.Label(bars,text=f'{level:g} / 255').grid(row=i,column=2,sticky='w')
        paragraph(body,'Mediana to wartość środkowa uporządkowanych pomiarów. Dla parzystej liczby pomiarów jest średnią dwóch środkowych wartości.')


def share_summary(body,app,row,data,policy,measurement,examples,*,show_pixels):
    fraction,minimum,passed=measurement
    if passed is None:
        warning=ttk.Label(body,padding=0);warning.pack(anchor='w',pady=4)
        status(warning,'warning',copy.SHARE_MISSING,app)
        return
    count=int(data['clear'].sum())
    measured, required, note=display_pair(fraction,minimum,'min_contrasting_fraction')
    values=(display(policy.pixel_contrast,'pixel_contrast')+' / 255',
            f"{count} z {row['ink_pixels']}",measured,required)
    metrics=ttk.Frame(body);metrics.pack(anchor='w',fill='x',pady=px(body,4))
    metrics.columnconfigure(0,weight=1)
    for i,(name,value) in enumerate(zip(copy.PIXEL_ROWS,values)):
        ttk.Label(metrics,text=name,padding=0).grid(row=i,column=0,sticky='w',pady=1)
        ttk.Label(metrics,text=value,font=('Segoe UI Semibold',10),padding=0).grid(row=i,column=1,sticky='e',pady=1)
    verdict=ttk.Label(body,padding=0);verdict.pack(anchor='w',pady=3)
    status(verdict,'accepted' if passed else 'rejected',copy.SHARE_OK if passed else copy.SHARE_LOW,app)
    if note:paragraph(body,note)
    if show_pixels:
        from ..synthetic_plates.render import GeometryPolicy
        paragraph(body,copy.QC_SCOPE if isinstance(policy,GeometryPolicy) else copy.PIXEL_EXPLANATION)
        for ok,x,y,contrast in examples:
            state='Spełnia' if ok else 'Nie spełnia'
            paragraph(body,f"{state}   ·   piksel ({x}, {y})   ·   tło {row['background_median']:g} − jasność {data['gray'][y,x]} = {contrast:g}")
        if len(examples)==1:
            paragraph(body,'W tym znaku nie ma pikseli poniżej progu.' if count else 'W tym znaku żaden piksel nie osiąga progu.')


def method_row(win,body,app,limits):
    """Disclosure only. No calls to the renderer or the quality evaluator."""
    toggle=ttk.Label(body,text=copy.LABELS['method'],compound='left',padding=(0,px(body,4)),
                     cursor='hand2',takefocus=True,font=('Segoe UI',10))
    toggle.pack(anchor='w',pady=(px(body,4),0))
    details=ttk.Frame(body)
    paragraph(details,copy.QUALITY_EXPLANATION)
    paragraph(details,f"Pokrycie kreską ≥ {limits['core_mask_threshold']}/255, poszerzenie ≥ {limits['ring_mask_threshold']}/255, "
        f"tło < {limits['other_ink_exclusion_threshold']}/255 dla wszystkich znaków, jądro 5×5. "
        "Maska opisuje pokrycie, nie jasność. Pomiar dotyczy ciemnych znaków. Nie zastępuje testu OCR ani oceny człowieka.")
    def icon():
        toggle.image=artwork(toggle,'collapse' if details.winfo_manager() else 'expand',app)
        toggle.configure(image=toggle.image)
    def reveal():
        canvas=win.viewport
        win.update_idletasks()
        if toggle.winfo_y()<canvas.canvasy(0) or toggle.winfo_y()+toggle.winfo_height()>canvas.canvasy(canvas.winfo_height()):
            canvas.yview_moveto(toggle.winfo_y()/max(body.winfo_reqheight(),1))
    def change(event):
        if details.winfo_manager():
            details.pack_forget()
        else:
            details.pack(fill='x')
        icon();win.fit_card()
        if details.winfo_manager():win.viewport.yview_moveto(1)
        else:win.viewport.yview_moveto(0)
        return 'break'
    def focus(event):
        toggle.configure(font=('Segoe UI',10,'underline'))
        reveal()
    toggle.bind('<FocusIn>',focus)
    toggle.bind('<FocusOut>',lambda event:toggle.configure(font=('Segoe UI',10)))
    for event in ('<Button-1>','<Return>','<space>'):toggle.bind(event,change)
    icon()


def explain_field(anchor,host,key,session):
    win,body=card(anchor,copy.LABELS[key],scrollable=True)
    paragraph(body,copy.HELP[key])
    share=key in ('pixel_contrast','min_contrasting_fraction')
    def render():
        for child in list(body.winfo_children())[1:]:child.destroy()
        if not session.current:
            paragraph(body,copy.SHARE_MISSING if share else 'Brak aktualnego pomiaru. Sprawdź wartości progów i dostępność próbki.')
            return
        sample,policy,report,pixels=session.current
        if report.get('enforcement')=='geometry':
            paragraph(body,copy.EFFECTS['advisory']+' · '+copy.QC_PLATES)
        idx=session.selected
        if idx not in pixels:
            paragraph(body,copy.SHARE_MISSING if share else 'Brak pomiaru tego znaku.');return
        row=report['checks'][idx];data=pixels[idx]
        actual,minimum,passed=measurement=result(row,policy,data,key)
        paragraph(body,f"Znak {row['character']}   ·   pozycja {idx+1}   ·   "+session.choice.get(),strong=True)
        examples=draw_views(body,sample,row,data,key,passed)
        if share:
            share_summary(body,host.app,row,data,policy,measurement,examples,show_pixels=key=='pixel_contrast')
        else:
            paragraph(body,f'Na tej próbce   {display(actual,key)}     ·     minimum   {display(minimum,key)}',strong=True)
            verdict=ttk.Label(body,padding=0);verdict.pack(anchor='w',pady=3)
            word=copy.STATUS[2 if passed is None else 0 if passed else 1]
            status(verdict,'warning' if passed is None else 'accepted' if passed else 'rejected',word,host.app)
        method_row(win,body,host.app,report['thresholds'])
    render()
    def refresh():
        render();win.fit_card()
    session.refresh_card=refresh
    def closed(event):
        if event.widget is win:session.refresh_card=None
    win.bind('<Destroy>',closed,add='+')
    win.show_card()
    return win
