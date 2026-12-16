"""MT extensions for the existing PZ1 editor, its TRAIN picker and help."""
from dataclasses import replace
from tkinter import messagebox, ttk
import tkinter as tk

from ..training import mt_scene_profile as mt
from ..training.pz1_effect_presets import normalize
from .z4_pz1_copy import EFFECTS as E

SECTIONS = (("color","Kolor"),("atmosphere","Atmosfera"),("weather","Opady"),
            ("glass","Szyba"),("illumination","Światło"),("optics","Optyka"),("sensor","Kamera"))
DEPTH = {"basic":"Podstawowa","estimated":"Szacowana"}
GLASS = {'car':'Samochodowa','flat':'Pionowa płaska'}
SOURCES = dict(zip(mt.LIGHT_TYPES,("Reflektor","Latarnia","Słońce","Światła obrazu")))
GUIDE = {
    'mt_depth': "Głębia podstawowa umieszcza atmosferę przed całym kadrem. Szacowana zmienia zasięg mgły i opadów na podstawie położenia, barwy i kontrastu. Przybliżenie może być błędne, szczególnie poza scenami drogowymi. Nie mierzy odległości.",
    'mt_light': "Reflektor kieruje światło na cel. Latarnia świeci z góry, a słońce oświetla szeroki obszar. Światła obrazu wykorzystują jasne punkty fotografii. Jeżeli ich brakuje, źródło pozostaje nieaktywne.",
    'atmosphere': "Kłęby zmniejszają widoczność w różnych częściach kadru. Kierunek unoszenia i rozwój kłębu opisują jego kształt. Wiatr zmienia zawirowania. Efekt Tyndalla uwidacznia światło w powietrzu.",
    'precipitation': "Opady w powietrzu zależą od światła i wiatru. Dłuższy czas ekspozycji wydłuża smugi również przy nieruchomej kamerze.",
    'glass': "Zabrudzenia pozostają na szybie. Łączące się krople załamują obraz. Program przelicza położenie narożników tablic dla tej samej mapy załamania.",
    'optics': "Przybliżenie działania obiektywu. Rozbłyski są widoczne przy jasnych źródłach światła. Rozszczepienie przesuwa składowe barwne względem zielonej.",
    'sensor': "Ruch kamery rozmywa cały obraz symetrycznie względem środka ekspozycji. Długość śladu podano w pikselach obrazu wynikowego. 0° oznacza ruch w prawo, a 90° w dół. Czas ekspozycji wpływa na smugi opadów.",
    'wind': "Kierunek 0° oznacza wiatr w prawo, a 90° w górę. Wiatr odchyla opady i zmienia turbulencje kłębów.",
}


def setup(editor):
    editor._mt_controls = {}
    if editor.target!='plate':
        return
    p = mt.frame(replace(editor.initial_profile,task_target='plate'))
    controls = editor._mt_controls
    for s in mt.PARAMETERS:
        controls[s.key] = tk.DoubleVar(editor.window,value=getattr(p,s.key))
    for k in ('mt_depth','mt_light_1','mt_light_2','mt_light_3','mt_glass_shape'):
        controls[k] = tk.StringVar(editor.window,value=getattr(p,k))
    controls['mt_glass_enabled']=tk.BooleanVar(editor.window,value=p.mt_glass_enabled)
    controls['mt_wind_angle'] = editor.dirt_flow_air_angle_var
    controls['mt_wind_force'] = editor.dirt_flow_wind_strength_var
    restore(editor,p if hasattr(editor.initial_profile,'frame_version') else editor.initial_profile)
    def pane_changed(*_):
        if getattr(editor,'_active_toolbox',None)=='glass' and getattr(editor,'_mt_pane_after',None) is None:
            def rebuild():
                editor._mt_pane_after=None
                if editor.window.winfo_exists():editor._render_active_toolbox()
            editor._mt_pane_after=editor.window.after_idle(rebuild)
    controls['mt_glass_shape'].trace_add('write',pane_changed)
    controls['mt_glass_enabled'].trace_add('write',pane_changed)


def restore(editor,p):
    defaults = mt.FrameProfile()
    for key,var in editor._mt_controls.items():
        if key.startswith('mt_wind_') and not hasattr(p,'frame_version') and p.rain_strength:
            continue
        var.set(getattr(p,key,getattr(defaults,key)))


def profile(editor,legacy):
    values = {key:var.get() for key,var in editor._mt_controls.items()}
    active = any(values[s.key] for s in mt.PARAMETERS if s.primary
                 and (s.group!='glass' or values['mt_glass_enabled']))
    return mt.frame(legacy,enabled=legacy.enabled or active,**values)


def fields(editor,key):
    result = []
    if key=='glass':
        result.append(dict(type='inline_check',label=E['mt_glass_enabled'],
                           var=editor._mt_controls['mt_glass_enabled']))
        result.append(dict(type='choice',label=E['mt_glass_shape'],scene_key='mt_glass_shape',
            choices=list(GLASS.items()),var=editor._mt_controls['mt_glass_shape'],hint=E['mt_glass_geometry_help'],
            enabled=editor._mt_controls['mt_glass_enabled'].get()))
    if key=='atmosphere':
        result.append(dict(type='choice',label=E['mt_depth'],scene_key='mt_depth',
            choices=list(DEPTH.items()),var=editor._mt_controls['mt_depth'],hint=GUIDE['mt_depth']))
    groups = {'weather':('precipitation',),'atmosphere':('atmosphere','wind')}.get(key,(key,))
    for spec in mt.PARAMETERS:
        if spec.group in groups:
            geometry=spec.key in ('mt_glass_tilt','mt_glass_curve')
            result.append(dict(label=spec.label+(f' [{spec.unit}]' if spec.unit else ''),
                type='slider',var=editor._mt_controls[spec.key],step=spec.step,to=spec.maximum,
                scene_key=spec.key,hint=E['mt_glass_geometry_help'] if geometry else GUIDE[spec.group],
                enabled=(spec.group!='glass' or editor._mt_controls['mt_glass_enabled'].get())
                        and (not geometry or editor._mt_controls['mt_glass_shape'].get()=='car'),**{'from':spec.minimum}))
    if key=='weather' and editor.rain_var.get():
        result.extend(editor._legacy_fields('rain'))
    if key in ('color','sensor','illumination','rain'):
        result.extend(editor._legacy_fields(key))
    return result


def source_choice(editor,section,index):
    editor._inspector_field_hints[E['mt_light']] = GUIDE['mt_light']
    editor._help_keys[E['mt_light']] = 'mt_light'
    editor._add_inspector_choice(section,2,E['mt_light'],editor._mt_controls[f'mt_light_{index}'],SOURCES)


def open_effects(host,create):
    from .z4_augmentation_modal import ask_step4_augmentation_profile
    from .z4_pz1_mt_view import signature
    from ..training.pz1_image_count import image_count
    if host._step4_has_active_operation():
        return
    try:
        samples = host._get_step4_augmentation_preview_images('plate')
        if not samples:
            raise ValueError(E['missing_quality'])
        before = signature(host)
        base = mt.frame(host._get_step4_augmentation_profile('plate'))
        if not hasattr(host,'_pz1_frame_files'):
            host._pz1_frame_files=set()
        draft=dict(crop_mode=True,scope='MT · TRAIN',role='train',counts={'train':base.extra_count},
                   create_preset=create,open_picker=not create,files=host._pz1_frame_files,
                   effect_presets=base.mt_presets,clean_percent=100,variants=1)
        annotations = (dict(xml_path=host.cvat_xml_var.get(),images_dir=host.cvat_images_var.get())
                       if host._get_creator_source_mode()=='xml' else None)
        result=ask_step4_augmentation_profile(host.frame,target='plate',
            profile=mt.FrameProfile(randomness_mode='fixed') if create else replace(base,mt_presets=[]),
            sample_images=samples,annotation_source=annotations,procedural_settings=draft,
            sample_pool_limit=len(samples),install_callback=lambda:host._install_step4_albumentations_dependency('plate'))
        if result is None or create:
            return
        if before!=signature(host):
            raise ValueError(E['file_changed'])
        count=image_count(draft['requested_counts']['train'])
        if count>100000:
            raise ValueError(E['preset_invalid'])
        selected = normalize(draft['effect_presets'],frames=True) if draft['effect_presets'] else []
        host._set_step4_augmentation_profile('plate',replace(base,mt_presets=selected,
                                                    extra_count=count,enabled=bool(count)))
        host._refresh_dataset_creator_cta_state()
    except (ValueError,OSError,RuntimeError,KeyError) as exc:
        messagebox.showwarning(E['effect_name'],str(exc),parent=host.frame)

def illustrate(body, app, key, *, describe=False):
    """Fixed offline samples from the application. No render jobs in a help window."""
    from .z4_pz1_help import EXAMPLES, paragraph, px
    from PIL import Image, ImageTk
    pairs = {
        'mt_glass_shape': ('glass_flat_v2','glass_car_v2','Pionowa płaska','Samochodowa'),
        'mt_glass_tilt': ('glass_tilt0_v2','glass_car_v2','0°','35°'),
        'mt_glass_curve': ('glass_curve0_v2','glass_car_v2','0%','40%'),
        "mt_depth": ("fog","depth","Podstawowa","Szacowana"),
        "mt_air_scatter": ("no_beam","beam","0%","90%"),
        "mt_light": ("beam","street","Reflektor","Latarnia"),
        "mt_motion_ms": ("rain","long","1 ms","8 ms"),
        "mt_wind_force": ("smoke","wind","0","0,89"),
        "mt_wind_angle": ("smoke","wind","Bez wiatru","18°"),
    }
    names = dict(mt_air_fog='fog',mt_air_smoke='smoke',mt_air_dust='dust',mt_air_tint='dust',
                 mt_air_phase='smoke',mt_air_direction='smoke',mt_glass_dust='soil',
                 mt_glass_insects='bugs',mt_camera_drops='glass_car_v2',mt_travel='travel',
                 mt_heading='travel',mt_camera_snow='snow',mt_air_rain='rain')
    spec = next((p for p in mt.PARAMETERS if p.key==key),None)
    base = 'source' if spec and spec.group=='optics' and key!='mt_prism' else 'base'
    left,right,a,b = pairs.get(key,(base,names.get(key,key[3:]),"Bez efektu","Z efektem"))
    files = [EXAMPLES.parent/'mt_frame_v1'/(k+'.jpg') for k in (left,right)]
    if not all(p.is_file() for p in files):
        return
    paragraph(body,"Przykład",strong=True)
    view = ttk.Frame(body)
    view.pack(fill='x',pady=px(body,4))
    width = min(px(body,284),(body.winfo_screenwidth()-px(body,104))//2)
    for col,(path,label) in enumerate(zip(files,(a,b))):
        view.columnconfigure(col,weight=1)
        with Image.open(path) as source:
            image = ImageTk.PhotoImage(source.resize((width,round(width*.75)),Image.Resampling.LANCZOS),master=body)
        panel = ttk.Label(view,image=image,text=label,compound='top',padding=0)
        panel.image = image
        panel.grid(row=0,column=col,padx=px(body,4))
