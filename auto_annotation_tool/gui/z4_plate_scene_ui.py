"""Adapter from the procedural effect editor to the versioned recipe."""
import tkinter as tk

from ..training.plate_scene_profile import (SCENE_PARAMETERS as PARAMETERS, TIES, PlateSceneProfile,
                                            current_scene, conflicts, OPTICAL_KEYS, FRAME_RAIN, LAMP_SWITCHES,
                                            LAMP_LAYOUTS, DOUBLE_LAYOUTS, resolve_layout, INTEGER_FIELDS,
                                            RUST_SITES, migrated_ages, damage_requires, is_current, has_v9_damage, HOUSINGS, HOUSING_KEYS, BOOLEAN_FIELDS)
from .z4_pz1_copy import SCENE_GUIDE, EFFECTS


def source_layout(editor):
    renderer=getattr(editor,'_preview_renderer',None)
    scene=getattr(getattr(getattr(renderer,'observer',None),'session',None),'scene',None)
    if scene is not None:return scene.base.reference.get('plate_layout_gt')
    layout=getattr(renderer,'plate_layout',None)
    if layout in ('single_row','two_row'):return layout
    path=getattr(editor,'_current_sample',None)
    if path:
        try:
            from ..training.dataset_augmentation import _preview_geometry_input
            return _preview_geometry_input(path)[-1].get('plate_layout_gt')
        except (OSError,ValueError,TypeError,KeyError):pass
    return None


def setup(editor):
    editor._scene_controls = {}
    if editor.target != "char" or editor._preview_renderer is None:
        return
    for s in PARAMETERS:
        var = tk.BooleanVar if s.key in BOOLEAN_FIELDS else tk.IntVar if s.key in INTEGER_FIELDS else tk.DoubleVar
        editor._scene_controls[s.key] = var(editor.window)
    for key in ("strap_material", "lamp_layout", "double_layout", *HOUSING_KEYS):
        editor._scene_controls[key] = tk.StringVar(editor.window)
    restore(editor, editor.initial_profile)


def restore(editor, profile):
    defaults = PlateSceneProfile()
    editor._v9_surface = getattr(profile, "v9_surface", ())
    for key, var in editor._scene_controls.items():
        var.set(getattr(profile, key, getattr(defaults, key)))


def profile(editor, legacy):
    if not editor._scene_controls:
        return legacy
    # The source recipe was reviewed on import. The shared form also emits
    # defaults from hidden photograph controls (e.g. the old splash scale).
    return current_scene(legacy, discard_conflicts=True, v9_surface=getattr(editor, "_v9_surface", ()),
                         **{k:v.get() for k,v in editor._scene_controls.items()})



class MigrationCancelled(Exception):
    """No mutation of the current draft or original preset."""


def frame_rain_rows(profile):
    from ..training.augmentation_ranges import _spec_by_key
    rows = []
    defaults = PlateSceneProfile()
    overrides = profile.manual_randomness.get("overrides", {})
    for key in sorted(FRAME_RAIN - {"rain_drop_size"}):
        value = getattr(profile, key)
        if value == getattr(defaults, key) and key not in overrides:
            continue
        spec = _spec_by_key(key)
        label = spec.label if spec else {"rain_drop_size_min":"Rozmiar kropli · min.",
                                        "rain_drop_size_max":"Rozmiar kropli · maks."}.get(key,key)
        rows.append((label+" · "+f"{value:g}".replace(".",","), "—", EFFECTS["full_rain"]))
    if "rain_drop_size" in overrides:
        rows.append((_spec_by_key("rain_drop_size").label, "—", EFFECTS["full_rain"]))
    config = profile.manual_randomness
    while isinstance(config, dict):
        for group in config.get("groups", {}).values():
            for key, state in group.get("fields", {}).items():
                if key in FRAME_RAIN and (state.get("enabled") or state.get("amount")):
                    spec = _spec_by_key(key)
                    rows.append(((spec.label if spec else key)+" · ±"+str(state.get("amount",0))+"%",
                                 "—", EFFECTS["full_rain"]))
        config = config.get("inherited", config.get("legacy"))
    return rows


def review_crop(profile, parent):
    """Keep a photograph preset intact until its owner chooses migration."""
    from dataclasses import replace
    rows = frame_rain_rows(profile)
    if not rows:
        return profile
    if not confirm_migration(parent, rows):
        raise MigrationCancelled
    def retain(data):
        return {k: retain(v) if isinstance(v,dict) else v for k,v in data.items() if k not in FRAME_RAIN}
    defaults = PlateSceneProfile()
    return replace(profile, manual_randomness=retain(profile.manual_randomness),
                   **{k:getattr(defaults,k) for k in FRAME_RAIN}).normalized()


def migration_rows(profile, raw=None):
    from .z4_pz1_copy import MIGRATION_FIELDS
    provisional = current_scene(profile, discard_conflicts=True)
    rows = frame_rain_rows(profile)
    if not has_v9_damage(profile) and getattr(profile,"dent_mm",0):
        depth = f"{profile.dent_mm:g} mm".replace(".",",")
        rows.append(("Wgniecenie · "+depth, "Liczba wgnieceń · 1\nGłębokość wgnieceń · "+depth,
                     EFFECTS["dent_change"]))
    ages = migrated_ages(profile)
    if ages:
        amount = f"{profile.corrosion:g}%".replace(".",",")
        names = ", ".join(RUST_SITES[k][1] for k in ages)
        override = profile.manual_randomness.get("overrides",{}).get("corrosion",{})
        source = "Korozja · "+amount
        changes = [EFFECTS["rust_change"]]
        if override.get("enabled"):
            source += f" ± {override['delta']:g}".replace(".",",")
            changes.append(EFFECTS["rust_range"])
        if "probability" in override:
            source += f"\nPrawdopodobieństwo · {override['probability']:g}%".replace(".",",")
            changes.append(EFFECTS["rust_gate"])
        rows.append((source, f"Korozja brzegów · {amount}\nWiek korozji · {amount} ({names})",
                     " ".join(changes)))
    if profile.flare_strength:
        rows.append(("Flara kamery · "+f"{profile.flare_strength:g}".replace(".",","),
                     "Flara obiektywu", EFFECTS["old_flare"]))
    for key, title in conflicts(profile).items():
        value = getattr(profile, key, None)
        override = profile.manual_randomness.get("overrides", {}).get(key)
        if isinstance(value, bool):
            old = "Tak" if value else "Nie"
        elif isinstance(value, (int, float)):
            old = f"{value:g}".replace(".", ",")
        else:
            old = ""
        if override:
            old += " · " + ("±" + str(override["delta"]).replace(".", ",") if "delta" in override else "Losuj wartość")
            if "probability" in override:
                old += f" · {override['probability']:g}%"
        new_key, effect = MIGRATION_FIELDS.get(key, (None, "Nowy model osadu nie używa tego ustawienia."))
        spec = next((s for s in PARAMETERS if s.key == new_key), None)
        if spec is None:
            new = "—"
        else:
            amount = f"{getattr(provisional, new_key):g}".replace(".", ",")
            new = f"{spec.label} · {amount} {spec.unit}"
        rows.append((title + (" · " + old if old else ""), new, effect))
    from ..training.plate_scene_profile import RETIRED, formed_scene
    from ..training.dataset_augmentation import manual_randomness_group_specs
    if not formed_scene(profile):
        if hasattr(profile, "scene_version") and profile.dark_relief_strength:
            height = f"{profile.dark_relief_strength:g}".replace(".",",")
            rows.append(("Wypukłość znaków · "+height, "Wypukłość znaków · "+height+" mm",
                         EFFECTS["height_migration"]))
        for key, label in (("scene_view_yaw", "Obrót widoku"),
                           ("scene_view_pitch", "Nachylenie widoku"),
                           ("scene_view_roll", "Przechylenie widoku"),
                           ("scene_plate_texture_enabled", "Tekstura w podglądzie")):
            value = getattr(profile, key)
            if value != profile.__dataclass_fields__[key].default:
                shown = ("Tak" if value else "Nie") if isinstance(value, bool) else f"{value:g}°".replace(".", ",")
                rows.append((f"{label} · {shown}", "Podgląd", "Widok nie jest zapisywany w recepturze."))
    # Older profiles may store percentage deviations one or two generations
    # below a typed range. Surface every retired override in those groups.
    labels = {f["key"]: f["label"] for group in manual_randomness_group_specs("char")
              for f in group["fields"]}
    config = profile.manual_randomness
    while isinstance(config, dict):
        for group in config.get("groups", {}).values():
            for key, state in group.get("fields", {}).items():
                if key in RETIRED and (state.get("enabled") or state.get("amount")):
                    amount = f"{state.get('amount', 0):g}".replace(".", ",")
                    rows.append((f"{labels.get(key, key)} · ±{amount}%", "—", "Zakres nie zostanie przeniesiony."))
        config = config.get("inherited", config.get("legacy"))
    if raw is not None:
        # Keep settings from unrecognised versions visible even when the
        # historical deserializer does not know how to instantiate them.
        source = raw.get("profile", raw)
        for key in sorted(source.keys() - profile.__dataclass_fields__.keys()):
            rows.append((f"{key} · {source[key]}", "—", "Brak odpowiednika w nowej wersji."))
        overrides = (source.get("manual_randomness") or {}).get("overrides", {})
        for key in sorted(overrides.keys() - profile.manual_randomness.get("overrides", {}).keys()):
            rows.append((f"{key} · {overrides[key]}", "—", "Zakres nie zostanie przeniesiony."))
    return rows


def confirm_migration(parent, rows):
    from tkinter import ttk
    from .z4_pz1_copy import MIGRATION
    from .z4_pz1_help import px
    from .z4_dialog_geometry import fit_dialog
    from .form_scroll import FormScroll

    owner = parent.winfo_toplevel()
    previous, focus = owner.grab_current(), owner.focus_get()
    win = tk.Toplevel(owner)
    win.withdraw()
    win.title(MIGRATION["title"])
    win.transient(owner)
    gap = px(win, 8)
    outer = ttk.Frame(win, padding=px(win, 12))
    outer.pack(fill="both", expand=True)
    outer.columnconfigure(0, weight=1)
    outer.rowconfigure(3, weight=1)
    bold = ("Segoe UI Semibold", 10)
    ttk.Label(outer, text=MIGRATION["title"], font=("Segoe UI Semibold", 12)).grid(row=0, column=0, sticky="w")
    intro = ttk.Label(outer, text=MIGRATION["intro"], width=1, wraplength=px(win, 785), justify="left")
    intro.grid(row=1, column=0, sticky="ew", pady=(gap, 2*gap))
    intro.bind("<Configure>", lambda event: intro.configure(wraplength=max(1, event.width-2)))
    header = ttk.Frame(outer)
    header.grid(row=2, column=0, sticky="ew")
    canvas = tk.Canvas(outer, highlightthickness=0, bd=0, width=1, height=1, takefocus=False,
                       background=ttk.Style(win).lookup("TFrame","background") or win.cget("background"))
    canvas.grid(row=3, column=0, sticky="nsew")
    bar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    bar.grid(row=3, column=1, sticky="ns")
    canvas.configure(yscrollcommand=bar.set)
    body = ttk.Frame(canvas)
    item = canvas.create_window(0, 0, window=body, anchor="nw")
    canvas.bind("<Configure>", lambda event: canvas.itemconfigure(item, width=event.width))
    body.bind("<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
    for col, weight in enumerate((33, 30, 37)):
        for frame in (header, body):
            frame.columnconfigure(col, weight=weight, uniform="changes")
    for pos, values in enumerate((MIGRATION["columns"], *rows)):
        frame = header if not pos else body
        for col, value in enumerate(values):
            cell = ttk.Label(frame, text=value, justify="left", anchor="nw", width=1,
                             wraplength=px(win, 210), **({} if pos else {"font": bold}))
            cell.grid(row=2*pos, column=col, sticky="nsew", padx=(0,gap), pady=gap)
            cell.bind("<Configure>", lambda event, w=cell: w.configure(wraplength=max(1, event.width-2)))
        ttk.Separator(frame).grid(row=2*pos+1, column=0, columnspan=3, sticky="ew")
    strip = ttk.Frame(outer)
    strip.grid(row=4, column=0, columnspan=2, sticky="e", pady=(2*gap, 0))
    accepted = False

    def close(ok=False):
        nonlocal accepted
        accepted = ok
        win.destroy()

    for i, caption in enumerate(("Anuluj", MIGRATION["accept"])):
        strip.columnconfigure(i, uniform="actions")
        action = ttk.Button(strip, text=caption, command=lambda flag=bool(i): close(flag),
                            style="Accent.TButton" if i else "TButton", width=21)
        action.grid(row=0, column=i, padx=(gap,0), sticky="ew")
        action.bind("<Return>", lambda e, btn=action: btn.invoke())
        if not i:
            cancel = action
    win.bind("<Escape>", lambda _: close())
    win.protocol("WM_DELETE_WINDOW", close)
    scroll = FormScroll(body, canvas)
    scroll.attach()
    win.deiconify()
    fit_dialog(win, owner, width=px(win, 876), height=px(win, min(545, 288+len(rows)*55)))
    win.grab_set()
    cancel.focus_set()
    try:
        owner.wait_window(win)
    finally:
        if previous is not None and previous.winfo_exists():
            previous.grab_set()
        if focus is not None and focus.winfo_exists():
            focus.focus_set()
    return accepted


def proposed_profile(profile, rows):
    """Render the same proposed conversion that a confirmed migration will use."""
    from dataclasses import replace
    if rows:
        defaults = PlateSceneProfile()
        profile = replace(profile, flare_strength=0., **{k:getattr(defaults,k) for k in FRAME_RAIN})
    return current_scene(profile, discard_conflicts=bool(rows))


def _review_recipe(profile, parent, raw):
    rows = migration_rows(profile, raw)
    if rows and not confirm_migration(parent, rows):
        raise MigrationCancelled
    return proposed_profile(profile, rows), bool(rows) or not is_current(profile)


def import_recipe(profile, parent, raw=None):
    return _review_recipe(profile, parent, raw)[0]


def preset_source(raw, role='train'):
    from ..training.pz1_material_recipe import saved_effects
    from ..training.dataset_augmentation import augmentation_profile_from_mapping
    nested = saved_effects(raw, role)
    if nested is not None:
        raw = nested
    data = raw.get('profile', raw)
    if not isinstance(data, dict) or not (PlateSceneProfile.__dataclass_fields__.keys() & data.keys()):
        raise ValueError(EFFECTS["file_error"])
    loaded = augmentation_profile_from_mapping(raw, target="char")
    return loaded, raw, nested is not None


def import_preset(path, parent, role='train'):
    from ..training.dataset_augmentation import read_augmentation_preset
    loaded, raw, protected = preset_source(read_augmentation_preset(path), role)
    profile, legacy = _review_recipe(loaded, parent, raw)
    return profile, legacy or protected


def fields(editor, key):
    """One owner for each current field. Photograph controls are left alone."""
    legacy = editor._legacy_fields
    local = controls(editor, key)
    if key == "dirt" or key == "geometry" or key == "mounts":
        return local
    if key == "material":
        relief = [f for f in legacy("relief") if f.get("var") is editor.dark_relief_var or f["type"] == "profile_curve"]
        from ..training.plate_scene_profile import RELIEF_LABEL
        return local + [dict(f,label=RELIEF_LABEL+" [mm]", scene_key="dark_relief_strength",
                             hint=SCENE_GUIDE["raised"]) if f.get("var") is editor.dark_relief_var else f
                        for f in relief]
    if key == "relief":
        return []
    if key == "weather":
        return local
    if key == "sensor":
        camera = [f for f in legacy("illumination") if f.get("var") is editor.scene_camera_z_var]
        movement = [f for f in local if f["scene_key"].startswith("motion_")]
        optics = [f for f in local if f["scene_key"] in OPTICAL_KEYS]
        return (camera + [dict(type="section",label=EFFECTS["motion"])] + movement
                + [dict(type="section", label=EFFECTS["camera_optics"])] + optics + legacy("geometry") + legacy("sensor"))
    if key == "illumination":
        return local + [f for f in legacy(key) if f.get("var") is not editor.scene_camera_z_var and f.get("label") != "Układ sceny"]
    return legacy(key)


_SURFACE_HELP = {"scratches","wear","sand_impacts","air_motion","drops","air_rain","camera_snow"}
_DAMAGE_HELP = {"corrosion","dents",*RUST_SITES}


def guide(key):
    if key in ('dent_peeling','plate_seal'):return key
    if key in HOUSING_KEYS:return 'lamp_housing'
    if key.startswith('lamp') and key.endswith('_dirt'):return 'lamp_dirt'
    if key.startswith('lamp') and key.endswith('_damage'):return 'lamp_damage'
    if key in ("dent_count", "dent_mm"):
        return "dents"
    if key in RUST_SITES:
        return key
    if key in ("air_rain","camera_snow"):
        return key
    if key in ("scratches","wear","sand_impacts","corrosion"):
        return key
    if key in ("air_phase","air_direction"):
        return "air_motion"
    if key.startswith("air_"):
        return key if key in ("air_tint","air_scatter") else "air"
    if key in ("lamp_layout","double_layout"):
        return "layout"
    if key in ("ink_gloss","strap_gloss","gloss"):
        return key
    if key.startswith("motion_"):
        return "motion"
    if key.startswith("lamp"):
        return "lamp"
    if key=="dark_relief_strength":
        return "raised"
    if key=="water_spots":
        return key
    if key in ("plate_dust","plate_insects"):
        return "plate_soil"
    if key in ("glass_dust","glass_insects"):
        return "glass_soil"
    if key in OPTICAL_KEYS:
        return key
    if key == "camera_drops":
        return "drops"
    if key in ("rain_alpha","rain_lens_strength"):
        return "lens"
    if key=="tyndall_strength":
        return "tyndall"
    if key in ("bend_mm","vertical_mm","asymmetry"):
        return "bend"
    if key=="rim_mm":
        return "rim"
    if key.startswith("strap_") or key=="pressure_mm":
        return "strap"
    if key.startswith("mud_"):
        return "mud"
    if key.startswith("camera_"):
        return "camera"
    return {"wet_plate":"wet","plate_snow":"snow","slush":"snow",
            "plate_frost":"frost","plate_ice":"ice"}.get(key,"damage")


def controls(editor, category):
    items=[]
    specs = [s for s in PARAMETERS if s.group==category]
    if category=="weather":
        air = ("air_fog","air_dust","air_tint","air_smoke","air_phase","air_direction",
               "air_rain","camera_snow","air_scatter")
        specs.sort(key=lambda s:air.index(s.key) if s.key in air else
                   len(air)+int(s.key.startswith("camera_")))
    if category=="mounts":
        specs.insert(1,specs.pop(next(i for i,s in enumerate(specs) if s.key=="strap_gloss")))
        by_key = {s.key:s for s in specs}
        ages = {parent:by_key[k] for k,(parent,_) in RUST_SITES.items()}
        ordered = []
        for s in specs:
            if s.key in RUST_SITES or s.key in ("dent_count","dent_peeling"):
                continue
            if s.key=="dent_mm":
                ordered.append(by_key["dent_count"])
            ordered.append(s)
            if s.key=='dent_mm':ordered.append(by_key['dent_peeling'])
            if s.key in ages:
                ordered.append(ages[s.key])
        specs = ordered
    for spec in specs:
        if spec.key=="air_fog":
            items.append(dict(type="section",label=EFFECTS["air"]))
        if spec.key in ("mud_mm","plate_insects","glass_insects"):
            items.append(dict(type="section",label={"mud_mm":"Błoto","plate_insects":"Na tablicy",
                                                   "glass_insects":"Na szybie"}[spec.key]))
        if spec.key in ("wet_plate","camera_drops"):
            items.append(dict(type="section",label="Na tablicy" if spec.key=="wet_plate" else "Przed kamerą"))
        label=spec.label+(f" [{spec.unit}]" if spec.unit else "")
        items.append({"type":"check" if spec.key in BOOLEAN_FIELDS else "slider", "label":label, "scene_key":spec.key,
                      "var":editor._scene_controls[spec.key], "from":spec.minimum,
                      "to":spec.maximum,"step":spec.step, "hint":SCENE_GUIDE[guide(spec.key)]})
        if spec.key=="strap_count":
            items.append(dict(type="choice",label="Materiał opaski",choices=list(TIES.items()),
                              scene_key="strap_material",hint=SCENE_GUIDE["strap"],
                              var=editor._scene_controls["strap_material"]))
    return items


def damage_row(editor,line,key):
    """Keep disabled children in the grid, with their own contextual help."""
    from . import z4_effects_ui as ui
    if key in RUST_SITES:
        label = line.controls[0]
        label.configure(text=EFFECTS["rust_age"])
        label.grid_configure(padx=(ui.px(line,10),0))
    parents = ("dent_count",) if key=="dent_mm" else damage_requires(key)
    variables = [editor._scene_controls[k] for k in parents]
    def update(*_):
        state = "!disabled" if all(v.get() for v in variables) else "disabled"
        for item in line.controls:
            item.state([state])
    for var in variables:
        ui.watch_value(line,var,update)
    update()


def lamp_rows(editor, parent, fields):
    """Retain both channels. A switch updates state without moving any row."""
    from tkinter import ttk
    from . import z4_effects_ui as ui
    variables = editor._scene_controls
    scene = getattr(getattr(editor._observer,"session",None),"scene",None)
    geometry = scene.base.reference.get("geometry_id","car_single") if scene else "car_single"
    choices = {}
    for row,(key,options) in enumerate((("lamp_layout",LAMP_LAYOUTS),("double_layout",DOUBLE_LAYOUTS))):
        label = EFFECTS[key]
        editor._help_keys[label] = key
        editor._inspector_field_hints[label] = SCENE_GUIDE["layout"]
        choices[key] = editor._add_inspector_choice(parent,row,label,variables[key],options)

    selected = tk.IntVar(parent,value=getattr(editor,"_lamp_index",1))
    panels = {}
    horizontal = []
    def select():
        editor._lamp_index = selected.get()
        for index,panel in panels.items():
            if index==selected.get():
                panel.grid()
            else:
                panel.grid_remove()
    tabs = editor._lamp_tabs = ui.segments(parent,selected,((i,EFFECTS['plate_light_name'].format(index=i)) for i in (1,2)),select)
    tabs.grid(row=2,column=0,sticky="ew",pady=(0,ui.px(parent,6)))
    for i in (1,2):
        prefix = f"lamp{i}_"
        toggle,*settings = [f for f in fields if f.get("scene_key","").startswith(prefix)]
        panel = panels[i] = ttk.Frame(parent)
        panel.grid(row=3,column=0,columnspan=3,sticky="ew")
        panel.columnconfigure(0,weight=1)
        header = ttk.Frame(panel)
        header.grid(row=0,column=0,columnspan=3,sticky="ew")
        header.columnconfigure(0,weight=1)
        switch = ui.switch(header,text=toggle["label"].split(' · ',1)[-1],variable=toggle["var"])
        switch.grid(row=0,column=0,sticky="w",pady=ui.px(panel,4))
        rgb = tuple(variables[prefix+c] for c in ("red","green","blue"))
        ui.source_sample(header,rgb,255.).grid(row=0,column=1,sticky="e")
        ui.source_status(tabs.items[i],EFFECTS['plate_light_name'].format(index=i),toggle["var"])
        label=EFFECTS['lamp_housing']
        editor._help_keys[label]=prefix+'housing'
        editor._inspector_field_hints[label]=SCENE_GUIDE['lamp_housing']
        housing=editor._add_inspector_choice(panel,1,label,variables[prefix+'housing'],HOUSINGS)
        cells = [child for child in housing.winfo_children() if isinstance(child,ttk.Combobox)]
        from .z4_lamp_characteristic import LampCharacteristic
        diagram=LampCharacteristic(panel,editor,i)
        diagram.grid(row=2,column=0,columnspan=3,sticky='ew')
        for row,field in enumerate(settings,3):
            label = field["label"].split(" · ",1)[-1]
            editor._help_keys[label] = field["scene_key"]
            editor._inspector_field_hints[label] = field["hint"]
            line = editor._add_inspector_slider(panel,row,label,field["var"],
                                                field["from"],field["to"],field["step"])
            cells.extend(line.controls)
            if i==1 and field["scene_key"] in ("lamp1_position","lamp1_aim_x"):
                horizontal.append(line)
        def enabled(*_,controls=cells,var=toggle["var"]):
            for item in controls:
                item.state(["!disabled" if var.get() else "disabled"])
        ui.watch_value(panel,toggle["var"],enabled)
        enabled()

    def layout(*_):
        mode = variables["lamp_layout"].get()
        kind = resolve_layout(mode,variables["double_layout"].get(),geometry)
        pair = kind in ("pair","bolts")
        if mode=="auto" and geometry=="car_double":
            choices["double_layout"].grid()
        else:
            choices["double_layout"].grid_remove()
        if pair:
            tabs.grid()
        else:
            selected.set(1)
            tabs.grid_remove()
        for line in horizontal:
            if pair:
                line.grid()
            else:
                line.grid_remove()
        select()
    for key in choices:
        ui.watch_value(parent,variables[key],layout)
    layout()


# Only bundled samples. A help request never starts a preview or touches the RNG.
_EXAMPLES = {
    'plate_seal': (('seal_off','Bez nalepki'),('seal_on','Nalepka holograficzna')),
    'dent_peeling': (('peeling_off','Bez łuszczenia'),('peeling_on','Łuszczenie przy wgnieceniu')),
    'lamp_housing': (('bulb','Żarówka'),('led','LED')),
    'lamp_dirt': (('bulb','Klosz bez osadu'),('dirty','Zabrudzenie klosza · 70%')),
    'lamp_damage': (('led','Lampka bez uszkodzenia'),('damaged','Uszkodzenie lampki · 70%')),
    "gloss": (("matte", "Matowa blacha"), ("shine", "Połysk powierzchni · 100%")),
    "ink_gloss": (("matte", "Matowe znaki"), ("ink", "Połysk znaków · 100%")),
    "strap_gloss": (("matte_strap", "Matowa opaska"), ("shine_strap", "Połysk opaski · 100%")),
    "motion": (("plain", "Postój"), ("motion", "36 km/h · 1 ms"),
               ("motion2", "36 km/h · 2 ms"), ("motion90", "36 km/h · 1 ms · 90°")),
    "lamp": (("night", "Lampki wyłączone"), ("l1", "Podświetlenie 1"), ("l2", "Podświetlenie 2"), ("pair", "Obie lampki")),
    "layout": (("mini", "Dwurzędowa · lampka LED"), ("frame", "Dwurzędowa · ramka LED"),
               ("two", "Jednorzędowa · dwie lampki"), ("short", "Zmniejszona · lampka LED"),
               ("rear", "Motocykl · lampa tylna"), ("moped", "Motorower · lampa tylna"),
               ("miniMoto", "Motocykl · lampka LED"), ("bolts", "Motocykl · śruby LED M6")),
    "air": (("clean", "Bez kłębu"), ("fog", "Mgła"), ("dust", "Kurz w powietrzu"), ("smoke", "Dym")),
    "air_motion": (("early", "Rozwój kłębu · 10%"), ("late", "Rozwój kłębu · 72%"),
                   ("breeze", "Wiatr w prawo · 0,15"), ("gust", "Wiatr w prawo · 0,95")),
    "air_rain": (("rain0","Bez deszczu"), ("rain3D","Deszcz w świetle reflektorów"),
                 ("rain1","Ekspozycja · 1 ms"), ("rain5","Ekspozycja · 5 ms")),
    "camera_snow": (("snow0","Bez śniegu"), ("snow3D","Śnieg w świetle reflektorów"),
                    ("snow1","Ekspozycja · 1 ms"), ("snow5","Ekspozycja · 5 ms")),
    "air_tint": (("cool", "Chłodniejszy odcień"), ("warm", "Cieplejszy odcień")),
    "air_scatter": (("highOff", "Widok 3D · 0%"), ("oblique", "Widok 3D · 94%"),
                    ("scatter0", "Reflektor · 0%"), ("scatter100", "Reflektor · 100%"),
                    ("local0", "Lampki · 0%"), ("local100", "Lampki · 100%")),
    "raised": (("flat", "Płaski nadruk"), ("left", "Wytłoczenie · 1,84 mm"),
               ("left", "Światło z lewej"), ("right", "Światło z prawej")),
    "water_spots": (("plain", "Sucha tablica"), ("water", "Plamy wody na tablicy")),
    "plate_soil": (("plate_bugs", "Owady na tablicy"), ("plate_dust", "Kurz na tablicy")),
    "glass_soil": (("glass_bugs", "Owady na szybie"), ("glass_dust", "Kurz na szybie")),
    "bend": (("concave", "Środek dalej · −23 mm"), ("convex", "Środek bliżej · +23 mm")),
    "damage": (("sheet", "Przed uszkodzeniem"), ("dent", "Wgniecenie · 8 mm")),
    "scratches": (("clean","Bez przytarć"), ("scratch","Rysy i przytarcia · 84%"),
                  ("scratch","Odsłonięty podkład i metal"), ("grazing","Światło z boku")),
    "wear": (("clean","Bez zużycia"), ("wear","Zużycie · 84%"),
             ("clean","Krawędź znaku"), ("wear","Wytarta krawędź")),
    "sand_impacts": (("clean","Bez odprysków"), ("sand","Uderzenia piasku · 90%"),
                     ("clean","Nienaruszona powłoka"), ("sand","Wżery i odpryski")),
    "corrosion": tuple((f"edge{extent}_{age}",f"Brzegi · {extent}% · wiek {age}%")
                       for age in (30,95) for extent in (25,85)),
    "dents": (("dents1_6","1 wgniecenie · 6 mm"),("dents5_6","5 wgnieceń · 6 mm"),
              ("dents5_2","5 wgnieceń · 2 mm"),("dents5_8","5 wgnieceń · 8 mm")),
    **{key:tuple((key+str(age),f"Wiek korozji · {age}%") for age in (0,30,65,95))
       for key in RUST_SITES},
    "strap": (("belt", "Opaska czarna"), ("clear", "Opaska półprzezroczysta"),
              ("opaque", "Biel wskazuje zasłonięcie"), ("attenuation", "Jaśniejsze obszary tłumią więcej światła")),
    "rim": (("sheet", "Płaski brzeg"), ("rim", "Rant · 2,8 mm")),
    "mud": (("pair", "Czysta tablica"), ("mud3", "0,50 mm · pokrycie 3%"),
            ("dry", "Suche grudki · 4 mm"), ("mud", "Mokre grudki · 4 mm")),
    "wet": (("plain", "Sucha tablica"), ("wet", "Mokra tablica")),
    "ice": (("pair", "Bez lodu"), ("ice", "Lód na tablicy")),
    "frost": (("pair", "Bez szronu"), ("frost", "Szron na tablicy")),
    "drops": (("clean", "Czysta szyba"), ("drops20", "Krople na szybie · 20%"),
              ("drops56", "Krople na szybie · 56%"), ("drops84", "Krople na szybie · 84%")),
    "snow": (("snow", "Śnieg na tablicy"), ("slush", "Mokry śnieg na tablicy")),
    "camera": (("camera_frost", "Szron przed kamerą"), ("camera_ice", "Lód przed kamerą"),
               ("drops", "Krople przed kamerą"), ("moved", "Te same krople po przesunięciu tablicy")),
    "lens": (("rain_plain", "Bez załamania"), ("rain_lens", "Z załamaniem światła")),
    "opacity": (("faint", "Widoczność kropli · 0,12"), ("rain_plain", "Widoczność kropli · 0,75")),
    "tyndall": (("tyndall0", "Deszcz i reflektor"), ("tyndall1", "Z efektem Tyndalla")),
    **{s.key: (("lit", "Bez tego efektu"), (s.key, s.label+" · 90%"))
       for s in PARAMETERS if s.key in OPTICAL_KEYS},
}


def illustrate(body, app, key, *, describe=False):
    from .z4_pz1_help import EXAMPLES, paragraph, px
    from PIL import Image, ImageTk
    from tkinter import ttk
    import json

    if key not in {"rain_alpha", "rain_lens_strength", "tyndall_strength", "strap_material","dark_relief_strength",
                   "lamp_layout","double_layout",*HOUSING_KEYS} and not any(
            key == item.key for item in PARAMETERS):
        return
    root = EXAMPLES.parent / "plate_scene_v2"
    category = guide(key)
    if describe or category == "lens":
        paragraph(body, SCENE_GUIDE[category])
    example = category
    if category in ('plate_seal','dent_peeling','dents','dent_age','rim_age','damage','rim',
                    'plate_soil','glass_soil'):
        root=EXAMPLES.parent/'plate_surface_v10'
    elif category in ('lamp_housing','lamp_dirt','lamp_damage'):
        root=EXAMPLES.parent/'plate_lamp_housing_v1'
    elif category in _DAMAGE_HELP:
        root = EXAMPLES.parent / "plate_scene_v9"
    elif category in _SURFACE_HELP:
        root = EXAMPLES.parent / "plate_scene_v8"
    elif category.startswith("air") or category == "layout":
        root = EXAMPLES.parent / "plate_scene_v7"
    elif category in ("wet","ice","frost","drops","lamp","raised","mud","water_spots","snow",
                      "motion","gloss","ink_gloss","strap_gloss","strap","bend"):
        root = EXAMPLES.parent / "plate_scene_v6"
    elif category in OPTICAL_KEYS:
        root = EXAMPLES.parent / "plate_scene_v5"
    if key == "rain_alpha":
        example = "opacity"
    group = ttk.Frame(body)
    group.pack(fill="x", pady=px(body, 6))
    for col in (0, 1):
        group.columnconfigure(col, weight=1, uniform="scene")
    width = px(body, 282)
    for i, (name, title) in enumerate(_EXAMPLES[example]):
        row, col = divmod(i, 2)
        with Image.open(root / (name + ".png")) as source:
            if row==1 and category in ("scratches","wear","sand_impacts"):
                # The same section of the same glyph on both sides.
                source = source.crop((374,8,654,192))
            if example == "rim":
                source = source.crop((0, 0, source.width // 2, source.height // 2))
            if example in ("gloss","ink_gloss","strap_gloss"):
                centre = source.width//2
                source = source.crop((centre-source.height//2,0,centre+source.height//2,source.height))
            size = (width, round(width * source.height / source.width))
            picture = ImageTk.PhotoImage(source.resize(size, Image.Resampling.LANCZOS), master=body)
        tile = ttk.Label(group, image=picture, padding=0)
        tile.image = picture
        tile.grid(row=row*2, column=col, padx=px(body, 4))
        ttk.Label(group, text=title, wraplength=width, justify="center", padding=0).grid(
            row=row*2+1, column=col, pady=(px(body, 4), px(body, 10)))
    if category in OPTICAL_KEYS or category in ("wet", "ice", "frost", "drops"):
        paragraph(body, SCENE_GUIDE["optic_note"])
    if example in ("bend", "damage"):
        sections = json.loads((root / "SOURCES.json").read_text("utf-8"))["sections"]
        for col, (name, _) in enumerate(_EXAMPLES[example]):
            height = px(body, 68)
            plot = tk.Canvas(group, width=width, height=height, bd=0, highlightthickness=0,
                             background=app.palette["bg"], takefocus=False)
            plot.grid(row=2, column=col)
            line = sections["flat" if name == "base" else name]
            plot.create_line(0, height/2, width, height/2, fill=app.palette["muted"], dash=(3, 5))
            plot.create_line([(width*(.5+x/540), height*(.5-z/52)) for x, z in line],
                             width=px(body, 2), fill=app.palette["fg"])
        location = "środek tablicy" if example == "bend" else "wgniecenie"
        paragraph(body, f"Przekrój przez {location}. Kamera jest u góry. Dla czytelności powiększono głębokość.")
    if example in ("tyndall", "opacity", "lens"):
        # A small change on bright enamel can be difficult to spot.
        # Plot actual per-column differences of the two frozen examples.
        change = json.loads((root / "SOURCES.json").read_text("utf-8"))["brightness_change"][example]
        high = max(change)
        height = px(body, 52)
        chart = tk.Canvas(body, width=width*2, height=height, bd=0, highlightthickness=0,
                          background=app.palette["bg"], takefocus=False)
        chart.pack(pady=(0, 4))
        chart.create_line(0, height-2, width*2, height-2, fill=app.palette["muted"])
        chart.create_line([(i*width*2/(len(change)-1), height-2-v*(height-6)/high)
                           for i, v in enumerate(change)], width=px(body, 2), fill=app.palette["fg"])
        peak = f"{high:.1f}".replace(".", ",")
        paragraph(body, "Wykres pokazuje, gdzie zmieniła się jasność obrazu. "
                        f"Największa średnia różnica w kolumnie to {peak} w skali 0–255.")
    if category in ("strap", "damage", "rim", "bend", "mud"):
        paragraph(body, "Wymiary są przybliżone. Przykład pokazuje model tablicy o szerokości 520 mm.")


def section_view(canvas, rect, mode, tracks):
    """Enlarge the registered sections independently of the lamp/camera framing."""
    x0, y0, x1, y1 = rect
    x0 += 10
    width = min(360, (x1 - x0) * .32)
    height = min(120, y1 - y0 - 8)
    if height < 55 or width < 130:
        return
    top = y0 + 4
    tags = ("aug_overlay", "scene_projection", "section_detail")
    canvas.create_rectangle(x0, top, x0 + width, top + height, fill="#0b181e", outline="#33444d", tags=tags)
    canvas.create_text(x0+8, top+3, anchor="nw", text="Przekrój " + mode.upper(), font=("Segoe UI", 8),
                       fill="#d7dde1", tags=tags)
    coord = 0 if mode == "xz" else 1
    lines = tracks["plate"] + tracks["straps"]
    points = [p for line in lines for p in line]
    low = min(p[coord] for p in points)
    span = max(.001, max(p[coord] for p in points) - low)
    depth = max(.02, max(abs(p[2]) for p in points))
    cy = top + (height + 20) / 2
    canvas.create_line(x0+6, cy, x0+width-6, cy, fill="#58757c", dash=(3, 5), tags=tags)
    for group, color in (("plate", "#65bba0"), ("straps", "#ffcb62")):
        for line in tracks[group]:
            coords = [(x0+8+(p[coord]-low)*(width-16)/span, cy-p[2]*(height-30)/2/depth) for p in line]
            canvas.create_line(coords, fill=color, tags=tags)
