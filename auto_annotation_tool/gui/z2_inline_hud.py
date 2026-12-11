"""Text-only context shared by windowed and fullscreen previews."""

import tkinter.font as tkfont


def fit_text(text, font, width):
    """Middle ellipsis keeps both the registration prefix and file suffix."""
    text = str(text)
    if font.measure(text) <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        count = (low + high + 1) // 2
        head = (count + 1) // 2
        tail = count // 2
        candidate = text[:head] + "…" + (text[-tail:] if tail else "")
        if font.measure(candidate) <= width:
            low = count
        else:
            high = count - 1
    head, tail = (low + 1) // 2, low // 2
    return text[:head] + "…" + (text[-tail:] if tail else "")


def draw_inline_context(owner, canvas, *, left, top, right, combo_width, combo_height):
    """Draw context at the left edge; return a collision-free status position."""
    context = owner._get_preview_legend_context()
    annotation = owner._get_preview_annotation()
    filename = str(getattr(annotation, "filename", "") or context.get("filename", ""))
    if annotation is not None and getattr(owner,'_resource_list_filters',None) is not None:
        from .resource_list_presentation import describe
        filename=describe(owner,annotation)[0][1]
    image_count = str(context.get("image_text", "")).partition(":")[2].strip()
    image_number = image_count.partition("/")[0] or "0"
    # Use the same visible-list number as the list, including its zero padding.
    total = image_count.partition("/")[2]
    image_number = image_number.zfill(max(2, len(total)))
    fonts = getattr(owner, "_preview_inline_hud_fonts", None)
    if fonts is None:
        fonts = (
            tkfont.Font(owner.frame, family="Segoe UI", size=14, weight="bold"),
            tkfont.Font(owner.frame, family="Segoe UI", size=11, weight="bold"),
        )
        owner._preview_inline_hud_fonts = fonts
    file_font, count_font = fonts
    line_height = file_font.metrics("linespace")
    height = line_height + 3 + count_font.metrics("linespace")
    x, y = left + 12, top + 10
    combo_x = max(left + 12, right - combo_width - 12)
    available = combo_x - x - 20
    combo_y = y + max(0, (height - combo_height) / 2)
    wrapped_controls = available < 210
    if wrapped_controls:
        # Narrow panes wrap the controls, never the filename or the HUD anchor.
        available = max(40, right - x - 12)
        combo_y = y + height + 8

    tags = ("preview_overlay", "preview_plate_combo_overlay", "preview_inline_hud",
            getattr(canvas, "VIEWPORT_FIXED_TAG", "preview_viewport_fixed"))

    def lettering(text, px, py, font, color, role):
        wrap=max(80,right-px-12) if role in ('preview_source_proposal','preview_auto_proposal') else 0
        # A glyph outline is legible on both white plates and dark photographs.
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            canvas.create_text(px + dx, py + dy, anchor="nw", text=text, font=font,
                               fill="#101820",width=wrap, tags=tags + ("preview_inline_hud_outline",))
        canvas.create_text(px, py, anchor="nw", text=text, font=font, fill=color,
                           width=wrap,tags=tags + (role,))

    number = f"{image_number}. "
    number_width = file_font.measure(number)
    lettering(number, x, y, file_font, "#ffd166", "preview_inline_hud_number")
    lettering(fit_text(filename, file_font, available - number_width), x + number_width,
              y, file_font, "#7ee7ff", "preview_inline_hud_filename")
    counters = [f"Zdjęcie {image_count}"]
    vehicle = str(context.get("vehicle_text", "")).partition(":")[2].strip()
    if vehicle and vehicle != "0/0":
        counters.append(f"Pojazd {vehicle}")
    pool = str(context.get("pool_text", "")).strip()
    lettering(fit_text("  ·  ".join(counters), count_font, available), x,
              y + line_height + 3, count_font, "#b6f5ce", "preview_inline_hud_counts")
    if annotation is not None:
        import json
        plates=getattr(owner,'_get_plate_detections',lambda a:[])(annotation)
        selected=getattr(owner,'_get_selected_plate_index_for_ann',lambda a:None)(annotation)
        if selected is not None and selected<len(plates):
            attrs=plates[selected].attributes or {}
            if attrs.get('source_pose_proposal'):
                height+=count_font.metrics('linespace')+4
                lettering('Pose źródłowe · Shift+Spacja: przyjmij',x,y+height-count_font.metrics('linespace'),count_font,'#ffd166','preview_source_proposal')
            elif attrs.get('auto_pose_proposal') or attrs.get('auto_proposal')=='true':
                height+=count_font.metrics('linespace')+4
                lettering('Pose MT · Shift+Spacja: przyjmij',x,y+height-count_font.metrics('linespace'),count_font,'#ffd166','preview_auto_proposal')
            else:
                from ..pose_geometry import geometry_warning
                plate=plates[selected]
                warning=geometry_warning(plate)
                is_bbox=not getattr(plate,'polygon',None) or (getattr(plate,'geometry',None) or {}).get('bbox_fallback')
                state=('BBOX · brak poprawnego Pose' if is_bbox else
                       'Pose · narożniki do kontroli' if warning else 'Pose aktywne')
                height+=count_font.metrics('linespace')+4
                lettering(state,
                          x,y+height-count_font.metrics('linespace'),count_font,
                          '#ffd166' if warning or is_bbox else '#b6f5ce','preview_geometry_state')
            # The active quad is already drawn by the editor. Only pending
            # geometry needs a second overlay; its source evidence stays stored.
            keys = ('source_pose_proposal','auto_pose_proposal')
            for key in keys:
                try:
                    points=json.loads(attrs.get(key,'null'))
                    if points:
                        mapped=[owner.preview_canvas.image_to_canvas_coords(*p) for p in points]
                        dpi=max(1.0,canvas.winfo_fpixels('1i')/96)
                        line=[v for p in mapped+[mapped[0]] for v in p]
                        canvas.create_line(*line,fill='#101820',width=5*dpi,tags=('preview_overlay','preview_reference_geometry'))
                        canvas.create_line(*line,fill='#ffae42',width=2*dpi,dash=(round(8*dpi),round(4*dpi)),tags=('preview_overlay','preview_reference_geometry','preview_pose_proposal'))
                except (ValueError,TypeError,AttributeError):pass
    for role in ('preview_source_proposal','preview_auto_proposal'):
        bounds=canvas.bbox(role)
        if bounds:height=max(height,bounds[3]-y)
    if wrapped_controls:
        combo_y=y+height+8
    owner._preview_hud_bottom_in_view = max(y + height, combo_y + combo_height) - top
    return combo_x, combo_y
