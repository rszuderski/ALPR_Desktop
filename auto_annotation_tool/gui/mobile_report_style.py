"""Local visual styles for the report workspace; never restyle the host app."""
from tkinter import ttk


def report_palette(parent):
    from .app_theme_definitions import THEME_DEFINITIONS, get_theme_palette
    values = get_theme_palette('light_visual_cs', THEME_DEFINITIONS)
    values.update(parent)
    values['border'] = values.get('panel_border', values['border'])
    return values


def configure(window, palette):
    from .web_slim_scrollbar import blend_hex_colors
    style = ttk.Style(window)
    bg, panel, fg = palette['bg'], palette['panel'], palette['fg']
    border, muted, accent = palette['border'], palette['muted'], palette['accent']
    style.configure('Report.TButton', background=panel, foreground=fg, borderwidth=1,
        bordercolor=border, lightcolor=panel, darkcolor=panel, padding=(12, 7),
        font=('Segoe UI', 10), focusthickness=1, focuscolor=accent)
    style.map('Report.TButton', background=[('pressed', palette['selection_bg']), ('active', palette['panel_alt']), ('!disabled', panel)],
        foreground=[('disabled', palette['muted_dim']), ('!disabled', fg)],
        bordercolor=[('focus', accent), ('!focus', border)],
        lightcolor=[('!disabled', panel)], darkcolor=[('!disabled', panel)])
    style.configure('Report.Quiet.TButton', padding=(9, 5), background=panel, foreground=muted,
        borderwidth=0, relief='flat', font=('Segoe UI', 9))
    style.map('Report.Quiet.TButton', background=[('active', palette['panel_alt']), ('!active', panel)],
        foreground=[('disabled', palette['muted_dim']), ('!disabled', muted)],
        bordercolor=[('!focus', panel), ('focus', border)], lightcolor=[('!disabled', panel)], darkcolor=[('!disabled', panel)])
    style.configure('Report.TNotebook', background=panel, borderwidth=0, tabmargins=(0, 0, 0, 0))
    style.configure('Report.TNotebook.Tab', padding=(10, 8), font=('Segoe UI', 9),
        background=panel, foreground=muted, borderwidth=0, lightcolor=panel, darkcolor=panel, bordercolor=border)
    style.map('Report.TNotebook.Tab', background=[('selected', panel), ('active', palette['panel_alt']), ('!selected', panel)],
        foreground=[('selected', accent), ('!selected', muted)],
        lightcolor=[('!disabled', panel)], darkcolor=[('!disabled', panel)], bordercolor=[('!disabled', border)])
    for orient in ('Horizontal', 'Vertical'):
        name=f'Report.{orient}.TScrollbar'
        thumb = blend_hex_colors(panel, palette.get('scrollbar_thumb', muted), .55)
        hover = blend_hex_colors(panel, palette.get('scrollbar_thumb_hover', muted), .75)
        style.configure(name, background=thumb, troughcolor=panel, bordercolor=panel,
            lightcolor=thumb, darkcolor=thumb, arrowcolor=muted, borderwidth=0, arrowsize=12)
        style.map(name, background=[('active', hover), ('!active', thumb)])
    style.configure('Report.Horizontal.TProgressbar', background=accent, troughcolor=palette['panel_alt'],
        bordercolor=palette['panel_alt'], lightcolor=accent, darkcolor=accent, borderwidth=0, thickness=5)


def apply_controls(widget):
    """Opt in only descendants of this report window to its scoped ttk styles."""
    kind = widget.winfo_class()
    if kind == 'TButton' and not str(widget.cget('style')):
        widget.configure(style='Report.TButton')
    elif kind == 'TNotebook':
        widget.configure(style='Report.TNotebook')
    elif kind == 'TScrollbar':
        direction = 'Horizontal' if str(widget.cget('orient')) == 'horizontal' else 'Vertical'
        widget.configure(style=f'Report.{direction}.TScrollbar')
    elif kind == 'TProgressbar':
        widget.configure(style='Report.Horizontal.TProgressbar')
    for child in widget.winfo_children():
        apply_controls(child)


def elide(text, face, width):
    """Fit a preview only; the original phone note remains available in full."""
    text = ' '.join(str(text).split())
    if face.measure(text) <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if face.measure(text[:mid] + '…') <= width:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + '…'
