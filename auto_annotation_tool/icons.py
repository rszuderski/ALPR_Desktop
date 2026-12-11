#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared GUI icon manager. Offline upstream Lucide assets and legacy text labels.
Licenses and the pinned upstream revision are in assets/lucide.
"""

from pathlib import Path
import tkinter as tk
from PIL import Image, ImageTk


class IconManager:
    """Theme/DPI aware image cache with compatible legacy text labels."""
    
    @classmethod
    def get_image(cls, icon_name: str, size=(24, 24), *, master=None, color='#ffffff',rotation=0):
        """Offline Lucide 1.88.0; recolor upstream raster alpha, never redraw paths."""
        master=master or tk._default_root
        if master is None:return ''
        logical=int(size if isinstance(size,int) else size[0])
        physical=max(1,round(logical*master.winfo_fpixels('1i')/96))
        available=(16,20,24,32,40,48,64,80,96)
        source=next((v for v in available if v>=physical),available[-1])
        path=Path(__file__).parent/'assets/lucide/icons'/f'{icon_name}-{source}.png'
        cache=getattr(cls,'_images',None)
        if cache is None:cls._images=cache={}
        key=(master.tk,icon_name,physical,color,rotation)
        if key not in cache:
            if not path.is_file():cache[key]='';return ''
            with Image.open(path) as raw:alpha=raw.getchannel('A').resize((physical,physical),Image.Resampling.LANCZOS)
            image=Image.new('RGBA',(physical,physical),color);image.putalpha(alpha)
            if rotation:image=image.rotate(rotation)
            cache[key]=ImageTk.PhotoImage(image,master=master)
        return cache[key]

    @classmethod
    def get(cls, name):
        """Zwraca puste stringi lub absolutnie minimalne znaczniki."""
        mapping = {
            "car": "[ AUTO ]",
            "cut": "[ WYTNIJ ]", 
            "training": "[ TRENING ]", 
            "check": "[ WALIDACJA ]", 
            "trophy": "[ RANKING ]", 
            "info": "", 
            "stop": "", 
            "play": "", 
            "save": "[ EKSPORT ]", 
            "eye": "[ PODGLĄD ]"
        }
        return mapping.get(name, "")

    @classmethod
    def test_emoji_support(cls, root):
        pass
