"""Keep the existing PZ1 dialogs inside the current monitor work area."""
import sys


def fit_dialog(window,parent,*,width=None,height=None,margin=16,scale=False):
    window.update_idletasks()
    factor=window.winfo_fpixels('1i')/96 if scale else 1
    left=top=0;right=window.winfo_screenwidth();bottom=window.winfo_screenheight()
    if sys.platform=='win32':
        try:
            import ctypes
            from ctypes import wintypes
            class MonitorInfo(ctypes.Structure):
                _fields_=[('size',wintypes.DWORD),('monitor',wintypes.RECT),('work',wintypes.RECT),('flags',wintypes.DWORD)]
            user=ctypes.windll.user32
            user.MonitorFromWindow.argtypes=[wintypes.HWND,wintypes.DWORD]
            user.MonitorFromWindow.restype=wintypes.HANDLE
            info=MonitorInfo();info.size=ctypes.sizeof(info)
            user.GetMonitorInfoW.argtypes=[wintypes.HANDLE,ctypes.POINTER(MonitorInfo)]
            if user.GetMonitorInfoW(user.MonitorFromWindow(parent.winfo_id(),2),ctypes.byref(info)):
                left,top,right,bottom=info.work.left,info.work.top,info.work.right,info.work.bottom
        except (AttributeError,OSError):pass
    w=min(round(width*factor) if width else window.winfo_reqwidth(),right-left-2*margin-16)
    h=min(round(height*factor) if height else window.winfo_reqheight(),bottom-top-2*margin-40)
    minimum=window.minsize();window.minsize(min(minimum[0],w),min(minimum[1],h))
    x=parent.winfo_rootx()+(parent.winfo_width()-w)//2
    y=parent.winfo_rooty()+(parent.winfo_height()-h)//2
    x=max(left+margin,min(x,right-w-margin-16));y=max(top+margin,min(y,bottom-h-margin-40))
    window.geometry(f'{w}x{h}{x:+d}{y:+d}')
