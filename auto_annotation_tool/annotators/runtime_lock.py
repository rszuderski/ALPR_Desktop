"""Serialize use and replacement of Desktop's plate inference runtime."""
import threading
from functools import wraps
PLATE_RUNTIME_LOCK=threading.RLock()

def serialized(function):
    @wraps(function)
    def run(*args,**kwargs):
        with PLATE_RUNTIME_LOCK:return function(*args,**kwargs)
    return run
