"""Hardware query without importing torch, CUDA, Tk or models into the daemon."""
import csv
import os
import platform
import shutil
import subprocess
import sys

from .common import versions, runtime_signature


def hardware(root):
    import psutil
    memory = psutil.virtual_memory()
    gpus = []
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            result = subprocess.run([executable, "--query-gpu=index,name,memory.total,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
            for row in csv.reader(result.stdout.splitlines()):
                gpus.append(dict(index=int(row[0]), name=row[1].strip(), memory_gb=float(row[2])/1024,
                    free_gb=float(row[3])/1024, temperature_c=float(row[4]) if row[4].strip().isdigit() else None))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return dict(cpu=platform.processor(), ram_total=memory.total, ram_available=memory.available,
        disk_free=shutil.disk_usage(root).free, gpus=gpus, pid=os.getpid(),
        daemon_rss=psutil.Process().memory_info().rss, torch_loaded="torch" in sys.modules,
        tkinter_loaded="tkinter" in sys.modules)


def software():
    from .dynamic_mz import capability,FEATURE
    return dict(api=1, versions=versions(), runtime=runtime_signature(), platform=platform.platform(),features={FEATURE:capability()})

