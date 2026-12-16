"""Read the desktop's existing device choice from workers without calling Tk."""
import os
import re
import sys
import weakref

_desktop = None


def attach(app):
    global _desktop
    _desktop = weakref.ref(app)
    def selected(*_):
        app._compute_device = str(app.global_yolo_device_var.get() or "Auto")
    selected()
    app.global_yolo_device_var.trace_add("write", selected)


def preference():
    app = _desktop() if _desktop else None
    return getattr(app, "_compute_device", "Auto")


def selection(label=None):
    value = str(label or preference()).lower()
    return "cpu" if value.startswith("cpu") else "gpu" if value.startswith("cuda:") else "auto"


def cuda_device():
    match = re.match(r"cuda:(\d+)\b", preference(), flags=re.I)
    return match.group().lower() if match else "cuda:0"


def cuda_allowed():
    return selection() != "cpu"


def discover():
    """NVML is observational. Only a running CUDA runtime can assert its own ordering."""
    from .training.resource_monitor import sample_system_gpu_memory
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_initialized():
        return [(cuda.get_device_name(i), cuda.get_device_properties(i).total_memory / 2**30)
                for i in range(cuda.device_count())]
    rows = sample_system_gpu_memory().get("devices", [])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if len(rows) == 1 and (visible is None or visible.strip() == "0"):
        return [(rows[0]["name"], rows[0].get("total_mib", 0) / 1024)]
    if not rows or visible in ("", "-1"):
        return []
    # CUDA ordinals can differ from NVML indices. On multi-adapter systems
    # query device metadata only, without retaining CUDA state in Desktop.
    import subprocess
    import json
    probe = ("import torch,json; c=torch.cuda; "
             "print(json.dumps([(c.get_device_name(i),c.get_device_properties(i).total_memory/2**30)"
             " for i in range(c.device_count())]))")
    if getattr(sys, "frozen", False):
        return []
    output = subprocess.check_output([sys.executable, "-I", "-c", probe], timeout=25,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return json.loads(output)


def check_adapter(description, requested=None):
    label = requested or preference()
    if selection(label) != "gpu":
        return
    match = re.fullmatch(r"cuda:\d+\s+\((.+)\)", label, flags=re.I)
    renderer = description.get("name", "").casefold()
    if not match or match[1].casefold() not in renderer:
        raise RuntimeError(f"OpenGL · {description.get('name')} · wymagane urządzenie {label}")
    app = _desktop() if _desktop else None
    profiles = getattr(app, "_global_yolo_device_profiles_cache", ())
    if sum(row["name"].casefold() == match[1].casefold() for row in profiles) > 1:
        raise RuntimeError(f"OpenGL · niejednoznaczna identyfikacja urządzenia {label}")


def submit_preview(editor, job, name):
    """Submit from the Tk thread. A GL preview already owns the generator queue."""
    import threading
    app = _desktop() if _desktop else None
    if (getattr(editor, "_preview_renderer", None) is not None
            or app is None or not cuda_allowed()):
        threading.Thread(target=job, name=name, daemon=True).start()
        return ""

    # A real photograph and its 2x2 dialog use one local CUDA slot. Poll
    # from the application root so destroying either modal cannot lose it.
    from concurrent.futures import ThreadPoolExecutor
    owner = f"z4.photos.{id(editor)}"
    queue = getattr(editor, "_photo_queue", None)
    if queue is not None:
        pool, tasks = queue
        tasks.append(pool.submit(job))
        return ""
    ok, reason = app.try_begin_exclusive_operation(owner, "Efekty obrazu")
    if not ok:
        return reason
    pool = None

    def release():
        from .training.augmentation_compute import clear_light_cache
        editor._photo_queue = None
        try:
            if pool:
                pool.shutdown(wait=False)
            clear_light_cache()
        finally:
            app.end_exclusive_operation(owner)

    def poll():
        tasks[:] = [task for task in tasks if not task.done()]
        if tasks:
            app.root.after(25, poll)
        else:
            release()

    try:
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        tasks = [pool.submit(job)]
        editor._photo_queue = pool, tasks
        app.root.after(25, poll)
    except Exception:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
        release()
        raise
    return ""
