"""Lightweight ALPR transport. Importing this package never loads the GUI or ML."""
import sys
from pathlib import Path

# Offline discovery/tray support, without a second Python or ML environment.
_support = Path(__file__).resolve().parents[1] / 'worker_support' / f'cp{sys.version_info.major}{sys.version_info.minor}-win_amd64'
if sys.platform == 'win32' and _support.is_dir():
    sys.path.insert(1, str(_support))

API_VERSION = 1
JOB_SCHEMA = "alpr.compute.training.v1"

