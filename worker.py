"""ALPR Worker operators' entry point. Default: local TLS daemon, no GUI."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from alpr_worker.common import atomic_bytes, atomic_json, file_lock, local_root, read_json


def main(argv=None):
    parser = argparse.ArgumentParser(description="ALPR Worker — natywny trening MT/MZ przez TLS")
    parser.add_argument("--root", type=Path, default=local_root(), help="Lokalny magazyn Workera (poza repozytorium)")
    sub = parser.add_subparsers(dest="action")
    init = sub.add_parser("init", help="Utwórz certyfikat i konfigurację, bez zmian zapory")
    init.add_argument("--host", default="127.0.0.1"); init.add_argument("--port", type=int, default=8765); init.add_argument("--name")
    configure = sub.add_parser("configure", help="Zmień lokalny adres i certyfikat zatrzymanego Workera, zachowując zadania")
    configure.add_argument("--host", required=True); configure.add_argument("--port", type=int, default=8765); configure.add_argument("--name")
    for action in ("serve", "start", "stop", "status", "pair", "clients", "ui", "launch", "launcher-check"):
        sub.add_parser(action)
    revoke = sub.add_parser("revoke"); revoke.add_argument("client_id")
    trust = sub.add_parser("trust-model"); trust.add_argument("path", type=Path)
    index = sub.add_parser("index", help="Indeks SHA wskazanego istniejącego datasetu, bez modyfikowania źródeł")
    index.add_argument("path", type=Path)
    protect = sub.add_parser("protect", help="Odczytaj natywne rezerwacje i pochodzenie z lokalnego Workspace")
    protect.add_argument("workspace", type=Path)
    args = parser.parse_args(argv); root = args.root.resolve()
    if args.action == 'launcher-check':
        from alpr_worker.launcher import check
        return check()
    if args.action == 'launch':
        from alpr_worker.local import open_operator
        open_operator(enable=True,root=root)
        return 0
    if args.action == 'ui':
        from alpr_worker.operator import main as operator_main
        return operator_main(root)
    from alpr_worker.security import initialize
    if args.action == "configure":
        import shutil
        with file_lock(root / "daemon.lock", timeout=0):
            old = read_json(root / "config.json", {})
            stage = root / ("certificate_new_" + secrets.token_hex(4))
            new = initialize(stage, host=args.host, port=args.port, name=args.name or old.get("name"))
            if old:
                new["worker_id"] = old["worker_id"]
                atomic_json(stage / "config.json", new)
                doc = read_json(stage / "pairing.alprworker.json"); doc["worker_id"] = old["worker_id"]
                atomic_json(stage / "pairing.alprworker.json", doc)
            backup = root / "certificate_history" / (str(int(time.time())) + "_" + secrets.token_hex(3))
            backup.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "certificate.pem", "key.pem", "key.password.dpapi", "pairing.alprworker.json"):
                current = root / name
                if current.is_file():shutil.copyfile(current, backup / name)
                atomic_bytes(current, (stage / name).read_bytes())
        print("Adres i certyfikat zmienione; historia zadań zachowana. Zaimportuj nowy publiczny dokument na sparowanym Desktopie (bez nowego kodu). Zapory nie zmieniono.")
        return 0
    if args.action == "init":
        initialize(root, host=args.host, port=args.port, name=args.name)
        print("Konfiguracja:", root / "config.json")
        print("Publiczny dokument parowania:", root / "pairing.alprworker.json")
        return 0
    if not (root / "config.json").exists():
        initialize(root)
    if args.action in (None, "serve"):
        from alpr_worker.service import serve
        serve(root)
    elif args.action == "start":
        from alpr_worker.local import start
        print('Worker:', start(root))
    elif args.action == "stop":
        atomic_bytes(root / "stop.request", b"stop")
        print("Zlecono zatrzymanie demona. Aktywny trening pozostaje niezależny; jego anulowanie jest osobną operacją w Desktopie.")
    elif args.action == "status":
        info = read_json(root / "daemon.json", {})
        import psutil
        running = False
        try:
            process = psutil.Process(info["pid"])
            running = abs(process.create_time() - info["created"]) < .1 and str(Path(__file__).resolve()) in process.cmdline()
        except (KeyError, psutil.Error):
            pass
        print("Worker działa" if running else "Worker zatrzymany", info if running else "")
        for p in (root / "jobs").glob("*/state.json"):
            state = read_json(p); print(state["job_id"], state["status"], state.get("error", ""))
    elif args.action == "pair":
        code = secrets.token_urlsafe(12)
        with file_lock(root / "clients.lock"):
            atomic_json(root / "pair-code.json", dict(hash=hashlib.sha256(code.encode()).hexdigest(), expires=time.time()+300))
        print("Jednorazowy kod (ważny 5 minut):", code)
        print("Zaimportuj publiczny plik", root / "pairing.alprworker.json", "w Desktopie. Kod nie trafia do logu demona.")
    elif args.action in ("clients", "revoke"):
        with file_lock(root / "clients.lock"):
            clients = read_json(root / "clients.json", {})
            if args.action == "revoke":
                clients = {key: value for key, value in clients.items() if value["id"] != args.client_id}
                atomic_json(root / "clients.json", clients)
            for value in clients.values():
                print(value["id"], value["name"])
    elif args.action in ("trust-model", "index"):
        from alpr_worker.storage import Store
        store = Store(root)
        if args.action == "trust-model":
            if args.path.suffix.lower() != ".pt" or not args.path.is_file():
                raise ValueError("Wskaż istniejące, zaufane wagi PyTorch .pt.")
            asset = store.register(args.path, external=True)
            with file_lock(root / "trust.lock"):
                trusted = read_json(root / "trusted-models.json", {})
                trusted[asset["sha256"]] = dict(asset, name=args.path.name, trusted_at=time.time())
                atomic_json(root / "trusted-models.json", trusted)
            print("Zaufane wagi:", asset["sha256"], args.path.name)
        else:
            if not args.path.is_dir():
                raise ValueError("Wskaż katalog istniejącego datasetu.")
            count = 0
            for path in args.path.rglob("*"):
                if path.is_file() and not path.is_symlink() and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".txt", ".json", ".yaml"):
                    store.register(path, external=True); count += 1
            print("Zweryfikowane pliki do ponownego użycia:", count)
    elif args.action == "protect":
        from alpr_worker.prepare import snapshot_protection
        policy = snapshot_protection(args.workspace)
        atomic_json(root / "protection.json", dict(policy, checked_at=time.time()))
        print("Zapisano ochronę", len(policy["blocked_transfer"]), "SHA wyłączonych z transferu, z zachowaniem odrębnych rezerwacji train i val.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("ALPR Worker:", str(exc), file=sys.stderr)
        raise SystemExit(1)
