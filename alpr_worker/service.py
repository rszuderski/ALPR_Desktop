"""TLS API and durable single-executor queue. No GUI/ML imports in this process."""
from __future__ import annotations

import base64
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit, parse_qs

from . import API_VERSION
from .capabilities import software, hardware
from .common import CHUNK, MAX_JSON, TERMINAL, atomic_json, read_json, sha256, inside, valid_id, valid_sha, file_lock
from .contract import validate, resources, compatibility, validate_dataset_configuration
from .security import server_context
from .storage import Store


def alive(info, directory):
    import psutil
    try:
        process = psutil.Process(int(info["pid"]))
        return (abs(process.create_time() - float(info["created"])) < .1 and
                "alpr_worker.runner" in process.cmdline() and str(directory) in process.cmdline() and process.is_running())
    except (KeyError, ValueError, psutil.Error):
        return False


class Worker:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.config = read_json(self.root / "config.json")
        self.store = Store(self.root)
        self.jobs = self.root / "jobs"
        self.jobs.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.sw = software()
        self.cached_hardware = {}; self.hardware_at = 0
        self.pair_attempts = {}
        self.children = {}
        self.contacts = {}
        from .access import AccessRequests
        self.access = AccessRequests(self)

    def capabilities(self):
        if time.monotonic() - self.hardware_at > 5:
            self.cached_hardware = hardware(self.root)
            self.hardware_at = time.monotonic()
        return {**self.sw, **self.cached_hardware, "name": self.config["name"], "worker_id": self.config["worker_id"]}

    def authorize(self, token):
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        client = read_json(self.root / "clients.json", {}).get(token_hash)
        if client and client.get('session') and client['session'] != self.access.session:
            return None
        if client: self.contacts[client['id']] = time.time()
        return client

    def job_access(self, job, owner):
        from .policy import require
        client = next((v for v in read_json(self.root/'clients.json',{}).values() if v['id']==owner),None)
        if not client or (client.get('session') and client['session']!=self.access.session):
            raise ValueError('Zgoda stanowiska wygasła lub została odwołana. Zadanie nie zostanie uruchomione.')
        require(self.root,client,job,self.capabilities())

    def pair(self, payload, peer):
        recent = [t for t in self.pair_attempts.get(peer, []) if time.time() - t < 300]
        if len(recent) >= 5:
            raise ValueError("Zbyt wiele prób parowania. Odczekaj pięć minut.")
        self.pair_attempts[peer] = [*recent, time.time()]
        with file_lock(self.root / "clients.lock"):
            code = read_json(self.root / "pair-code.json", {})
            candidate = hashlib.sha256(str(payload.get("code", "")).encode()).hexdigest()
            if code.get("expires", 0) < time.time() or not hmac.compare_digest(code.get("hash", ""), candidate):
                raise ValueError("Kod parowania jest nieprawidłowy lub wygasł. Utwórz nowy kod na Workerze.")
            token = secrets.token_urlsafe(32)
            client = dict(id=secrets.token_hex(16), name=str(payload.get("name", "Desktop"))[:80], created=time.time())
            clients = read_json(self.root / "clients.json", {})
            clients[hashlib.sha256(token.encode()).hexdigest()] = client
            atomic_json(self.root / "clients.json", clients)
            atomic_json(self.root / "pair-code.json", {})
        return dict(token=token, client_id=client["id"], worker_id=self.config["worker_id"])

    def revoke(self, token):
        with file_lock(self.root / "clients.lock"):
            clients = read_json(self.root / "clients.json", {})
            clients.pop(hashlib.sha256(token.encode()).hexdigest(), None)
            atomic_json(self.root / "clients.json", clients)

    def states(self):
        return sorted([read_json(p) for p in self.jobs.glob("*/state.json")], key=lambda s: s["created"])

    def check(self, job):
        validate(job)
        from .dynamic_mz import validate_capability
        validate_capability(job,self.capabilities())
        differences = compatibility(job["requirements"], self.capabilities())
        if differences:
            raise ValueError("Stanowiska wymagają zgodnego runtime: " + "; ".join(differences))
        trusted = read_json(self.root / "trusted-models.json", {})
        for asset in (job["model"], job.get("resume")):
            if asset and asset["sha256"] not in trusted:
                raise ValueError("Wagi nie są zaufane na Workerze. Operator musi zatwierdzić konkretny plik w ustawieniach Workera (lokalne wagi modelu).")
        policy = read_json(self.root / "protection.json", {})
        protected = set(policy.get("blocked_transfer", []))
        for row in job["dataset"]["sources"]:
            denied = protected | set(policy.get("blocked_" + row["split"], []))
            if denied.intersection([row["sha256"], row["source_sha256"], *row.get("ancestry", [])]):
                raise ValueError("Lokalna rezerwacja Workera blokuje fotografię lub jej pochodną.")
        available = self.store.availability(resources(job))
        missing = sum(r["size"] - r["offset"] for r in available if not r["present"])
        # Native view may need independent copies of cached shared/external files.
        view = self.root / "datasets" / job["dataset"]["sha256"] / ".verified.json"
        view_budget = 0 if view.is_file() else sum(r["size"] for r in job["dataset"]["files"])
        reserve = max(512 * CHUNK, int(job["model"]["size"]) * (6 + int(job["parameters"]["epochs"]) // 10))
        if job.get('dynamic_mz'):
            reserve+=sum(r['size'] for r in job['dataset']['files'])+sum(r['size'] for r in job['dynamic_mz']['resume_files'])
            reserve+=int(job['model']['size'])*12*int(job['parameters']['epochs'])
        free = shutil.disk_usage(self.root).free
        if free < missing + view_budget + reserve:
            raise ValueError("Brakuje miejsca na brakujące zasoby, niezależny dataset i checkpointy.")
        return dict(resources=available, missing_bytes=missing, disk_free=free, required_free=missing+view_budget+reserve,
            queue=sum(s["status"] not in TERMINAL for s in self.states()), environment="compatible",
            model_trusted=True, dataset_sha256=job["dataset"]["sha256"])

    def submit(self, job, owner):
        directory = self.jobs / valid_id(job["job_id"])
        state = read_json(directory / "state.json")
        if state:
            if state["owner"] != owner or state["contract_sha256"] != job["contract_sha256"]:
                raise ValueError("Identyfikator zadania jest już przypisany do innej konfiguracji.")
            return state
        self.job_access(job,owner)
        report = self.check(job)
        if report["missing_bytes"] or any(not r["present"] for r in report["resources"]):
            raise ValueError("Brak pełnych zasobów. Dokończ transfer przed wysłaniem zadania.")
        atomic_json(directory / "contract.json", job)
        state = dict(job_id=job["job_id"], run_id=job["run"]["id"], owner=owner, name=job["run"].get("name", ""),
            contract_sha256=job["contract_sha256"], created=time.time(), status="queued", error="", received=False)
        atomic_json(directory / "state.json", state)
        return state

    def state(self, jid, owner):
        directory = self.jobs / valid_id(jid)
        state = read_json(directory / "state.json")
        if not state or state["owner"] != owner:
            raise ValueError("Nie znaleziono zadania tego stanowiska.")
        return directory, state

    def cancel(self, jid, owner, *, pause=False):
        directory, state = self.state(jid, owner)
        if state["status"] == "queued":
            state.update(status="cancelled", finished=time.time())
        elif state["status"] not in TERMINAL:
            atomic_json(directory / "control.json", dict(stop=not pause, pause=pause))
            state.update(cancel_requested=True, pause_requested=pause)
        atomic_json(directory / "state.json", state)
        return state

    def launch(self, state):
        directory = self.jobs / state["job_id"]
        job = read_json(directory / "contract.json")
        self.job_access(job,state['owner'])
        self.sw = software()
        self.check(job)  # integrity, environment and trust rechecked at execution boundary
        dataset = self.store.materialize(job["dataset"])
        validate_dataset_configuration(dataset, job)
        model = self.store.path(job["model"]["sha256"])
        resume = self.store.path(job["resume"]["sha256"]) if job.get("resume") else None
        if model is None or (job.get("resume") and resume is None):
            raise ValueError("Wagi zmieniły się przed uruchomieniem.")
        # Ultralytics dispatches file formats by suffix, not by their contents.
        def checkpoint_path(path, asset):
            if path.suffix.lower() == ".pt":
                return path
            target = self.root / "weights" / (asset["sha256"] + ".pt")
            if not target.is_file() or sha256(target) != asset["sha256"]:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                if sha256(target) != asset["sha256"]:
                    raise ValueError("Wagi zmieniły się podczas przygotowania.")
            return target
        model = checkpoint_path(model, job["model"])
        if resume:
            resume = checkpoint_path(resume, job["resume"])
        history = directory / "history"
        output = history / job["run"]["id"]
        if job.get('dynamic_mz'):
            from .dynamic_mz import restore_bundle
            restored=restore_bundle(job,self.store,output)
            if restored:resume=restored
        run = dict(job["run"], status="pending", output_dir=str(output), dataset_path=str(dataset), base_model=str(model),
            execution=dict(schema="alpr.execution.v1", job_id=job["job_id"], context=job["context"], contract_sha256=job["contract_sha256"], mode="worker"))
        native = dict(job["parameters"], history_dir=str(history), run_id=run["id"], model_file=str(model),
            dataset_path=str(dataset), resume_from=str(resume or ""), event_file=str(directory / "events.jsonl"),
            control_file=str(directory / "control.json"), resource_interval_s=2.0)
        if job.get('dynamic_mz'):native['dynamic_mz_source_proof']=job['dynamic_mz']['source_proof']
        atomic_json(directory / "run.json", run)
        atomic_json(directory / "native.json", native)
        atomic_json(directory / "control.json", dict(stop=False, pause=False))
        state.update(status="starting", started=time.time())
        atomic_json(directory / "state.json", state)
        env = os.environ.copy(); env["PYTHONIOENCODING"] = "utf-8"
        with (directory / "stdout.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-m", "alpr_worker.runner", str(directory)],
                cwd=str(Path(__file__).resolve().parents[1]), env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        import psutil
        atomic_json(directory / "process.json", dict(pid=process.pid, created=psutil.Process(process.pid).create_time()))
        self.children[state["job_id"]] = process

    def finalize(self, directory, state):
        end = read_json(directory / "exit.json", {})
        state.update(status=end.get("status", "interrupted"), finished=end.get("finished", time.time()), error=end.get("error", "Proces zakończył się bez potwierdzenia runtime. Sprawdź log i dostępne checkpointy."))
        if state["status"] not in TERMINAL:
            state["status"] = "cancelled" if state.get("cancel_requested") else "interrupted"
        result = self.result_manifest(directory, state)
        if state["status"] == "completed" and not any(r["path"].endswith("/weights/best.pt") for r in result["files"]):
            state.update(status="failed", error="Runtime nie pozostawił wymaganego best.pt.")
            result["status"] = state["status"]
        atomic_json(directory / "result.json", result)
        atomic_json(directory / "state.json", state)
        process = self.children.pop(state["job_id"], None)
        if process:
            process.poll()

    def result_manifest(self, directory, state):
        files = []
        native = read_json(directory / "native.json", {})
        cfg = Path(native.get("dataset_path", "")) / "data.yaml"
        if native.get("dataset_path") and cfg.is_file():
            target = directory / "dataset/data.yaml"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cfg, target)
        run_root = directory / "history" / state["run_id"]
        for path in sorted(run_root.rglob("*")) if run_root.exists() else []:
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(run_root):
                from .dynamic_mz import derived
                if derived(path.relative_to(run_root).as_posix()):continue
                files.append(dict(path="run/" + path.relative_to(run_root).as_posix(), sha256=sha256(path), size=path.stat().st_size))
        for name in ("history/training_history.json", "stdout.log", "events.jsonl", "contract.json", "exit.json", "dataset/data.yaml"):
            path = directory / name
            if path.is_file():
                files.append(dict(path=name, sha256=sha256(path), size=path.stat().st_size))
        return dict(schema="alpr.worker.results.v1", job_id=state["job_id"], contract_sha256=state["contract_sha256"],
            status=state["status"], error=state.get("error", ""), files=files, environment=self.sw)

    def tick(self):
        with self.lock:
            active = False
            for state in self.states():
                if state["status"] not in ("starting", "running"):
                    continue
                directory = self.jobs / state["job_id"]
                info = read_json(directory / "process.json", {})
                if alive(info, directory):
                    active = True
                    native_run = read_json(directory / "history/training_history.json", {}).get("runs", {}).get(state["run_id"], {})
                    if state["status"] != "running" and native_run.get("status") == "running":
                        state["status"] = "running"; atomic_json(directory / "state.json", state)
                elif not info and time.time() - state.get("started", 0) < 15:
                    active = True  # child writes PID before any heavy imports
                else:
                    self.finalize(directory, state)
            if active:
                return
            for state in self.states():
                if state["status"] != "queued":
                    continue
                # Admission does not weaken the native RAM checks. Keep the
                # job queued while even the native minimum cannot fit; allow
                # room for the separate interpreter before its own preflight.
                import psutil
                job = read_json(self.jobs / state["job_id"] / "contract.json")
                train_count = sum(r["split"] == "train" for r in job["dataset"]["sources"])
                memory = psutil.virtual_memory()
                native_min = max((4 if train_count >= 1000 else 2) * 1024**3, int(memory.total * .18))
                if memory.available < native_min + 512 * CHUNK:
                    reason = "Oczekiwanie na wolny RAM. Zwolnij pamięć na Workerze; parametry treningu pozostają bez zmian."
                    if state.get("waiting_reason") != reason:
                        state["waiting_reason"] = reason
                        atomic_json(self.jobs / state["job_id"] / "state.json", state)
                    return
                state.pop("waiting_reason", None)
                try:
                    self.launch(state)
                except Exception as exc:
                    state.update(status="failed", error=str(exc), finished=time.time())
                    directory = self.jobs / state["job_id"]
                    atomic_json(directory / "exit.json", dict(status="failed", error=str(exc), finished=state["finished"]))
                    atomic_json(directory / "result.json", self.result_manifest(directory, state))
                    atomic_json(self.jobs / state["job_id"] / "state.json", state)
                break

    def scheduler(self):
        while not self.stop.wait(.5):
            try:
                self.tick()
            except Exception as exc:
                print("Kontrola kolejki:", type(exc).__name__, str(exc), flush=True)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 8

    def __init__(self, worker):
        self.worker = worker
        self.tls = server_context(worker.root)
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(('0.0.0.0' if worker.config.get('listen_lan') else worker.config["host"], worker.config["port"]), Handler)

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(8)
        try:
            return self.tls.wrap_socket(sock, server_side=True), addr
        except Exception:
            sock.close(); raise

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            request.close(); return
        super().process_request(request, address)

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass  # request/auth payloads are never logged

    def answer(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def do_PUT(self):
        self.dispatch()

    def dispatch(self):
        worker = self.server.worker
        parsed = urlsplit(self.path); path = parsed.path
        token = self.headers.get("Authorization", "").removeprefix("Bearer ")
        try:
            import ipaddress
            peer = ipaddress.ip_address(self.client_address[0])
            if not (peer.is_private or peer.is_loopback) or peer.is_unspecified:
                return self.answer(dict(error='Dostęp jest ograniczony do sieci lokalnej.'),403)
            if path == "/v1/health" and self.command == "GET":
                return self.answer(dict(api=API_VERSION, worker_id=worker.config["worker_id"]))
            client = worker.authorize(token)
            if path not in ("/v1/pair", '/v1/access/begin', '/v1/access/confirm') and not client:
                self.close_connection = True
                return self.answer(dict(error="Stanowisko nie jest sparowane lub zgoda została odwołana."), 401)
            length = int(self.headers.get("Content-Length", "0"))
            if path.startswith('/v1/access/') and length > 8192:
                raise ValueError('Zbyt duże zapytanie o dostęp.')
            if length < 0 or length > (CHUNK if path.startswith("/v1/blob/") else MAX_JSON) or self.headers.get("Transfer-Encoding"):
                raise ValueError("Zbyt duże lub nieobsługiwane żądanie.")
            raw = self.rfile.read(length) if length else b""
            if len(raw) != length:
                raise ValueError("Przerwany transfer żądania.")
            payload = json.loads(raw) if raw and not path.startswith("/v1/blob/") else {}
            with worker.lock:
                if path == '/v1/access/begin' and self.command=='POST':
                    return self.answer(worker.access.begin(payload,self.client_address[0]))
                if path == '/v1/access/confirm' and self.command=='POST':
                    return self.answer(worker.access.complete(payload))
                if path == "/v1/pair" and self.command == "POST":
                    return self.answer(worker.pair(payload, self.client_address[0]))
                if path == "/v1/revoke" and self.command == "POST":
                    worker.revoke(token); return self.answer(dict(revoked=True))
                if path == "/v1/capabilities":
                    from .policy import permissions
                    cap=worker.capabilities();cap['permissions']=permissions(worker.root,client,cap)
                    observed=read_json(worker.root/'operator_status.json',{})
                    cap['discovery']=dict(active=observed.get('pid')==os.getpid() and observed.get('discovery',False),
                        error=observed.get('discovery_error',observed.get('error','')) if observed.get('pid')==os.getpid() else '')
                    return self.answer(cap)
                if path == "/v1/resources" and self.command == "POST":
                    return self.answer(dict(resources=worker.store.availability(payload["resources"])))
                if path.startswith("/v1/blob/") and self.command == "PUT":
                    args = parse_qs(parsed.query)
                    return self.answer(worker.store.upload(path.split("/")[-1], int(args["size"][0]), int(args["offset"][0]), raw))
                if path == "/v1/preflight" and self.command == "POST":
                    worker.job_access(payload,client['id'])
                    return self.answer(worker.check(payload))
                if path == "/v1/jobs":
                    if self.command == "POST":
                        return self.answer(worker.submit(payload, client["id"]))
                    return self.answer(dict(jobs=[s for s in worker.states() if s["owner"] == client["id"]]))
                parts = path.strip("/").split("/")
                if len(parts) >= 3 and parts[:2] == ["v1", "jobs"]:
                    directory, state = worker.state(parts[2], client["id"])
                    action = parts[3] if len(parts) > 3 else ""
                    if not action:
                        return self.answer(state)
                    if action == "cancel" and self.command == "POST":
                        return self.answer(worker.cancel(parts[2], client["id"], pause=bool(payload.get("pause"))))
                    if action == "events":
                        args = parse_qs(parsed.query); offset = max(0, int(args.get("offset", [0])[0]))
                        p = directory / "events.jsonl"; events = []
                        if p.is_file():
                            with p.open("rb") as stream:
                                stream.seek(offset)
                                for _ in range(100):
                                    line = stream.readline(CHUNK)
                                    if not line.endswith(b"\n"):
                                        break
                                    events.append(json.loads(line)); offset = stream.tell()
                        return self.answer(dict(events=events, offset=offset))
                    if action == "log":
                        args = parse_qs(parsed.query); offset = max(0, int(args.get("offset", [0])[0])); data = b""
                        p = directory / "stdout.log"
                        if p.is_file():
                            with p.open("rb") as stream:
                                stream.seek(offset); data = stream.read(64 * 1024); offset = stream.tell()
                        return self.answer(dict(text=data.decode("utf-8", "replace"), offset=offset))
                    if action == "results":
                        result = read_json(directory / "result.json")
                        if not result:
                            raise ValueError("Wyniki nie są jeszcze sfinalizowane.")
                        return self.answer(result)
                    if action == "file":
                        result = read_json(directory / "result.json", {})
                        args = parse_qs(parsed.query); name = args.get("path", [""])[0]
                        row = next((r for r in result.get("files", []) if r["path"] == name), None)
                        if row is None:
                            raise ValueError("Plik nie należy do manifestu wyników.")
                        p = inside(directory / "history" / state["run_id"], name[4:]) if name.startswith("run/") else inside(directory, name)
                        offset = int(args.get("offset", [0])[0])
                        if not 0 <= offset <= row["size"]:
                            raise ValueError("Nieprawidłowy offset wyniku.")
                        with p.open("rb") as stream:
                            stream.seek(offset); data = stream.read(CHUNK)
                        return self.answer(dict(data=base64.b64encode(data).decode(), offset=offset+len(data)))
                    if action == "received" and self.command == "POST":
                        if state["status"] not in TERMINAL or not (directory / "result.json").exists():
                            raise ValueError("Zadanie nie ma sfinalizowanych wyników.")
                        state["received"] = True; atomic_json(directory / "state.json", state)
                        return self.answer(state)
                return self.answer(dict(error="Nieobsługiwane działanie API."), 404)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            self.close_connection = True
            try:
                self.answer(dict(error=str(exc)), 400)
            except OSError:
                pass


def serve(root):
    root = Path(root).resolve()
    with file_lock(root / "daemon.lock", timeout=0):
        worker = Worker(root); server = Server(worker)
        import psutil
        atomic_json(root / "daemon.json", dict(pid=os.getpid(), created=psutil.Process().create_time()))
        (root / "stop.request").unlink(missing_ok=True)
        thread = threading.Thread(target=worker.scheduler, name="ALPRQueue", daemon=True); thread.start()
        def discovery_status():
            from .discovery import Advertiser
            from .policy import load
            advertiser=Advertiser(root)
            try:
                while not worker.stop.is_set():
                    try:
                        states=worker.states();cap=worker.capabilities()
                        running=[s for s in states if s['status'] in ('starting','running')]
                        sharing=load(root,cap)
                        advertiser.update('busy' if running else 'available' if sharing['enabled'] else 'paused')
                        observation=dict(at=time.time(),pid=os.getpid(),
                            daemon=True,discovery=advertiser.active,discovery_error=advertiser.error,
                            sharing=sharing,capabilities=cap,jobs=states,
                            connected=sum(time.time()-v<20 for v in list(worker.contacts.values())))
                    except Exception as exc:
                        observation=dict(at=time.time(),pid=os.getpid(),daemon=True,error=str(exc))
                    try:
                        atomic_json(root/'operator_status.json',observation)
                    except OSError as exc:
                        # The UI detects an old observation by its timestamp.
                        # Failure to publish it must not close the advertiser.
                        print(f'Nie zapisano statusu Workera: {exc}',file=sys.stderr,flush=True)
                    worker.stop.wait(3)
            finally: advertiser.close()
        operator_thread=threading.Thread(target=discovery_status,name='ALPRDiscovery',daemon=True);operator_thread.start()
        server.timeout = .5
        print(f"ALPR Worker: TLS {server.server_address[0]}:{worker.config['port']} | {root}", flush=True)
        try:
            while not (root / "stop.request").exists():
                server.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            worker.stop.set(); thread.join(timeout=10); server.server_close()
            operator_thread.join(timeout=5)
            (root / "daemon.json").unlink(missing_ok=True)
            print("Worker zatrzymany. Uruchomiony trening pozostaje niezależnym procesem; po restarcie jego stan zostanie sprawdzony.", flush=True)
