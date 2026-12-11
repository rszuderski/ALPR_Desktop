"""TLS client, incremental resources, bounded event/log reads and verified receipts."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
from urllib.request import Request, build_opener, HTTPSHandler, ProxyHandler, HTTPRedirectHandler
from urllib.error import HTTPError
from urllib.parse import urlencode,urlsplit
import uuid
import http.client

from .common import CHUNK, MAX_JSON, atomic_json, canonical, digest, inside, local_root, read_json, sha256, valid_id, file_lock
from .security import client_context, save_secret, load_secret
from .contract import resources


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Worker próbował przekierować żądanie. Poświadczenia i zasoby nie zostały wysłane do innego adresu.")


class WorkerAuthorizationError(ValueError):
    """The pinned Worker explicitly denied the current credential (not LAN loss)."""


class IdentityHTTPSHandler(HTTPSHandler):
    """Route to a discovered IP, verify the pinned certificate's stable DNS name."""
    def __init__(self, context, tls_name):
        super().__init__(context=context)
        self.tls_name = tls_name

    def https_open(self, request):
        name = self.tls_name
        class Connection(http.client.HTTPSConnection):
            def connect(self):
                http.client.HTTPConnection.connect(self)
                self.sock = self._context.wrap_socket(self.sock, server_hostname=name)
        return self.do_open(Connection, request, context=self._context)


def client_root():
    return local_root().parent / "ALPR_Desktop" / "compute"


class Stations:
    def __init__(self, root=None):
        self.root = Path(root or client_root())

    def all(self):
        return read_json(self.root / "stations.json", {})

    def pair(self, public_file, code, name, url=None):
        node = read_json(public_file)
        if node.get("schema") != "alpr.worker.pairing.v1":
            raise ValueError("Nieprawidłowy dokument parowania Workera.")
        if url:
            node["url"] = url.rstrip("/")
        existing = self.all().get(node["worker_id"])
        if existing and not code:
            token = load_secret(self.root / (valid_id(node["worker_id"]) + ".dpapi")).decode()
            client = Client(node, token)
            cap = client.request("GET", "/v1/capabilities")
            result = dict(worker_id=cap["worker_id"], client_id=existing["client_id"], token=token)
        else:
            client = Client(node)
            result = client.request("POST", "/v1/pair", dict(code=code, name=os.environ.get("COMPUTERNAME", "Desktop")))
        if node["worker_id"] != result["worker_id"]:
            raise ValueError("Tożsamość Workera nie zgadza się z dokumentem parowania.")
        valid_id(result["worker_id"])
        node.update(id=result["worker_id"], name=name.strip() or node["name"], client_id=result["client_id"])
        save_secret(self.root / (node["id"] + ".dpapi"), result["token"].encode())
        with file_lock(self.root/'stations.lock'):
            nodes = self.all(); nodes[node["id"]] = node
            atomic_json(self.root / "stations.json", nodes)
        return node

    def client(self, node_id):
        node = self.all()[node_id]
        return Client(node, load_secret(self.root / (node_id + ".dpapi")).decode())

    def revoke(self, node_id):
        # A failed remote revocation is never reported as success.
        original=self.all()[node_id]
        try:self.client(node_id).request("POST", "/v1/revoke", {})
        except WorkerAuthorizationError:pass  # This credential already has no access.
        with file_lock(self.root/'stations.lock'):
            nodes = self.all()
            if nodes.get(node_id,{}).get('client_id')==original['client_id']:
                nodes.pop(node_id,None);atomic_json(self.root / "stations.json", nodes)
                (self.root / (valid_id(node_id) + ".dpapi")).unlink(missing_ok=True)

    def accept_discovered(self, node, result):
        if result['worker_id'] != node['worker_id']:
            raise ValueError('Odpowiedź pochodzi z innego stanowiska.')
        key = valid_id(result['worker_id'])
        saved = dict(node, id=key, client_id=result['client_id'])
        with file_lock(self.root/'stations.lock'):
            save_secret(self.root / (key + '.dpapi'), result['token'].encode())
            nodes = self.all(); nodes[key] = saved
            atomic_json(self.root / 'stations.json', nodes)
        return saved

    def relocate(self, discovered):
        """A new IP is accepted only with the previously pinned certificate and token."""
        key = discovered['worker_id']; old = self.all().get(key)
        if not old:
            return None
        if old['fingerprint'] != discovered['fingerprint']:
            raise ValueError('Tożsamość wykrytego stanowiska zmieniła się. Sprawdź certyfikat; dostęp nie został przeniesiony.')
        candidate = dict(old, url=discovered['url'], tls_name=discovered['tls_name'],addresses=discovered.get('addresses',[]))
        client,cap = connect_discovered(candidate,load_secret(self.root / (valid_id(key) + '.dpapi')).decode(),preferred_url=old['url'])
        node=client.node
        if cap['worker_id'] != key:
            raise ValueError('Niezgodna tożsamość stanowiska.')
        if node != old:
            with file_lock(self.root/'stations.lock'):
                nodes=self.all()
                if nodes.get(key,{}).get('client_id')!=old['client_id']:
                    raise ValueError('Zgoda stanowiska zmieniła się podczas łączenia.')
                nodes[key] = node; atomic_json(self.root / 'stations.json', nodes)
        return cap


def connect_discovered(node, token='', *, preferred_url=None):
    """Try advertised interfaces without relaxing TLS or sending a pairing twice."""
    port=urlsplit(node['url']).port or 443
    urls=list(dict.fromkeys(([preferred_url] if preferred_url else [])+[node['url']]+[
        f'https://{address}:{port}' for address in node.get('addresses',[])[:8]]))
    last=None
    for url in urls:
        try:
            client=Client(dict(node,url=url),token)
            reply=client.request('GET','/v1/capabilities' if token else '/v1/health',timeout=2)
            if reply.get('worker_id')!=node['worker_id']:raise ValueError('Niezgodna tożsamość wykrytego stanowiska.')
            return client,reply
        except WorkerAuthorizationError:raise
        except (OSError,ValueError) as exc:last=exc
    raise ValueError('Nie można połączyć się z wykrytym stanowiskiem: '+str(last))


class Client:
    def __init__(self, node, token=""):
        self.node = dict(node)
        self.token = token
        self.context = client_context(node)
        handler = IdentityHTTPSHandler(self.context, node['tls_name']) if node.get('tls_name') else HTTPSHandler(context=self.context)
        self.opener = build_opener(ProxyHandler({}), handler, NoRedirect())

    def request(self, method, path, payload=None, *, raw=None, timeout=60):
        data = raw if raw is not None else canonical(payload) if payload is not None else None
        request = Request(self.node["url"].rstrip("/") + path, data=data, method=method,
            headers={"Content-Type": "application/octet-stream" if raw is not None else "application/json",
                     "Authorization": "Bearer " + self.token})
        try:
            with self.opener.open(request, timeout=timeout) as response:
                content = response.read(MAX_JSON + 1)
                if len(content) > MAX_JSON:
                    raise ValueError("Odpowiedź Workera przekroczyła bezpieczny rozmiar.")
                return json.loads(content)
        except HTTPError as exc:
            body = exc.read(65536)
            try:
                message = json.loads(body).get("error", "Worker odrzucił żądanie.")
            except ValueError:
                message = "Worker odrzucił żądanie."
            if exc.code==401:raise WorkerAuthorizationError(message) from None
            raise ValueError(message) from None

    def preflight(self, job):
        return self.request("POST", "/v1/preflight", job, timeout=600)

    def upload(self, job, local_files, *, progress=None, cancelled=None):
        wanted = resources(job)
        availability = self.request("POST", "/v1/resources", dict(resources=wanted), timeout=600)["resources"]
        sent = 0
        missing = sum(r["size"] - r["offset"] for r in availability if not r["present"])
        for row in availability:
            if cancelled and cancelled():
                raise RuntimeError("Anulowano przygotowanie zadania. Trening nie został uruchomiony.")
            if row["present"]:
                continue
            source = Path(local_files[row["sha256"]])
            if source.stat().st_size != row["size"] or sha256(source) != row["sha256"]:
                raise ValueError("Źródło zmieniło się po zamrożeniu zadania: " + source.name)
            offset = row["offset"]
            with source.open("rb") as stream:
                stream.seek(offset)
                # Empty label files are real resources, too.
                while offset < row["size"] or row["size"] == 0:
                    if cancelled and cancelled():
                        raise RuntimeError("Transfer przerwany. Można go wznowić bez powtarzania odebranych danych.")
                    data = stream.read(CHUNK)
                    result = self.request("PUT", "/v1/blob/" + row["sha256"] + "?" + urlencode(dict(size=row["size"], offset=offset)), raw=data)
                    offset = result["offset"]; sent += len(data)
                    if progress:
                        progress(sent, missing)
                    if result["complete"]:
                        break
        return dict(sent_bytes=sent, missing_bytes=missing, total_bytes=sum(wanted.values()))

    def download(self, job, destination):
        jid = valid_id(job["job_id"])
        manifest = self.request("GET", f"/v1/jobs/{jid}/results")
        if manifest.get("schema") != "alpr.worker.results.v1" or manifest["job_id"] != jid or manifest["contract_sha256"] != job["contract_sha256"]:
            raise ValueError("Wyniki należą do innego zadania lub konfiguracji.")
        destination = Path(destination)
        seen = set()
        for row in manifest["files"]:
            path = inside(destination, row["path"])
            if row["path"].casefold() in seen or int(row["size"]) < 0:
                raise ValueError("Sprzeczny manifest wynikowy.")
            seen.add(row["path"].casefold())
            if path.is_file() and sha256(path) == row["sha256"]:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".partial")
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > row["size"]:
                raise ValueError("Nieprawidłowy zapis częściowego wyniku.")
            if shutil.disk_usage(destination).free < row["size"] - offset + 128 * CHUNK:
                raise ValueError("Brakuje miejsca na odebranie wyników. Trening na Workerze jest zachowany.")
            with partial.open("ab") as stream:
                while offset < row["size"]:
                    payload = self.request("GET", f"/v1/jobs/{jid}/file?" + urlencode(dict(path=row["path"], offset=offset)))
                    data = base64.b64decode(payload["data"], validate=True)
                    if not data or len(data) > CHUNK or payload["offset"] != offset + len(data) or payload["offset"] > row["size"]:
                        raise ValueError("Nieprawidłowy fragment wyników.")
                    stream.write(data); offset += len(data)
                stream.flush(); os.fsync(stream.fileno())
            if sha256(partial) != row["sha256"]:
                partial.unlink()
                raise ValueError("Suma SHA wyniku nie zgadza się. Wynik nie został zarejestrowany.")
            os.replace(partial, path)
        atomic_json(destination / "receipt.json", dict(manifest=manifest, manifest_sha256=digest(manifest), verified=True))
        return manifest

