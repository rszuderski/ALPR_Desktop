"""Operator-approved pairing. Nonce commitment, key proof, mutual SAS comparison.

The discovery certificate is untrusted until both operators compare the code.
TLS still verifies that exact certificate and its DNS name on every request.
The client commits its nonce before receiving the fresh server challenge;
the SAS binds both identities, nonces, scope and the pinned TLS certificate.
"""
from __future__ import annotations

import base64
import hashlib
import secrets
import socket
import time
from pathlib import Path

from .common import atomic_json, canonical, digest, file_lock, read_json, valid_id
from .security import load_secret, save_secret, protect, unprotect

KINDS = ['train_pose', 'train_detect']
TTL = 300


def signature(key, message):
    return base64.b64encode(key.sign(canonical(message))).decode('ascii')


def verify(public, signed):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.exceptions import InvalidSignature
    try:
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public))
        key.verify(base64.b64decode(signed['signature'], validate=True), canonical(signed['message']))
    except (ValueError, KeyError, InvalidSignature) as exc:
        raise ValueError('Nie potwierdzono tożsamości klienta.') from exc
    return signed['message']


def sas(record, nonce):
    value = digest(dict(domain='alpr.access.sas.v1', hello=record['hello'],
        request_id=record['id'], server_nonce=record['server_nonce'], client_nonce=nonce,
        worker_id=record['worker_id'], certificate=record['fingerprint']))
    # 40-bit comparison, presented as three short groups; never an auth token.
    text = f'{int(value[:10], 16):013d}'
    return text[:4] + ' ' + text[4:8] + ' ' + text[8:]


class AccessRequests:
    def __init__(self, worker):
        self.worker = worker; self.root = worker.root / 'access_requests'; self.root.mkdir(exist_ok=True)
        self.session = secrets.token_hex(16)

    def begin(self, signed, peer):
        now = time.time()
        recent = [t for t in self.worker.pair_attempts.get(peer, []) if now-t < TTL]
        if len(recent) >= 5:
            raise ValueError('Zbyt wiele zapytań. Odczekaj pięć minut.')
        self.worker.pair_attempts[peer] = recent + [now]
        hello = signed.get('message', {})
        verify(hello.get('public_key', ''), signed)
        if hello.get('domain') != 'alpr.access.begin.v1' or hello.get('kinds') != KINDS:
            raise ValueError('Nieobsługiwany zakres dostępu.')
        if len(hello.get('name', '')) > 80 or len(hello.get('commitment', '')) != 64:
            raise ValueError('Nieprawidłowe zapytanie.')
        if sum(read_json(p, {}).get('expires', 0) > now for p in self.root.glob('*.json')) >= 16:
            raise ValueError('Stanowisko oczekuje już na potwierdzenie innych zapytań.')
        from .discovery import public_identity
        public = public_identity(self.worker.root)
        record = dict(id=secrets.token_hex(16), hello=hello, server_nonce=secrets.token_hex(32),
            worker_id=public['worker_id'], fingerprint=public['fingerprint'], expires=now+TTL,
            status='challenge', peer=peer, session=self.session)
        atomic_json(self.root / (record['id']+'.json'), record)
        return {k:record[k] for k in ('id', 'server_nonce', 'worker_id', 'fingerprint', 'expires')}

    def complete(self, signed):
        msg = signed.get('message', {}); path = self.root / (valid_id(msg.get('id')) + '.json')
        with file_lock(self.root / 'decisions.lock'):
            record = read_json(path, {})
            if record.get('expires', 0) < time.time() or record.get('session') != self.session:
                raise ValueError('Zapytanie wygasło. Wyślij je ponownie.')
            verify(record['hello']['public_key'], signed)
            if msg.get('domain') != 'alpr.access.confirm.v1' or msg.get('server_nonce') != record['server_nonce']:
                raise ValueError('Odpowiedź nie dotyczy bieżącego połączenia.')
            nonce = msg.get('nonce', '')
            if len(nonce) != 64 or hashlib.sha256(bytes.fromhex(nonce)).hexdigest() != record['hello']['commitment']:
                raise ValueError('Tożsamość połączenia zmieniła się podczas parowania.')
            code = sas(record, nonce)
            if msg.get('cancelled'):
                if record.get('delivery'):
                    token=unprotect(base64.b64decode(record['delivery'])).decode()
                    self.worker.revoke(token)
                record.update(status='cancelled',operator_approved=False,client_confirmed=False)
                atomic_json(path,record)
                return dict(status='cancelled',code=code,expires=record['expires'])
            if record['status'] == 'challenge':
                record.update(status='pending', code=code)
            if msg.get('confirmed'):
                record['client_confirmed'] = True
            if record.get('operator_approved') and record.get('client_confirmed'):
                if not record.get('delivery'):
                    token = secrets.token_urlsafe(32)
                    client_id=hashlib.sha256(bytes.fromhex(record['hello']['public_key'])+record['worker_id'].encode()).hexdigest()[:32]
                    client = dict(id=client_id, name=record['hello']['name'],
                        identity=hashlib.sha256(bytes.fromhex(record['hello']['public_key'])).hexdigest(),
                        public_key=record['hello']['public_key'], created=time.time(),
                        permissions=record['permissions'], persistent=record['persistent'])
                    if not record['persistent']: client['session'] = self.session
                    with file_lock(self.worker.root / 'clients.lock'):
                        clients = read_json(self.worker.root/'clients.json', {})
                        clients = {k:v for k,v in clients.items() if v['id']!=client_id}
                        clients[hashlib.sha256(token.encode()).hexdigest()] = client
                        atomic_json(self.worker.root/'clients.json', clients)
                    record.update(status='approved', client_id=client['id'], delivery=base64.b64encode(protect(token.encode())).decode())
                atomic_json(path, record)
                return dict(status='approved', code=code, worker_id=record['worker_id'], client_id=record['client_id'],
                    token=unprotect(base64.b64decode(record['delivery'])).decode())
            atomic_json(path, record)
            return dict(status=record['status'], code=code, expires=record['expires'])


def decide(root, request_id, *, accept, devices=(), persistent=True):
    """Local owner action only; no HTTP endpoint can call this function."""
    root = Path(root); path = root/'access_requests'/(valid_id(request_id)+'.json')
    with file_lock(root/'access_requests/decisions.lock'):
        record = read_json(path)
        if record.get('status') != 'pending' or record.get('expires', 0) < time.time():
            raise ValueError('Zapytanie nie jest już aktualne.')
        if accept:
            if not devices: raise ValueError('Wybierz co najmniej jedno urządzenie do udostępnienia.')
            from .policy import set_devices
            set_devices(root, devices, add=True)
            record.update(operator_approved=True, permissions=dict(devices=list(devices), kinds=KINDS), persistent=bool(persistent))
        else:
            record.update(status='rejected', operator_approved=False)
        atomic_json(path, record)


class AccessClient:
    def __init__(self, store, node):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from .client import Client
        self.store = store; self.node = dict(node); self.client = Client(node)
        path = store.root / 'client_identity.dpapi'
        with file_lock(store.root/'identity.lock'):
            if not path.exists(): save_secret(path, Ed25519PrivateKey.generate().private_bytes_raw())
        self.key = Ed25519PrivateKey.from_private_bytes(load_secret(path))
        self.nonce = secrets.token_hex(32); self.confirmed = False; self.cancelled=False
        self.hello = dict(domain='alpr.access.begin.v1', name=socket.gethostname()[:80],
            public_key=self.key.public_key().public_bytes_raw().hex(), kinds=KINDS,
            commitment=hashlib.sha256(bytes.fromhex(self.nonce)).hexdigest())
        self.record = None; self.code = ''

    def begin(self):
        from .client import connect_discovered
        self.client,_=connect_discovered(self.node)
        self.node=self.client.node
        result = self.client.request('POST','/v1/access/begin',dict(message=self.hello,signature=signature(self.key,self.hello)),timeout=8)
        if result['worker_id'] != self.node['worker_id'] or result['fingerprint'] != self.node['fingerprint']:
            raise ValueError('Tożsamość stanowiska nie odpowiada wykrytemu połączeniu.')
        self.record = dict(result, hello=self.hello)
        self.code = sas(self.record, self.nonce)
        return self.poll()

    def poll(self):
        msg = dict(domain='alpr.access.confirm.v1', id=self.record['id'],
            server_nonce=self.record['server_nonce'], nonce=self.nonce, confirmed=self.confirmed,cancelled=self.cancelled)
        result = self.client.request('POST','/v1/access/confirm',dict(message=msg,signature=signature(self.key,msg)),timeout=8)
        if result.get('code') != self.code: raise ValueError('Niezgodny kod połączenia. Dostęp nie został zapisany.')
        if result['status'] == 'approved':
            if not self.confirmed: raise ValueError('Brak potwierdzenia tożsamości stanowiska.')
            self.store.accept_discovered(self.node,result)
        return {k:v for k,v in result.items() if k != 'token'}
