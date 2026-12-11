"""DNS-SD advertises public identity only. Discovery never grants trust."""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import socket
import ssl
import threading
import time
from pathlib import Path

from .common import read_json, valid_id

SERVICE = '_alpr-worker._tcp.local.'


def addresses():
    import psutil
    result = []
    stats = psutil.net_if_stats()
    for name, rows in psutil.net_if_addrs().items():
        if not stats.get(name) or not stats[name].isup:
            continue
        for row in rows:
            if row.family == socket.AF_INET:
                addr = ipaddress.ip_address(row.address)
                if addr.is_private and not (addr.is_loopback or addr.is_link_local or addr.is_unspecified):
                    result.append(str(addr))
    return sorted(set(result))


def public_identity(root, config=None):
    from cryptography import x509
    root = Path(root); cfg = config or read_json(root / 'config.json')
    pem = (root / 'certificate.pem').read_text('ascii')
    cert = x509.load_pem_x509_certificate(pem.encode())
    names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.DNSName)
    name = next((n for n in names if n != 'localhost'), names[0])
    return dict(schema='alpr.worker.pairing.v1', worker_id=cfg['worker_id'], name=cfg['name'],
        certificate=pem, fingerprint=hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest(),
        tls_name=name, port=cfg['port'], api=1)


def properties(node, state):
    encoded = base64.b64encode(ssl.PEM_cert_to_DER_cert(node['certificate'])).decode('ascii')
    data = dict(id=node['worker_id'], name=node['name'][:60], api='1', state=state,
                fp=node['fingerprint'], tls=node['tls_name'])
    data.update({f'c{i//180}': encoded[i:i+180] for i in range(0, len(encoded), 180)})
    return data


def decode(info):
    props = {k.decode(): v.decode('utf-8') for k, v in info.properties.items() if v is not None}
    wid = valid_id(props['id'])
    if props.get('api') != '1':
        raise ValueError('Nieobsługiwana wersja wykrywania stanowiska.')
    encoded = ''.join(props.get(f'c{i}', '') for i in range(16))
    der = base64.b64decode(encoded, validate=True)
    if len(der) > 4096 or hashlib.sha256(der).hexdigest() != props['fp']:
        raise ValueError('Nieprawidłowa publiczna tożsamość stanowiska.')
    ips = [a for a in info.parsed_addresses() if ipaddress.ip_address(a).version == 4
           and ipaddress.ip_address(a).is_private and not ipaddress.ip_address(a).is_unspecified]
    if not ips or not 1024 <= info.port <= 65535:
        raise ValueError('Brak lokalnego adresu stanowiska.')
    return dict(schema='alpr.worker.pairing.v1', worker_id=wid, id=wid, name=props['name'][:80],
        certificate=ssl.DER_cert_to_PEM_cert(der), fingerprint=props['fp'], tls_name=props['tls'],
        addresses=ips, url=f'https://{ips[0]}:{info.port}', port=info.port, api=1,
        announced_state=props.get('state', ''), seen_at=time.time())


class Advertiser:
    def __init__(self, root):
        self.root = Path(root); self.zc = None; self.info = None; self.signature = None
        self.error = ''; self.active = False

    def update(self, state='available'):
        from zeroconf import Zeroconf, ServiceInfo, IPVersion
        cfg = read_json(self.root / 'config.json')
        if not cfg.get('discovery_enabled'):
            self.close(); return
        ips = addresses() if cfg.get('listen_lan') else [cfg['host']]
        ips = [a for a in ips if not ipaddress.ip_address(a).is_loopback]
        signature = (tuple(ips), state)
        if signature == self.signature:
            return
        self.close(); self.signature = signature
        if not ips:
            self.error = 'Brak aktywnego połączenia z siecią lokalną.'; return
        try:
            node = public_identity(self.root, cfg)
            self.zc = Zeroconf(interfaces=ips, ip_version=IPVersion.V4Only)
            self.info = ServiceInfo(SERVICE, node['worker_id'] + '.' + SERVICE, port=cfg['port'],
                addresses=[socket.inet_aton(a) for a in ips], server='alpr-' + node['worker_id'] + '.local.',
                properties=properties(node, state), host_ttl=30, other_ttl=30)
            self.zc.register_service(self.info, allow_name_change=False)
            self.active = True; self.error = ''
        except Exception as exc:
            self.error = 'Nie można rozgłaszać stanowiska: ' + str(exc); self.close();self.signature=None

    def close(self):
        if self.zc:
            if self.info:
                try: self.zc.unregister_service(self.info)
                except Exception: pass
            self.zc.close()
        self.zc = None; self.info = None; self.active = False


class Browser:
    def __init__(self):
        self.nodes = {}; self.lock = threading.Lock(); self.zc = None; self.browser = None; self.error = ''

    def start(self):
        from zeroconf import Zeroconf, ServiceBrowser, IPVersion
        ips = addresses()
        if not ips:
            self.error = 'Brak aktywnego połączenia z siecią lokalną.'; return
        self.zc = Zeroconf(interfaces=ips, ip_version=IPVersion.V4Only)
        self.browser = ServiceBrowser(self.zc, SERVICE, self)

    def add_service(self, zc, kind, name):
        self.update_service(zc, kind, name)

    def update_service(self, zc, kind, name):
        try:
            info = zc.get_service_info(kind, name, timeout=1500)
            if info:
                node = decode(info)
                with self.lock: self.nodes[name] = node
        except Exception as exc:
            self.error = str(exc)

    def remove_service(self, zc, kind, name):
        with self.lock: self.nodes.pop(name, None)

    def snapshot(self):
        with self.lock: return {n['worker_id']: dict(n) for n in self.nodes.values()}

    def close(self):
        if self.browser: self.browser.cancel()
        if self.zc: self.zc.close()
        self.browser = self.zc = None
