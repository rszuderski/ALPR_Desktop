"""Explicit certificate pairing and user-scoped credentials; no insecure TLS mode."""
from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import hashlib
import ipaddress
import os
from pathlib import Path
import secrets
import socket
import ssl
from urllib.parse import urlsplit

from .common import atomic_bytes, atomic_json, read_json


def protect(data):
    if os.name != "nt":
        raise RuntimeError("Ten wariant magazynu poświadczeń wymaga Windows DPAPI.")
    return _dpapi(data, decrypt=False)


def unprotect(data):
    return _dpapi(data, decrypt=True)


def _dpapi(data, *, decrypt):
    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]
    memory = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(memory, ctypes.POINTER(ctypes.c_ubyte)))
    output = Blob()
    dll = ctypes.WinDLL("crypt32", use_last_error=True)
    fn = dll.CryptUnprotectData if decrypt else dll.CryptProtectData
    fn.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    fn.restype = wintypes.BOOL
    if not fn(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(output)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        kernel = ctypes.WinDLL("kernel32")
        kernel.LocalFree.argtypes = [ctypes.c_void_p]
        kernel.LocalFree(ctypes.cast(output.data, ctypes.c_void_p))


def save_secret(path, data):
    atomic_bytes(path, protect(data))


def load_secret(path):
    return unprotect(Path(path).read_bytes())


def initialize(root, *, host="127.0.0.1", port=8765, name=None):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID
    from datetime import datetime, timedelta, timezone
    root = Path(root)
    if (root / "config.json").exists():
        existing = read_json(root / "config.json")
        if existing["host"] != host or existing["port"] != port or (name and existing["name"] != name):
            raise ValueError("Worker ma już konfigurację. Zatrzymaj go i użyj configure; historia zadań pozostanie zachowana.")
        return existing
    address = ipaddress.ip_address(host)
    if not address.is_loopback and (not address.is_private or address.is_unspecified):
        raise ValueError("Wybierz konkretny lokalny adres interfejsu LAN albo 127.0.0.1.")
    if not 1024 <= int(port) <= 65535:
        raise ValueError("Port musi należeć do zakresu 1024–65535.")
    root.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, socket.gethostname())])
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(datetime.now(timezone.utc) - timedelta(minutes=5))
            .not_valid_after(datetime.now(timezone.utc) + timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(address), x509.DNSName(socket.gethostname()), x509.DNSName("localhost")]), False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False)
            .sign(key, hashes.SHA256()))
    password = secrets.token_bytes(32)
    save_secret(root / "key.password.dpapi", password)
    atomic_bytes(root / "key.pem", key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.BestAvailableEncryption(password)))
    pem = cert.public_bytes(serialization.Encoding.PEM).decode()
    atomic_bytes(root / "certificate.pem", pem.encode())
    config = dict(host=str(address), port=int(port), name=name or socket.gethostname(), worker_id=secrets.token_hex(16))
    atomic_json(root / "config.json", config)
    atomic_json(root / "pairing.alprworker.json", dict(schema="alpr.worker.pairing.v1", **config,
        url=f"https://{address}:{port}", certificate=pem,
        fingerprint=cert.fingerprint(hashes.SHA256()).hex()))
    return config


def server_context(root):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(str(Path(root) / "certificate.pem"), str(Path(root) / "key.pem"), load_secret(Path(root) / "key.password.dpapi"))
    return context


def client_context(node):
    parsed = urlsplit(node["url"])
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("Stanowisko wymaga adresu https://komputer:port.")
    addresses = {ipaddress.ip_address(row[4][0].split('%')[0]) for row in socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)}
    if not addresses or any(a.is_global or a.is_unspecified for a in addresses):
        raise ValueError("Worker obsługuje połączenia lokalne i LAN. Wskaż adres prywatnego stanowiska.")
    der = ssl.PEM_cert_to_DER_cert(node["certificate"])
    if hashlib.sha256(der).hexdigest() != node["fingerprint"]:
        raise ValueError("Odcisk certyfikatu nie zgadza się z dokumentem parowania.")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_verify_locations(cadata=node["certificate"])
    return context

