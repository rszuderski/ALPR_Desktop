"""Private loopback bridge to the existing Sortownia child process.

The Desktop alone owns ADB. Credentials are inherited in process memory, never
saved in projects. One source upload and a bounded number of handlers.
"""
import base64
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import struct
import threading

from .usb_preview import MAX_SOURCE_BYTES

ENVIRONMENT_KEY='ALPR_DESKTOP_USB_PREVIEW'


class PreviewBridge:
    def __init__(self,controller,open_dialog,action=None,station_selected=None):
        self.controller=controller;self.open_dialog=open_dialog;self.token=secrets.token_hex(32)
        self.action=action
        self.station_selected=station_selected
        self.material_received=None
        self.presentation_received=None
        self.upload=threading.Lock();self.slots=threading.BoundedSemaphore(4);owner=self
        class Server(ThreadingHTTPServer):
            daemon_threads=True
            def process_request(self,request,address):
                if not owner.slots.acquire(blocking=False):request.close();return
                try:super().process_request(request,address)
                except Exception:owner.slots.release();raise
            def process_request_thread(self,request,address):
                try:super().process_request_thread(request,address)
                finally:owner.slots.release()
        class Handler(BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def setup(self):super().setup();self.connection.settimeout(10)
            def log_message(self,*_):pass
            def reply(self,code,value,kind='application/json'):
                raw=json.dumps(value,ensure_ascii=False).encode('utf-8') if kind=='application/json' else value
                self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(raw)))
                self.send_header('Connection','close');self.end_headers();self.wfile.write(raw);self.close_connection=True
            def do_GET(self):self.handle_request()
            def do_POST(self):self.handle_request()
            def handle_request(self):
                acquired=False
                try:
                    if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+owner.token):
                        self.reply(403,{'error':'Brak autoryzacji Desktopu.'});return
                    client=self.headers.get('X-Client','')
                    if client!=owner.controller.client:raise ValueError('Nieaktualna instancja Sortowni.')
                    generation=int(self.headers.get('X-Generation','-1'))
                    length=int(self.headers.get('Content-Length','0'))
                    if self.headers.get('Transfer-Encoding') or not 0<=length<=MAX_SOURCE_BYTES+65540:raise ValueError('Nieprawidłowy rozmiar żądania.')
                    if self.path=='/source':
                        acquired=owner.upload.acquire(blocking=False)
                        if not acquired:raise ValueError('Poprzednia fotografia jest jeszcze przesyłana.')
                    raw=self.rfile.read(length)
                    if len(raw)!=length:raise ValueError('Niekompletne żądanie.')
                    if self.path=='/status':self.reply(200,owner.controller.snapshot())
                    elif self.path=='/open':owner.open_dialog();self.reply(200,{'ok':True})
                    elif self.path in ('/connect','/disconnect','/retry','/advanced') and owner.action:
                        owner.action(self.path[1:]);self.reply(200,{'queued':True})
                    elif self.path=='/station':
                        if len(raw)>16384:raise ValueError('Opis stanowiska jest za duży.')
                        binding=json.loads(raw)
                        if owner.station_selected:owner.station_selected(binding).result(timeout=7)
                        self.reply(200,{'ok':True})
                    elif self.path=='/material-z2' and owner.material_received:
                        if len(raw)>16384:raise ValueError('Opis materiału jest za duży.')
                        from .sorter_bridge import training_material_for_z2
                        payload=training_material_for_z2(json.loads(raw)['manifest_path'])
                        owner.material_received(payload).result(timeout=7)
                        self.reply(200,{'ok':True,'photographs':len(payload['images'])})
                    elif self.path=='/presentation-material' and owner.presentation_received:
                        if len(raw)>1024:raise ValueError('Identyfikator materiału jest zbyt długi.')
                        material_id=json.loads(raw)['material_id']
                        owner.presentation_received(material_id).result(timeout=15)
                        self.reply(200,{'queued':True})
                    elif self.path=='/clear':self.reply(200,{'ok':owner.controller.clear(client,generation)})
                    elif self.path=='/source':
                        if len(raw)<4:raise ValueError('Brak opisu fotografii.')
                        size=struct.unpack('>I',raw[:4])[0]
                        if not 0<size<=65536 or len(raw)<=size+4:raise ValueError('Nieprawidłowy opis fotografii.')
                        meta=json.loads(raw[4:4+size])
                        ok=owner.controller.submit(client,generation,raw[4+size:],meta['station'],meta['source_sha256'])
                        self.reply(200,{'ok':ok})
                    elif self.path=='/frame':
                        value=owner.controller.frame(client,generation)
                        if value is None:self.reply(200,{'waiting':True})
                        else:
                            meta,png=value;encoded=json.dumps(meta,ensure_ascii=False).encode('utf-8')
                            self.reply(200,struct.pack('>I',len(encoded))+encoded+png,'application/vnd.alpr.usb-frame')
                    else:self.reply(404,{'error':'Nieznane polecenie podglądu.'})
                except Exception as exc:
                    try:self.reply(409,{'error':str(exc)})
                    except (OSError,ValueError):pass
                finally:
                    if acquired:owner.upload.release()
        self.server=Server(('127.0.0.1',0),Handler)
        threading.Thread(target=self.server.serve_forever,daemon=True,name='sorter-usb-bridge').start()

    def environment(self):
        client=self.controller.register_client()
        raw=json.dumps(dict(port=self.server.server_port,token=self.token,client=client)).encode()
        return {ENVIRONMENT_KEY:base64.b64encode(raw).decode('ascii')}

    def close(self):self.server.shutdown();self.server.server_close()
