"""One observation controller per Desktop; no Tk calls in its worker thread."""
import copy
import threading
import time
from .client import Stations,WorkerAuthorizationError
from .common import local_root, read_json
from .discovery import Browser, addresses
from .local import status


class Controller:
    def __init__(self, store=None, root=None):
        self.store=store or Stations();self.root=root or local_root()
        self.lock=threading.Lock();self.stopped=threading.Event();self.data={};self.browser=None
        self.thread=threading.Thread(target=self.run,name='ALPRStations',daemon=True);self.thread.start()

    def snapshot(self):
        with self.lock:return copy.deepcopy(self.data)

    def run(self):
        previous=None
        while not self.stopped.is_set():
            try:
                ips=addresses()
                if ips!=previous:
                    if self.browser:self.browser.close()
                    self.browser=Browser();self.browser.start();previous=ips
                discovered=self.browser.snapshot() if self.browser else {}
                nodes={};local_id=read_json(self.root/'config.json',{}).get('worker_id')
                for key,node in self.store.all().items():
                    try:
                        if key in discovered:cap=self.store.relocate(discovered[key])
                        else:cap=self.store.client(key).request('GET','/v1/capabilities',timeout=3)
                        jobs=self.store.client(key).request('GET','/v1/jobs',timeout=3)['jobs']
                        nodes[key]=dict(node=node,available=True,cap=cap,jobs=jobs)
                    except Exception as exc:nodes[key]=dict(node=node,available=False,error=str(exc),revoked=isinstance(exc,WorkerAuthorizationError),jobs=[])
                for key,node in discovered.items():
                    if key not in nodes and key!=local_id:nodes[key]=dict(node=node,discovered=True,available=False,jobs=[])
                value=dict(local=status(self.root),nodes=nodes,discovery_error=self.browser.error if self.browser else '',at=time.time())
                with self.lock:self.data=value
            except Exception as exc:
                with self.lock:self.data=dict(local=status(self.root),nodes={},discovery_error=str(exc))
            self.stopped.wait(4)
        if self.browser:self.browser.close()

    def close(self):self.stopped.set()


def icon_state(data):
    local=data.get('local',{});nodes=data.get('nodes',{})
    if local.get('starting'):return 'server','accent','Worker uruchamia nasłuch. Poczekaj na potwierdzenie stanu.'
    active=sum(j.get('status') in ('running','starting') for j in local.get('jobs',[]))
    active+=sum(j.get('status') in ('running','starting') for n in nodes.values() for j in n.get('jobs',[]))
    if active:return 'cpu','success',f'Wykonywanie zadań: {active}.'
    if local.get('error'):return 'triangle-alert','warning',local['error']
    if local.get('connected') or any(n.get('available') for n in nodes.values()):
        return 'link','success','Połączenie ze stanowiskiem aktywne. Nasłuch tego komputera '+('włączony.' if local.get('daemon') else 'wyłączony.')
    if local.get('daemon'):
        text='Nasłuch aktywny. '+('Wykrywanie w sieci działa.' if local.get('discovery') else local.get('discovery_error','Rozgłaszanie nie jest włączone.'))
        if not local.get('sharing',{}).get('enabled',True):text+=' Udostępnianie wstrzymane.'
        return 'server','accent',text
    return 'network','muted','Nasłuch tego komputera wyłączony. Wykrywanie innych stanowisk pozostaje dostępne.'
