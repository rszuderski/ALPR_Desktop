"""Focused owner/discovery integration; no research datasets or ML epochs."""
import copy
import hashlib
import secrets
from pathlib import Path
import threading

import pytest
from alpr_worker.common import atomic_json,read_json
from alpr_worker.security import initialize
from alpr_worker.service import Worker,Server
from alpr_worker.access import AccessClient,decide
from alpr_worker.client import Stations,Client
from alpr_worker.discovery import public_identity,properties,decode


@pytest.fixture
def endpoint(tmp_path,monkeypatch):
    import socket
    s=socket.socket();s.bind(('127.0.0.1',0));port=s.getsockname()[1];s.close()
    root=tmp_path/'worker';initialize(root,port=port)
    worker=Worker(root);worker.capabilities=lambda:dict(gpus=[dict(index=0,name='fixture GPU',memory_gb=8)],worker_id=worker.config['worker_id'])
    monkeypatch.setattr('alpr_worker.capabilities.hardware',lambda _:worker.capabilities())
    server=Server(worker);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    node=public_identity(root);node['url']=f'https://127.0.0.1:{port}'
    yield worker,node,tmp_path/'client'
    server.shutdown();server.server_close();thread.join()


def test_real_tls_pair_requires_both_approvals_and_persists(endpoint):
    worker,node,root=endpoint;store=Stations(root);access=AccessClient(store,node)
    assert access.begin()['status']=='pending'
    record=read_json(worker.root/'access_requests'/(access.record['id']+'.json'))
    assert record['code']==access.code and not store.all()
    decide(worker.root,record['id'],accept=True,devices=['0'],persistent=True)
    assert access.poll()['status']=='pending' and not store.all()
    access.confirmed=True;assert access.poll()['status']=='approved'
    fresh=Stations(root).client(node['worker_id'])
    assert fresh.request('GET','/v1/capabilities')['worker_id']==node['worker_id']
    assert fresh.request('GET','/v1/capabilities')['permissions']['devices']==['0']
    # Reconnect to a discovered endpoint reuses, rather than replaces, trust.
    assert store.relocate(node)['worker_id']==node['worker_id']
    wrong=dict(node,fingerprint='0'*64)
    with pytest.raises(ValueError,match='Tożsamość'):store.relocate(wrong)
    store.revoke(node['worker_id'])
    with pytest.raises(ValueError,match='sparowane'):fresh.request('GET','/v1/capabilities')


def test_rejection_expiry_and_modified_nonce_do_not_grant(endpoint):
    worker,node,root=endpoint;a=AccessClient(Stations(root),node);a.begin();a.confirmed=True
    decide(worker.root,a.record['id'],accept=False)
    assert a.poll()['status']=='rejected' and not a.store.all()
    b=AccessClient(Stations(root),node);b.begin();b.nonce=secrets.token_hex(32)
    with pytest.raises(ValueError,match='Tożsamość'):b.poll()
    p=worker.root/'access_requests'/(b.record['id']+'.json');record=read_json(p);record['expires']=0;atomic_json(p,record)
    with pytest.raises(ValueError,match='aktualne'):decide(worker.root,b.record['id'],accept=True,devices=['0'])


def test_sas_binds_client_scope_and_server_certificate(endpoint):
    from alpr_worker.access import sas
    worker,node,root=endpoint;a=AccessClient(Stations(root),node);a.begin()
    for key in ['fingerprint','server_nonce','worker_id']:
        changed=copy.deepcopy(a.record);changed[key]='0'*64
        assert sas(changed,a.nonce)!=a.code
    changed=copy.deepcopy(a.record);changed['hello']['public_key']='0'*64
    assert sas(changed,a.nonce)!=a.code


def test_device_grants_do_not_grant_cpu_or_model_trust(endpoint):
    from alpr_worker.policy import require
    worker,node,root=endpoint;a=AccessClient(Stations(root),node);a.begin();a.confirmed=True
    decide(worker.root,a.record['id'],accept=True,devices=['0'],persistent=False);a.poll()
    clients=read_json(worker.root/'clients.json');client=next(iter(clients.values()))
    require(worker.root,client,dict(kind='train_pose',parameters={'device':'0'}),worker.capabilities())
    with pytest.raises(ValueError,match='dostępu'):require(worker.root,client,dict(kind='train_pose',parameters={'device':'cpu'}),worker.capabilities())
    assert not (worker.root/'trusted-models.json').exists()
    worker.access.session=secrets.token_hex(16)
    with pytest.raises(ValueError,match='sparowane'):Stations(root).client(node['worker_id']).request('GET','/v1/capabilities')


def test_dns_sd_public_data_roundtrip(endpoint):
    import socket
    from zeroconf import ServiceInfo
    from alpr_worker.discovery import SERVICE
    _,node,_=endpoint
    props=properties(node,'available')
    assert not any(word in str(props).lower() for word in ('token','password','project'))
    info=ServiceInfo(SERVICE,node['worker_id']+'.'+SERVICE,port=node['port'],
        addresses=[socket.inet_aton('192.168.1.3')],properties=props,server='worker.local.')
    found=decode(info)
    assert found['worker_id']==node['worker_id'] and found['fingerprint']==node['fingerprint']


def test_discovery_tries_reachable_interface_before_requesting_access(endpoint):
    worker,node,root=endpoint
    node=dict(node,url=f"https://127.0.0.2:{node['port']}",addresses=['127.0.0.2','127.0.0.1'])
    access=AccessClient(Stations(root),node)
    assert access.begin()['status']=='pending'
    assert access.node['url']==f"https://127.0.0.1:{node['port']}"
    assert len(list((worker.root/'access_requests').glob('*.json')))==1
    assert not access.store.all()


def test_tray_assets_cover_real_status_branches():
    from alpr_worker.controller import icon_state
    from PIL import Image
    assets=Path(__file__).resolve().parents[1]/'auto_annotation_tool/assets/lucide/icons'
    states=[{},dict(daemon=True,starting=True),dict(daemon=True),dict(daemon=True,connected=1),
            dict(daemon=True,error='diagnostic'),dict(daemon=True,jobs=[dict(status='running')])]
    for local in states:
        name,_,_=icon_state(dict(local=local,nodes={}))
        with Image.open(assets/(name+'-32.png')) as raster:
            assert raster.size==(32,32) and raster.mode=='RGBA'


def test_installer_closes_only_its_stale_tray(tmp_path):
    import time
    import psutil
    from scripts.apply_worker_update import close_owned_operator
    from unittest.mock import Mock
    repo=tmp_path/'app';repo.mkdir();root=tmp_path/'private';root.mkdir()
    process=Mock(pid=77);process.cmdline.return_value=['python.exe',str(repo/'worker.py'),'--root',str(root),'ui']
    process.create_time.return_value=123
    atomic_json(root/'operator.json',dict(pid=77,created=123))
    atomic_json(root/'operator_ui_status.json',dict(at=0))
    process.wait.side_effect=[psutil.TimeoutExpired(4),None]
    assert close_owned_operator(repo,process)
    process.terminate.assert_called_once()
    assert read_json(root/'operator_command.json')['view']=='exit'
    process.reset_mock();process.cmdline.return_value=['python.exe',str(repo/'worker.py'),'serve']
    assert not close_owned_operator(repo,process);process.terminate.assert_not_called()
    process.cmdline.return_value=['python.exe',str(repo/'worker.py'),'--root',str(root),'ui']
    process.wait.side_effect=psutil.TimeoutExpired(4)
    atomic_json(root/'operator_ui_status.json',dict(at=time.time()))
    with pytest.raises(RuntimeError,match='nadal pracuje'):close_owned_operator(repo,process)
    process.terminate.assert_not_called()


@pytest.mark.skipif(__import__('os').name!='nt',reason='Windows file-sharing semantics')
def test_atomic_status_survives_windows_reader(tmp_path):
    import time
    target=tmp_path/'status.json';atomic_json(target,dict(value='old'))
    reader=target.open('rb')
    released=threading.Timer(.12,reader.close);released.start()
    try:
        atomic_json(target,dict(value='new'))
    finally:
        released.join();reader.close()
    assert read_json(target)==dict(value='new')
    with target.open('rb'):
        start=time.monotonic()
        with pytest.raises(OSError):atomic_json(target,dict(value='blocked'))
        assert time.monotonic()-start<2
    assert read_json(target)==dict(value='new')
    assert not list(tmp_path.glob('.writing-*'))
