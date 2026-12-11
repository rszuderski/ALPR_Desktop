"""Owner-controlled device grants, independent of model trust and job storage."""
from pathlib import Path
from .common import atomic_json, file_lock, read_json


def load(root, hardware=None):
    root = Path(root); path = root/'sharing.json'
    value = read_json(path)
    if value: return value
    # Existing explicit pairings retain CUDA access; CPU is always opt-in.
    devices = [str(g['index']) for g in (hardware or {}).get('gpus', [])] if read_json(root/'clients.json', {}) else []
    return dict(enabled=True, devices=devices, kinds=['train_pose','train_detect'])


def set_devices(root, devices, *, add=False):
    from .capabilities import hardware
    root = Path(root); cap = hardware(root)
    allowed = {'cpu', *(str(g['index']) for g in cap['gpus'])}
    selected = set(str(x) for x in devices)
    if not selected <= allowed: raise ValueError('Wybrane urządzenie nie jest dostępne na tym komputerze.')
    with file_lock(root/'sharing.lock'):
        value = load(root,cap)
        if add: selected |= set(value['devices'])
        value['devices'] = sorted(selected); atomic_json(root/'sharing.json',value)
    return value


def set_enabled(root, enabled):
    from .capabilities import hardware
    root = Path(root)
    with file_lock(root/'sharing.lock'):
        value=load(root,hardware(root));value['enabled']=bool(enabled);atomic_json(root/'sharing.json',value)


def permissions(root, client, hardware):
    policy=load(root,hardware)
    granted=client.get('permissions') or policy
    return dict(enabled=policy['enabled'], devices=sorted(set(policy['devices']) & set(granted['devices'])),
        kinds=sorted(set(policy['kinds']) & set(granted['kinds'])))


def require(root, client, job, hardware):
    grant=permissions(root,client,hardware)
    if not grant['enabled']:raise ValueError('Udostępnianie jest wstrzymane na komputerze wykonawczym.')
    device=str(job['parameters']['device']).removeprefix('cuda:')
    # No automatic fallback from a granted GPU to an ungranted CPU/device.
    if device=='auto':raise ValueError('Wybierz konkretne udostępnione urządzenie.')
    if device not in grant['devices'] or job['kind'] not in grant['kinds']:
        raise ValueError('To stanowisko nie otrzymało dostępu do wybranego urządzenia lub rodzaju zadania.')


def revoke_local(root, client_id):
    root=Path(root)
    with file_lock(root/'clients.lock'):
        clients=read_json(root/'clients.json',{})
        clients={k:v for k,v in clients.items() if v['id']!=client_id}
        atomic_json(root/'clients.json',clients)
