from unittest.mock import Mock
import pytest
from auto_annotation_tool.ranking.usb_phone import PhoneChannel,PhoneError

def channel():
    c=PhoneChannel(Mock(),'HOST');c.pause_images=Mock();c.resume_images=Mock()
    return c,dict(station_id='station',sha256='a'*64,actual_measurement=dict(camera=dict(camera_id='0',zoom_ratio=1)))

def test_observed_existing_owner_never_reapplies_camera_or_pauses_images():
    c,p=channel();c.request_json=Mock(return_value=dict(camera_ownership=dict(protocol='alpr.station_camera_ownership.v1',active=True,owner_id=c.camera_owner_id,station_id='station')))
    assert c.acquire_camera(p) is False;c.pause_images.assert_not_called();c.resume_images.assert_not_called()

@pytest.mark.parametrize('reply',['valid','foreign'])
def test_takeover_requires_actual_native_ack_and_retains_source_identity(reply):
    c,p=channel();calls=[]
    def request(path,body):
        calls.append((path,body))
        return dict(camera_ownership=dict(protocol='alpr.station_camera_ownership.v1',active=path.endswith('acquire'),station_id='station',owner_id=c.camera_owner_id if reply=='valid' else 'someone-else'))
    c.request_json=request
    if reply=='foreign':
        with pytest.raises(PhoneError,match='potwierdził'):c.acquire_camera(p)
        assert c.camera_profile is None
    else:assert c.acquire_camera(p) is True and c.camera_profile==p
    assert calls[-1][1]['station_sha256']=='a'*64
    assert calls[-1][1]['camera_setup']==dict(schema='alpr.camera_setup.v1',logical_camera_id='0',physical_camera_id=None,zoom_ratio=1)
    c.pause_images.assert_called_once();c.resume_images.assert_called_once()

def test_manual_phone_changes_need_explicit_retry_and_unknown_protocol_is_not_claimed():
    c,p=channel();c.request_json=Mock(return_value={})
    with pytest.raises(PhoneError,match='Zaktualizuj'):c.acquire_camera(p)
    c.request_json=Mock(return_value=dict(camera_ownership=dict(protocol='alpr.station_camera_ownership.v1',manual_conflict=True)))
    with pytest.raises(PhoneError,match='telefonie'):c.acquire_camera(p)
    c.pause_images.assert_not_called()


def test_camera_owner_survives_transport_reconnection_but_not_new_desktop(monkeypatch):
    from auto_annotation_tool.ranking import usb_preview as usb
    channels=[]
    class Channel:
        def __init__(self,*args):
            self.camera_owner_id='unassigned';self.connection_id=str(len(channels));self.active_http=None;channels.append(self)
        def connect(self,**kwargs):return dict(serial='HOST',model='Synthetic phone')
        def interrupt(self):pass
        def cancel(self):pass
        def disconnect(self,**kwargs):return dict(drained=True)
    monkeypatch.setattr(usb,'PhoneChannel',Channel);monkeypatch.setattr(usb,'Adb',Mock())
    controller=usb.PreviewController(Mock(),Mock());other=usb.PreviewController(Mock(),Mock())
    try:
        controller.connect('adb','HOST');native_owner=controller.channel.camera_owner_id
        # A broken forward does not immediately release the phone's native lease.
        controller.transport_lost('device','transport interrupted')
        controller.connect('adb','HOST')
        assert controller.channel is not channels[0]
        assert controller.channel.camera_owner_id==native_owner
        other.connect('adb','HOST');assert other.channel.camera_owner_id!=native_owner
    finally:controller.close();other.close()
