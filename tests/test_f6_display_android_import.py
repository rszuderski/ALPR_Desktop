"""Import real Java-writer outputs; all fixture content is explicitly synthetic."""
from pathlib import Path
import pytest
from auto_annotation_tool.ranking.mobile_package_experiments import read_mobile_report_bundle

ROOT=Path(__file__).resolve().parents[1]
FIXTURES=ROOT/'output/F6_RENDER_P0_P1_20261124_001/android_fixtures'

@pytest.mark.parametrize('name,status,draws',[
    ('SYNTHETIC-display-empty-surface.alprsession','VALID',1),
    ('SYNTHETIC-display-pending.alprsession','PARTIAL',0),
    ('not-run.alprsession','ABSENT',0),
    ('SYNTHETIC-display-two-linked.alprsession','VALID',1),
])
def test_java_writer_to_existing_native_importer(name,status,draws):
    path=FIXTURES/name
    if not path.exists():pytest.skip('Generate Java producer fixture first')
    bundle=read_mobile_report_bundle(path)
    assert bundle.validation.ok,bundle.validation.errors
    result=bundle.f6_display_evidence
    assert result['status']==status and len(result['draws'])==draws
    assert result.get('physical_acceptance')=='NOT_VERIFIED'
    if status=='VALID':
        assert result['draws'][0]['evaluable']
        assert result['contexts'][0]['source_stamp']['source_timestamp_nanos']==9007199254740994
        assert bundle.source_archive_sha256
        if 'two-linked' in name:
            readings=result['draws'][0]['readings']
            assert len(readings)==2 and len({r['attempt_id'] for r in readings})==2
            assert all(r['mt_invocation_id'] and r['mz_invocation_id'] and r['binding_status']=='BOUND' for r in readings)
