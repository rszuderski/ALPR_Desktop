import json
from auto_annotation_tool.gui.z4_campaign_flow import char_variant_matches_pz3_source


def test_new_pz3_pool_requires_new_variant_but_same_contract_can_be_relocated(tmp_path):
    variant=tmp_path/'variant';variant.mkdir()
    old=tmp_path/'old';old.mkdir()
    new=tmp_path/'new';new.mkdir()
    (variant/'split_assignment_manifest.json').write_text(json.dumps(dict(source_contract_sha256='a'*64)))
    path=new/'metadata_manifest.json'
    path.write_text(json.dumps(dict(gold_source_contract_sha256='b'*64)))
    record=dict(dataset_path=str(variant),source_dataset=str(old))
    contract=dict(dataset_path=str(new))
    assert not char_variant_matches_pz3_source(record,contract)
    # Identity follows the content contract, not the folder name or timestamp.
    path.write_text(json.dumps(dict(gold_source_contract_sha256='a'*64)))
    assert char_variant_matches_pz3_source(record,contract)
    assert (variant/'split_assignment_manifest.json').exists()
