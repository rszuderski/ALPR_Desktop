from pathlib import Path
import hashlib
import json

import pytest
from PIL import Image

from auto_annotation_tool.gui.z4_mt_source_catalog import Package,discover,inspect,validate
from auto_annotation_tool.cvat_tools.source_resolver import resolve_xml_images


def xml_package(root,n=3,subsets=None):
    root.mkdir(parents=True,exist_ok=True);images=root/'images';images.mkdir(exist_ok=True)
    nodes=[]
    for i in range(n):
        name=f'{i}.jpg';Image.new('RGB',(100,80),(i,25,50)).save(images/name)
        subset=(subsets or ['']*n)[i]
        nodes.append(f'<image name="{name}" width="100" height="80" subset="{subset}">'
                     '<polygon label="plate" points="10,10;90,10;90,50;10,50"/></image>')
    path=root/'annotations.xml';path.write_text('<annotations>'+''.join(nodes)+'</annotations>','utf-8')
    return Package('xml',path,root.name)


def dataset(root,roles=('train','val','test')):
    root.mkdir(parents=True,exist_ok=True)
    (root/'data.yaml').write_text('names: [plate]\nkpt_shape: [4, 3]\n','utf-8')
    for role in roles:
        images=root/'images'/role;labels=root/'labels'/role
        images.mkdir(parents=True,exist_ok=True);labels.mkdir(parents=True,exist_ok=True)
        Image.new('RGB',(100,80)).save(images/'a.jpg')
        (labels/'a.txt').write_text('0 .5 .5 .8 .6 .1 .2 2 .9 .2 2 .9 .8 2 .1 .8 2','utf-8')
    return Package('ready',root,root.name)


def test_xml_preview_and_selection_do_not_write_source(tmp_path):
    package=xml_package(tmp_path/'package')
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob('*') if p.is_file()}
    before=hashes();p=inspect(package,details=True)
    assert (p.count,p.objects,p.split,p.selectable)==(3,3,'none',True)
    assert len(p.pictures)==3 and p.pictures[0].polygons
    assert validate(p).images_dir==package.path.parent/'images'
    assert hashes()==before


@pytest.mark.parametrize('subsets,state',[(('train','val','test'),'saved'),(('train','',''),'partial'),(('train','val','odd'),'unknown')])
def test_xml_split_is_evidence_based(tmp_path,subsets,state):
    result=inspect(xml_package(tmp_path/'package',subsets=subsets))
    assert result.split==state


def test_exact_external_images_binding_cannot_fall_back_to_sibling(tmp_path):
    package=xml_package(tmp_path/'package');wrong=tmp_path/'wrong';wrong.mkdir()
    # Auto discovery still works for its existing callers.
    assert resolve_xml_images(package.path,[wrong])['matched']==3
    assert resolve_xml_images(package.path,selected_dir=wrong)['matched']==0
    selected=inspect(package,details=True,images_dir=wrong)
    assert not selected.selectable and not selected.pictures
    with pytest.raises(ValueError):validate(selected)


def test_external_pair_validates_its_bytes_and_not_sibling_bytes(tmp_path):
    package=xml_package(tmp_path/'package',n=1);original=package.path.parent/'images/0.jpg'
    digest=hashlib.sha256(original.read_bytes()).hexdigest()
    text=package.path.read_text().replace('/></image>',f'><attribute name="source_file_sha256">{digest}</attribute></polygon></image>')
    package.path.write_text(text,'utf-8')
    alternate=tmp_path/'alternate';alternate.mkdir();Image.new('RGB',(100,80),'red').save(alternate/'0.jpg')
    result=inspect(package,details=True,images_dir=alternate)
    assert result.pictures[0].image.parent==alternate
    with pytest.raises(ValueError,match='SHA'):validate(result)


def test_partial_xml_and_late_missing_file_block_choice(tmp_path):
    package=xml_package(tmp_path/'package');result=inspect(package,details=True)
    result.pictures[0].image.unlink()
    with pytest.raises(ValueError,match='Brakuje'):validate(result)
    assert not inspect(package).selectable


def test_unknown_companion_assignment_is_not_reported_as_saved(tmp_path):
    package=xml_package(tmp_path/'package')
    (package.path.parent/'scene_split_assignment.json').write_text(json.dumps({'items':[{'image_path':'elsewhere.jpg','split':'train'}]}))
    assert inspect(package).split=='unknown'


@pytest.mark.parametrize('roles,state,selectable',[(('train','val','test'),'saved',True),(('train','val'),'partial',False),(('train',),'partial',False)])
def test_dataset_split_and_selection_require_complete_roles(tmp_path,roles,state,selectable):
    result=inspect(dataset(tmp_path/'dataset',roles),details=True)
    assert result.split==state and result.selectable==selectable
    assert result.count==len(roles)
    assert len(result.pictures)==len(roles)


def test_missing_label_does_not_hide_dataset_or_claim_ready(tmp_path):
    package=dataset(tmp_path/'dataset');(package.path/'labels/val/a.txt').unlink()
    assert [p.path for p in discover([tmp_path],'ready')]==[package.path]
    result=inspect(package)
    assert result.split=='saved' and not result.selectable
    assert 'oznaczeń' in result.message


def test_inventory_does_not_descend_into_image_trees_or_accept_detect(tmp_path):
    dataset(tmp_path/'pose')
    hidden=tmp_path/'images'/'nested';hidden.mkdir(parents=True)
    (hidden/'annotations.xml').write_text('<annotations/>')
    detect=tmp_path/'detect';detect.mkdir();(detect/'data.yaml').write_text('names: [plate]\n')
    assert len(list(discover([tmp_path],'ready')))==1
    assert list(discover([tmp_path],'xml'))==[]


def test_corrupt_and_unsafe_xml_remain_visible_without_preview(tmp_path):
    package=xml_package(tmp_path/'package',n=1)
    package.path.write_text('<annotations><broken>')
    assert list(discover([tmp_path],'xml'))
    assert not inspect(package).selectable
    package.path.write_text('<annotations><image name="../escape.jpg"/></annotations>')
    result=inspect(package)
    assert result.split=='unknown' and not result.selectable and result.pictures==[]


def test_raw_source_selection_does_not_certify_invalid_pose_labels(tmp_path):
    package=xml_package(tmp_path/'package',n=1)
    package.path.write_text(package.path.read_text().replace('10,10;90,10;90,50;10,50','10,10;20,10;30,10;40,10'))
    result=inspect(package,details=True)
    assert result.selectable and result.annotations_ready is False
    from auto_annotation_tool.training.dataset_creator import DatasetCreator
    creator=DatasetCreator();ok,_,stats=creator.parse_cvat_xml(package.path)
    assert not ok and stats['errors']
    assert creator.create_dataset(package.path.parent/'images',tmp_path/'export')[0] is False
    assert not (tmp_path/'export').exists()


def test_recorded_external_source_is_used_without_guessing_other_folders(tmp_path):
    package=xml_package(tmp_path/'package')
    external=tmp_path/'original_photographs'
    (package.path.parent/'images').rename(external)
    (package.path.parent/'run_manifest.json').write_text(json.dumps({'input_dir':str(external)}),'utf-8')
    result=inspect(package,details=True)
    assert result.available_images==3 and result.available and result.selectable
    assert validate(result).images_dir==external
    wrong=tmp_path/'wrong';wrong.mkdir()
    override=inspect(package,details=True,images_dir=wrong)
    assert not override.available and not override.selectable


def test_technical_cache_is_not_a_second_source_package(tmp_path):
    package=xml_package(tmp_path/'package')
    (package.path.parent/'auto_annotation_cache.xml').write_bytes(package.path.read_bytes())
    assert [p.path for p in discover([tmp_path],'xml')]==[package.path]


def test_pose_blocker_keeps_total_annotations_and_names_problem_image(tmp_path):
    package=xml_package(tmp_path/'package',n=2)
    text=package.path.read_text().replace('10,10;90,10;90,50;10,50','10,10;20,10;30,10;40,10',1)
    package.path.write_text(text,'utf-8')
    result=inspect(package,details=True)
    assert result.objects==2 and result.available and result.selectable and result.annotations_ready is False
    assert len(result.issues)==1 and result.issues[0]['name']=='0.jpg'
    assert 'Z2' in result.message and '0.jpg' not in result.message
    from auto_annotation_tool.training.dataset_creator import DatasetCreator
    creator=DatasetCreator();ok,_,stats=creator.parse_cvat_xml(package.path)
    assert not ok and stats['plates']==1
    with pytest.raises(ValueError,match='wyeksportować'):
        creator.create_dataset(package.path.parent/'images',tmp_path/'export')
    assert not (tmp_path/'export').exists()


def test_no_images_is_not_presented_as_complete_package(tmp_path):
    package=xml_package(tmp_path/'package')
    for image in (package.path.parent/'images').iterdir():image.unlink()
    result=inspect(package)
    assert result.count==3 and result.available_images==0 and not result.available


def test_preview_preserves_pixels_and_annotation_coordinate_system(tmp_path):
    from auto_annotation_tool.gui.z4_mt_source_browser import _read_picture
    result=inspect(xml_package(tmp_path/'package',n=1),details=True)
    picture=result.pictures[0]
    preview,polygons=_read_picture(picture)
    with Image.open(picture.image) as original:assert preview.tobytes()==original.convert('RGB').tobytes()
    assert tuple(polygons)==picture.polygons
    Image.new('RGB',(200,160)).save(picture.image)
    with pytest.raises(ValueError,match='Wymiary'):_read_picture(picture)
