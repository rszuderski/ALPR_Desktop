"""Import verified local Wasilewski/UC3M annotations into native Desktop datasets.

No training or model inference. A preserved inventory avoids another decode of
the whole source pool, but all source hashes are verified before publication.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from auto_annotation_tool.training.external_annotations import import_records,scan_source_records,source_pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True,help='Folder containing UC3M-LP and Wasilewski/prawdziwe')
    parser.add_argument('--inventory',type=Path,help='Optional preserved source inventory; otherwise scan the selected source once')
    parser.add_argument('--exclusions',type=Path,required=True,help='Preserved protected-hash indexes; never inferred from filenames')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args();root=args.source.resolve()
    inventory=args.inventory or args.output.parent/(args.output.name+'_source_inventory.jsonl')
    if inventory.is_file():
        records=[json.loads(line) for line in inventory.read_text('utf-8-sig').splitlines() if line.strip()]
        expected={(str(image.resolve()),str(label.resolve())) for _,_,image,label in source_pairs(root)}
        observed={(str(Path(row['image']).resolve()),str(Path(row['label']).resolve())) for row in records}
        if expected!=observed:raise ValueError('Source file population changed. Preserve this import and choose a new output/inventory.')
    else:
        records=scan_source_records(root,progress=lambda phase,n,total:print(phase,n,'/',total,flush=True))
        inventory.parent.mkdir(parents=True,exist_ok=True)
        with inventory.open('x',encoding='utf-8') as stream:
            for row in records:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    for row in records:
        for field in ('image','label'):
            if not Path(row[field]).resolve().is_relative_to(root):raise ValueError('Inventory path is outside selected source: '+row[field])
    indexes=json.loads(args.exclusions.read_text('utf-8-sig'))['indexes']
    result=import_records(records,args.output,indexes,seed=args.seed,
        source_metadata=dict(local_source=str(root),source_delivery='operator_provided_local_files',
            publication='not_authorized_not_performed',download_site='not_established_operator_requested_no_further_inquiry',
            UC3M_citation='Ramajo-Ballester et al., Robotics and Autonomous Systems 172 (2024), 104608; doi:10.1016/j.robot.2023.104608',
            official_reference='https://github.com/ramajoballester/UC3M-LP/tree/16b9768ba48d59e5f5cc27fb0873f18e6f5644f3',
            data_release_identity='SHA-256 inventory; original download release not independently established'),
        progress=lambda phase,n,total:print(phase,n,'/',total,flush=True))
    print(json.dumps({key:result[key] for key in ('status','import_id','source_records','qualified_photographs','rejections')},ensure_ascii=False))
    for row in result['datasets']:print(row['dataset'],row['counts'],row['path'],flush=True)


if __name__=='__main__':main()
