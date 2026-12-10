"""Stage a Drive directory or ZIP locally; validate and rewrite the YOLO data.yaml."""
import argparse, hashlib, json, shutil, zipfile
from pathlib import Path
import yaml

EXPECTED={'train':(3573,8521),'val':(441,1017),'test':(455,1211)}
VAL_SHA='2f5460558297b445a2cb511dd2e9a06bf2e4a51a939e6c721601723573a687e4'
SPLIT_SHA={'train':'77368f5ebcbaac39e60ce34a2dd432f9f05064c428829a4273e2d6cb0ca63597','test':'4a08c6f881561366149e0e4867314dca210f95dde9cde485ff77fbfe07e66a05'}
def prepare(source, destination):
    source=Path(source); destination=Path(destination)
    if not source.exists(): raise FileNotFoundError(source)
    if destination.exists(): raise SystemExit(f'Refusing to overwrite {destination}; choose a new location or remove your temporary copy.')
    destination.mkdir(parents=True)
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            for member in z.infolist():
                if not (destination/member.filename).resolve().is_relative_to(destination.resolve()): raise ValueError('Unsafe ZIP path')
            z.extractall(destination)
        candidates=[p.parent.parent for p in destination.rglob('annotations/val.json')]
        if len(candidates)!=1: raise ValueError(f'Expected exactly one dataset root in ZIP, found {candidates}')
        data=candidates[0]
    else:
        data=destination/'vn_signs_split_v2_reviewed'; shutil.copytree(source,data,ignore=shutil.ignore_patterns('*.cache','__pycache__'))
    for split,(n,anns) in EXPECTED.items():
        p=data/'annotations'/f'{split}.json'; j=json.loads(p.read_text(encoding='utf8'))
        if (len(j['images']),len(j['annotations']))!=(n,anns) or len(j['categories'])!=7: raise ValueError(f'Unexpected {split} dataset')
        if split in SPLIT_SHA and hashlib.sha256(p.read_bytes()).hexdigest()!=SPLIT_SHA[split]: raise ValueError(f'{split} v2 hash differs; check dataset provenance')
        if any(not (data/'images'/split/i['file_name']).is_file() for i in j['images']): raise FileNotFoundError(f'Missing {split} images')
        if not (data/'labels'/split).is_dir(): raise FileNotFoundError(data/'labels'/split)
    if hashlib.sha256((data/'annotations/val.json').read_bytes()).hexdigest()!=VAL_SHA: raise ValueError('Validation v2 hash differs; check dataset provenance')
    cfg=yaml.safe_load((data/'data.yaml').read_text(encoding='utf8')); cfg['path']=str(data.resolve()); (data/'data.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf8')
    print('DATA_ROOT='+str(data.resolve()),flush=True)
    return data.resolve()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');a=p.parse_args();prepare(a.source,a.destination)
