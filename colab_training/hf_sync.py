"""Atomic checkpoint commits; retry network failures without discarding local files."""
import hashlib, json, os, shutil, time
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

REPO='Min98-10/vn-traffic-sign-dataset'
BRANCH='yolo1280-v2-checkpoints'
PREFIX='training/yolo1280_v2'
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def atomic_copy(src,dst):
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_name(dst.name+'.tmp');shutil.copy2(src,tmp);os.replace(tmp,dst)
def commit(api, files, epoch, token, attempts=4):
    for n in range(attempts):
        try:
            ops=[CommitOperationAdd(path_in_repo=f'{PREFIX}/{name}',path_or_fileobj=str(path)) for name,path in files.items()]
            return api.create_commit(repo_id=REPO,repo_type='dataset',revision=BRANCH,operations=ops,commit_message=f'YOLO1280 epoch {epoch}',token=token)
        except Exception as exc:
            print(f'Upload attempt {n+1}/{attempts} failed: {type(exc).__name__}',flush=True)
            if n+1==attempts: raise RuntimeError('Hugging Face upload failed; local pending files retained. Retry before continuing training.') from exc
            time.sleep(min(2**n*5,40))

def stage_and_upload(api, token, local_run, pending, epoch, last_best_hash=None, allow_best=True):
    local_run=Path(local_run);pending=Path(pending);pending.mkdir(parents=True,exist_ok=True)
    # Stage complete files first; last.pt, CSV and optional best are one Hub commit.
    for src,name in [(local_run/'weights/last.pt','last_resume.pt'),(local_run/'results.csv','results.csv')]:
        if not src.is_file(): raise FileNotFoundError(src)
        atomic_copy(src,pending/name)
    best=local_run/'weights/best.pt';current_best=digest(best) if best.is_file() else None
    include_best=bool(allow_best and current_best and current_best!=last_best_hash)
    if include_best: atomic_copy(best,pending/'best_resume.pt')
    metadata={'epoch':epoch,'last_sha256':digest(pending/'last_resume.pt'),'best_sha256':current_best if include_best else last_best_hash,'include_best':include_best}
    (pending/'pending.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    return retry_pending(api,token,pending)

def retry_pending(api,token,pending):
    pending=Path(pending);meta=json.loads((pending/'pending.json').read_text(encoding='utf8'))
    if digest(pending/'last_resume.pt')!=meta['last_sha256']:raise ValueError('Pending checkpoint hash differs')
    files={'last_resume.pt':pending/'last_resume.pt','results.csv':pending/'results.csv'}
    if meta['include_best']:
        if digest(pending/'best_resume.pt')!=meta['best_sha256']:raise ValueError('Pending best checkpoint hash differs')
        files['best_resume.pt']=pending/'best_resume.pt'
    commit(api,files,meta['epoch'],token)
    (pending/'synced.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    (pending/'pending.json').unlink()
    print(f"Hugging Face synced epoch {meta['epoch']} (best updated: {meta['include_best']})",flush=True)
    return meta['best_sha256']
