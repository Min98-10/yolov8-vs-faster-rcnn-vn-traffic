"""YOLOv8 training with synchronous, atomic per-epoch checkpoint copies to Drive."""
import argparse, json, os, shutil
from pathlib import Path
import torch
from ultralytics import YOLO

def copy_atomic(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True); tmp=dest.with_name(dest.name+'.tmp'); shutil.copy2(source,tmp); os.replace(tmp,dest)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--local',required=True,type=Path)
    p.add_argument('--weights',default='yolov8s.pt');p.add_argument('--resume',type=Path);p.add_argument('--imgsz',type=int,default=1280);p.add_argument('--batch',type=int,default=4);p.add_argument('--workers',type=int,default=2);p.add_argument('--epochs',type=int,default=100)
    a=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA GPU required')
    if not a.data.is_file(): raise FileNotFoundError(a.data)
    if not a.resume and (a.out/'weights/last_resume.pt').exists(): raise SystemExit('Run already exists; use --resume or a different --out.')
    if a.resume and not a.resume.is_file(): raise FileNotFoundError(a.resume)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.resume: a.local.mkdir(parents=True,exist_ok=True)
    elif a.local.exists(): raise SystemExit(f'Local run already exists: {a.local}')
    model=YOLO(str(a.resume) if a.resume else a.weights)
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=False)
        if ck.get('optimizer') is None or ck.get('epoch',-1)<0: raise SystemExit('Checkpoint has no optimizer/epoch; cannot resume. Use an unfinished last_resume.pt/last.pt, not stripped best.pt.')
        old=ck.get('train_args',{})
        if int(old.get('batch',a.batch))!=a.batch or int(old.get('imgsz',a.imgsz))!=a.imgsz: raise SystemExit('Checkpoint batch/imgsz differs from requested values.')
        del ck
    def enforce(trainer):
        if trainer.batch_size!=a.batch: raise RuntimeError('Batch changed after OOM: aborting to preserve experiment conditions.')
    def sync(trainer):
        # on_model_save is called after last/best and results.csv are written.
        used=sum(p.stat().st_size for p in a.out.rglob('*') if p.is_file())
        required=max((Path(x).stat().st_size for x in (trainer.last,trainer.best) if Path(x).is_file()),default=0)
        if used+required>700_000_000:
            raise RuntimeError(f'Run folder would exceed 700 MB safety budget ({used}+{required} bytes); checkpoint has not been copied.')
        # Ultralytics reconstructs the scheduler from epoch on resume; preserve
        # its state independently for auditing, indexed to avoid cross-epoch mixups.
        scheduler_dir=a.out/'scheduler'; scheduler_dir.mkdir(parents=True,exist_ok=True)
        scheduler_file=scheduler_dir/f'epoch_{trainer.epoch+1}.pt'
        tmp=scheduler_file.with_suffix('.pt.tmp')
        torch.save({'epoch':trainer.epoch+1,'scheduler':trainer.scheduler.state_dict()},tmp); os.replace(tmp,scheduler_file)
        for src,name in [(trainer.last,'weights/last_resume.pt'),(trainer.best,'weights/best_resume.pt'),(trainer.csv,'results.csv'),(trainer.save_dir/'args.yaml','args.yaml')]:
            if Path(src).is_file(): copy_atomic(Path(src),a.out/name)
        print('Drive checkpoint saved:',trainer.epoch+1,flush=True)
    model.add_callback('on_train_batch_start',enforce); model.add_callback('on_model_save',sync)
    if a.resume:
        # Preserve past epoch history when resuming, including from a Windows run.
        if (a.out/'results.csv').is_file(): shutil.copy2(a.out/'results.csv',a.local/'results.csv')
        else: print('WARNING: previous results.csv missing; history may be incomplete.',flush=True)
        saved_best=next((p for p in (a.out/'weights/best_resume.pt',a.out/'weights/best.pt') if p.is_file()),None)
        if saved_best:
            (a.local/'weights').mkdir(parents=True,exist_ok=True)
            shutil.copy2(saved_best,a.local/'weights/best.pt')
        else: print('WARNING: prior best.pt missing; upload it or best result from earlier epochs may be lost.',flush=True)
        model.train(resume=True,data=str(a.data),device=0,workers=a.workers,save_dir=str(a.local))
    else:
        model.train(data=str(a.data),imgsz=a.imgsz,batch=a.batch,epochs=a.epochs,seed=42,device=0,workers=a.workers,patience=20,fliplr=0,optimizer='AdamW',lr0=.000909,momentum=.9,weight_decay=.0005,nbs=64,amp=True,deterministic=True,save=True,save_period=-1,project=str(a.local.parent),name=a.local.name,exist_ok=False)
    for name in ['weights/best.pt','weights/last.pt','results.csv','args.yaml','results.png']:
        src=a.local/name
        if src.is_file(): copy_atomic(src,a.out/name)
    (a.out/'finished.json').write_text(json.dumps({'finished':True,'note':'last_resume.pt saved before final optimizer stripping'},indent=2),encoding='utf8')
if __name__=='__main__': main()
