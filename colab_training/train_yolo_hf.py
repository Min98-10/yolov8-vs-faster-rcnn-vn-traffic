"""Resume YOLO 1280 from HF; synchronously commit each epoch or stop safely."""
import argparse, json, os, shutil
from pathlib import Path
import torch
from huggingface_hub import HfApi
from ultralytics import YOLO
from hf_sync import REPO,BRANCH,PREFIX,digest,atomic_copy,stage_and_upload,retry_pending

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path);p.add_argument('--work',type=Path,default=Path('/content/yolo1280_hf'));p.add_argument('--workers',type=int,default=2);p.add_argument('--sync-only',action='store_true');a=p.parse_args()
 token=os.environ.get('HF_TOKEN');
 if not token:raise SystemExit('Missing HF_TOKEN; set from Colab Secret hf_token')
 api=HfApi(token=token);a.work.mkdir(parents=True,exist_ok=True);pending=a.work/'pending'
 if a.sync_only:retry_pending(api,token,pending);return
 if (pending/'pending.json').exists():raise SystemExit(f'Unsynced checkpoint: run --sync-only first: {pending}')
 if not torch.cuda.is_available():raise SystemExit('CUDA GPU required')
 if not a.data or not (a.data/'data.yaml').is_file():raise SystemExit('Missing prepared dataset/data.yaml')
 if api.repo_info(REPO,repo_type='dataset',token=token).private is not True:raise SystemExit('Repository must be private')
 local=a.work/'run';weights=local/'weights';weights.mkdir(parents=True,exist_ok=True)
 for name,dst in [('last_resume.pt',weights/'last.pt'),('best_resume.pt',weights/'best.pt'),('results.csv',local/'results.csv')]:
  downloaded=Path(api.hf_hub_download(REPO,filename=f'{PREFIX}/{name}',repo_type='dataset',revision=BRANCH,token=token));atomic_copy(downloaded,dst)
 ck=torch.load(weights/'last.pt',map_location='cpu',weights_only=False);args=ck.get('train_args',{});epoch=ck.get('epoch',-1)+1
 if not ck.get('optimizer') or ck.get('scaler') is None or args.get('imgsz')!=1280 or args.get('batch')!=4 or args.get('epochs')!=100 or args.get('seed')!=42 or args.get('optimizer')!='AdamW':raise SystemExit('Invalid checkpoint configuration/state; aborting')
 if not 22<=epoch<100:raise SystemExit(f'Expected resumable checkpoint from epoch 22 to 99; got {epoch}')
 if epoch==22:
  if digest(weights/'last.pt')!='1bbaa38751c6fb47ac7dd08252a05e611b036c1eed5a9f70440f602eac952bce':raise SystemExit('Original epoch 22 checkpoint hash mismatch')
  if digest(weights/'best.pt')!='07212dd6d3222f4a402ad47c088365b89910fe6277d0ff138160052515649dbf':raise SystemExit('Original epoch 20 best checkpoint hash mismatch')
 import csv
 with (local/'results.csv').open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
 if not rows or int(rows[-1]['epoch'])!=epoch:raise SystemExit('results.csv epoch differs from checkpoint; aborting')
 print(f'Checkpoint verified; resuming epoch {epoch+1}/100. SHA-256 {digest(weights/"last.pt")}',flush=True)
 initial_best=ck.get('best_fitness')
 if initial_best is None:raise SystemExit('Checkpoint missing best_fitness; cannot identify strict improvement')
 del ck
 model=YOLO(str(weights/'last.pt'));best_hash=[digest(weights/'best.pt')]; best_fitness=[float(initial_best)]
 def check_batch(t):
  if t.batch_size!=4:raise RuntimeError('Batch changed; stop to preserve experiment conditions')
 def on_save(t):
  improved=t.fitness is not None and float(t.fitness)>best_fitness[0]
  best_hash[0]=stage_and_upload(api,token,local,pending,t.epoch+1,best_hash[0],allow_best=improved)
  if improved:best_fitness[0]=float(t.fitness)
 model.add_callback('on_train_batch_start',check_batch);model.add_callback('on_model_save',on_save)
 model.train(resume=True,data=str(a.data/'data.yaml'),device=0,workers=a.workers,save_dir=str(local))
 print('Training complete. Resumable last and best remain on Hugging Face; local final weights may be stripped.')
if __name__=='__main__':main()
