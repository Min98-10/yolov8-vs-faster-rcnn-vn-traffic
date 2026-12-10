"""Read-only provenance audit for the 640 batch-4 run; write only its own audit outputs."""
import csv,hashlib,json,math
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'experiments/ablation_study_v2/logs/yolo640'
OUT=ROOT/'experiments/ablation_study_v2/results/yolo640_coco_validation'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 rows=list(csv.DictReader((RUN/'results.csv').open(encoding='utf-8-sig'))); epochs=[int(r['epoch']) for r in rows];checks=[]
 for path in sorted((RUN/'weights').glob('epoch*.pt'),key=lambda p:int(p.stem[5:])):
  ck=torch.load(path,map_location='cpu',weights_only=False);ep=ck['epoch']+1;series=ck.get('train_results') or {};bad=[]
  for k,values in series.items():
   if k=='time' or k not in rows[0] or len(values)<ep:continue
   if not math.isclose(float(values[ep-1]),float(rows[ep-1][k]),rel_tol=1e-6,abs_tol=1e-8):bad.append(k)
  checks.append({'file':path.name,'epoch':ep,'date':ck.get('date'),'csv_mismatches':bad})
 best=RUN/'weights/best.pt';ck=torch.load(best,map_location='cpu',weights_only=False);m=ck.get('train_metrics') or {};matches=[]
 for r in rows:
  if all(k not in r or math.isclose(float(r[k]),float(v),rel_tol=1e-6,abs_tol=1e-8) for k,v in m.items() if k!='fitness'):matches.append(int(r['epoch']))
 out={'run':str(RUN.relative_to(ROOT)),'source_sha256':{'results.csv':sha(RUN/'results.csv'),'best.pt':sha(best)},'csv_epochs':len(rows),'csv_contiguous_1_to_100':epochs==list(range(1,101)),'epoch_checkpoint_checks':checks,'best_checkpoint_metrics_match_csv_epochs':matches,'integrity_limit':'Two processes shared this output folder around epochs 5–8; matching logs/checkpoints are supporting evidence, not proof no concurrent writes occurred. Best.pt has stripped optimizer and epoch metadata.'}
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'audit_yolo640.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
