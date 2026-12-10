"""Test-set inference; cache is accepted only when its full input fingerprint matches."""
from pathlib import Path
import argparse,hashlib,json,os,time,sys
import torch,ultralytics,yaml
from ultralytics import YOLO
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parents[1]; DATA=ROOT/'datasets/vn_signs_split_v2_reviewed'
WEIGHTS={640:ROOT/'experiments/ablation_study_v2/logs/yolo640/weights/best.pt',1280:ROOT/'experiments/ablation_study_v2/results/yolo1280_colab/best_resume.pt'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
 return h.hexdigest()
def write(p,x):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8');os.replace(t,p)
def main():
 q=argparse.ArgumentParser();q.add_argument('--size',type=int,choices=[640,1280],required=True);q.add_argument('--limit',type=int);a=q.parse_args()
 if not torch.cuda.is_available():raise SystemExit('CUDA unavailable; no automatic CPU inference')
 gtfile=DATA/'annotations/test.json';gt=json.loads(gtfile.read_text(encoding='utf8'));images=sorted(gt['images'],key=lambda x:x['id']);images=images[:a.limit] if a.limit else images
 assert len(gt['images'])==455 and len(gt['annotations'])==1211 and sorted(c['id'] for c in gt['categories'])==list(range(1,8))
 assert len({x['id'] for x in gt['images']})==455 and len({x['id'] for x in gt['annotations']})==1211
 cfg=yaml.safe_load((DATA/'data.yaml').read_text(encoding='utf8'));model=YOLO(str(WEIGHTS[a.size])); names=model.names
 assert len(names)==7 and all(names[i]==cfg['names'][i] for i in range(7)),f'Class mapping mismatch: {names}'
 ck=torch.load(WEIGHTS[a.size],map_location='cpu',weights_only=False); ca=ck['train_args'];assert ca['imgsz']==a.size and ca['batch']==4 and ca['seed']==42 and 'vn_signs_split_v2_reviewed' in str(ca['data']);del ck
 imagehash=hashlib.sha256(); info=[]
 for im in images:
  p=DATA/'images/test'/im['file_name'];assert p.is_file();entry={'id':im['id'],'file_name':im['file_name'],'width':im['width'],'height':im['height'],'sha256':sha(p)};info.append(entry);imagehash.update(json.dumps(entry,sort_keys=True).encode())
 meta={'split':'test','test_annotations_sha256':sha(gtfile),'image_manifest_sha256':imagehash.hexdigest(),'images':info,'checkpoint':str(WEIGHTS[a.size].relative_to(ROOT)),'checkpoint_sha256':sha(WEIGHTS[a.size]),'imgsz':a.size,'confidence':.001,'nms_iou':.7,'max_det':100,'batch':1,'device':torch.cuda.get_device_name(0),'precision':'fp32','torch':str(torch.__version__),'ultralytics':ultralytics.__version__,'limit':a.limit}
 label=f'yolo{a.size}'+('_smoke' if a.limit else '');dest=OUT/'predictions'/f'{label}.json';metadata=OUT/'metadata'/f'{label}_metadata.json';partial=OUT/'predictions'/f'{label}.partial.json'
 if dest.exists():
  if metadata.exists() and json.loads(metadata.read_text(encoding='utf8'))['input']==meta: print('Verified existing predictions:',dest);return
  raise SystemExit(f'Existing output incompatible: {dest}')
 pred=[];done=[]
 if partial.exists():
  state=json.loads(partial.read_text(encoding='utf8'))
  if state['input']!=meta:raise SystemExit('Partial data fingerprint mismatch')
  pred=state['predictions'];done=state['completed_ids']
 start=time.time()
 for i,im in enumerate(images,1):
  if im['id'] in done:continue
  result=model.predict(source=str(DATA/'images/test'/im['file_name']),imgsz=a.size,conf=.001,iou=.7,max_det=100,device=0,verbose=False)[0]
  for b,c,s in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist()):
   x,y,X,Y=b
   if X>x and Y>y:pred.append({'image_id':im['id'],'category_id':int(c)+1,'bbox':[x,y,X-x,Y-y],'score':s})
  done.append(im['id'])
  if i%25==0 or i==len(images):
   write(partial,{'input':meta,'completed_ids':done,'predictions':pred});print(label,i,'/',len(images),'predictions',len(pred),flush=True)
 write(dest,pred);write(metadata,{'input':meta,'completed_ids':done,'inference_seconds_this_session':time.time()-start});partial.unlink()
if __name__=='__main__':main()
