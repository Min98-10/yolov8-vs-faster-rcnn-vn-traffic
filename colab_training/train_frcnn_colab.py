"""Faster R-CNN v2 baseline, epoch checkpoints and reproducible validation on Drive."""
import argparse, csv, json, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0,str(Path(__file__).resolve().parent/'source'))
import train_fasterrcnn as original
import run_error_analysis as ea

def atomic_save(obj,path):
    tmp=path.with_name(path.name+'.tmp'); torch.save(obj,tmp); os.replace(tmp,path)

def validate(model, dataset, device, workers):
    gt=COCO(); gt.dataset=dict(dataset.data); gt.dataset.setdefault('info',{}); gt.createIndex(); predictions=[]; model.eval()
    with torch.inference_mode():
        for images,targets in DataLoader(dataset,batch_size=1,num_workers=workers,shuffle=False,collate_fn=original.collate):
            for out,target in zip(model([im.to(device) for im in images]),targets):
                for box,label,score in zip(out['boxes'].cpu().tolist(),out['labels'].cpu().tolist(),out['scores'].cpu().tolist()):
                    x,y,X,Y=box
                    if X>x and Y>y: predictions.append({'image_id':int(target['image_id']),'category_id':label,'bbox':[x,y,X-x,Y-y],'score':score})
    if not predictions: raise RuntimeError('No validation predictions; cannot compute COCOeval')
    e=COCOeval(gt,gt.loadRes(predictions),'bbox'); e.params.imgIds=[i['id'] for i in dataset.images];e.evaluate();e.accumulate();e.summarize()
    counts,_,_,_,_,_=ea.analyse(dataset.data,predictions)
    tp,fp,fn=(counts.get(k,0) for k in ('TP','FP','FN'))
    precision=tp/(tp+fp) if tp+fp else None; recall=tp/(tp+fn) if tp+fn else None
    return {'ap50_95':float(e.stats[0]),'ap50':float(e.stats[1]),'ap_small':float(e.stats[3]),'precision_conf025_iou05':precision,'recall_conf025_iou05':recall,'TP':tp,'FP':fp,'FN':fn}

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--resume',type=Path)
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch',type=int,default=2);p.add_argument('--workers',type=int,default=2);p.add_argument('--lr',type=float,default=.005);p.add_argument('--seed',type=int,default=42);p.add_argument('--amp',action='store_true')
    a=p.parse_args();
    if not torch.cuda.is_available(): raise SystemExit('CUDA GPU required')
    if not (a.data/'annotations/val.json').is_file(): raise FileNotFoundError(a.data)
    if not a.resume and (a.out/'last.pt').exists(): raise SystemExit('Output exists; use --resume or a different directory')
    a.out.mkdir(parents=True,exist_ok=True); original.DATA=a.data;ea.DATA=a.data
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    train=original.TrafficDataset('train');val=original.TrafficDataset('val');device=torch.device('cuda')
    weights=None if a.resume else FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model=fasterrcnn_resnet50_fpn(weights=weights,weights_backbone=None,box_score_thresh=.001,box_detections_per_img=100,min_size=800,max_size=1333)
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,8);model.to(device)
    optim=torch.optim.SGD([x for x in model.parameters() if x.requires_grad],lr=a.lr,momentum=.9,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optim,milestones=[12,17],gamma=.1);scaler=torch.amp.GradScaler('cuda',enabled=a.amp)
    generator=torch.Generator().manual_seed(a.seed); start=0;best=-1.0
    if a.resume:
        if not (a.out/'best.pt').is_file(): print('WARNING: prior best.pt missing in output; upload it to preserve earlier best.',flush=True)
        ck=torch.load(a.resume,map_location='cpu',weights_only=False);old=ck.get('config',{})
        for key,cur in [('batch',a.batch),('seed',a.seed),('lr',a.lr)]:
            if key in old and old[key]!=cur: raise SystemExit(f'Resume {key} differs from checkpoint ({old[key]} != {cur})')
        if bool(ck.get('amp_enabled',False))!=a.amp: raise SystemExit('AMP setting differs from checkpoint')
        model.load_state_dict(ck['model']);optim.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);start=ck['epoch'];best=ck['best_ap']
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']);generator.set_state(ck['loader_rng'])
        if a.amp: scaler.load_state_dict(ck['scaler'])
        if start>=a.epochs: raise SystemExit(f'Checkpoint already reached epoch {start}; do not label extending training a resume of the original experiment.')
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}; config['torch']=str(torch.__version__); config['torchvision']=__import__('torchvision').__version__
    (a.out/'config_colab.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    loader=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=a.workers,collate_fn=original.collate,generator=generator)
    for epoch in range(start,a.epochs):
        begin=time.time();model.train();total=0
        for step,(images,targets) in enumerate(loader,1):
            optim.zero_grad()
            with torch.autocast(device_type='cuda',enabled=a.amp): loss=sum(model([im.to(device) for im in images],[{k:v.to(device) for k,v in t.items()} for t in targets]).values())
            if not torch.isfinite(loss): raise RuntimeError(f'Non-finite loss {loss.item()}')
            scaler.scale(loss).backward();scaler.step(optim);scaler.update();total+=loss.item()
            if step%50==0 or step==len(loader): print(f'epoch {epoch+1}/{a.epochs} step {step}/{len(loader)} loss {total/step:.4f}',flush=True)
        scheduler.step();metrics=validate(model,val,device,a.workers);improved=metrics['ap50_95']>best;best=max(best,metrics['ap50_95'])
        state={'epoch':epoch+1,'model':model.state_dict(),'optimizer':optim.state_dict(),'scheduler':scheduler.state_dict(),'best_ap':best,'config':config,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'loader_rng':generator.get_state(),'amp_enabled':a.amp,'scaler':scaler.state_dict() if a.amp else None}
        atomic_save(state,a.out/'last.pt')
        if improved: atomic_save(state,a.out/'best.pt')
        row={'epoch':epoch+1,'train_loss':total/len(loader),**metrics,'seconds':time.time()-begin}
        with (a.out/'metrics_colab.jsonl').open('a',encoding='utf8') as f: f.write(json.dumps(row)+'\n');f.flush()
        print('Epoch checkpoint saved:',json.dumps(row),flush=True)
if __name__=='__main__': main()
