"""Faster R-CNN baseline on v2. Train on train, select checkpoint by COCO validation AP."""
import argparse, json, random, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.transforms import functional as TF
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'datasets/vn_signs_split_v2_reviewed'

class TrafficDataset(Dataset):
    def __init__(self, split, limit=None):
        self.split=split
        self.data=json.loads((DATA/'annotations'/f'{split}.json').read_text(encoding='utf8'))
        self.images=sorted(self.data['images'],key=lambda x:x['id'])[:limit]
        self.anns=defaultdict(list)
        for a in self.data['annotations']: self.anns[a['image_id']].append(a)
    def __len__(self): return len(self.images)
    def __getitem__(self,index):
        im=self.images[index]
        with Image.open(DATA/'images'/self.split/im['file_name']) as f: image=TF.to_tensor(f.convert('RGB'))
        anns=self.anns[im['id']]; boxes=[]; labels=[]; areas=[]; crowds=[]
        for a in anns:
            x,y,w,h=a['bbox']; boxes.append([x,y,x+w,y+h]); labels.append(a['category_id']); areas.append(w*h); crowds.append(a.get('iscrowd',0))
        target={'boxes':torch.tensor(boxes,dtype=torch.float32).reshape(-1,4), 'labels':torch.tensor(labels,dtype=torch.int64), 'image_id':torch.tensor(im['id']), 'area':torch.tensor(areas,dtype=torch.float32), 'iscrowd':torch.tensor(crowds,dtype=torch.int64)}
        return image,target

def collate(batch): return tuple(zip(*batch))

def evaluate(model, dataset, device, batch_size, workers, prediction_path):
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:
        raise RuntimeError(
            "Faster R-CNN evaluation requires pycocotools. "
            "Install it with: python -m pip install pycocotools"
        ) from error
    gt=COCO(); gt.dataset=dict(dataset.data); gt.dataset.setdefault('info',{}); gt.createIndex()
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=workers,collate_fn=collate)
    model.eval(); predictions=[]
    with torch.inference_mode():
        for images,targets in loader:
            outputs=model([x.to(device) for x in images])
            for out,target in zip(outputs,targets):
                for box,label,score in zip(out['boxes'].cpu().tolist(),out['labels'].cpu().tolist(),out['scores'].cpu().tolist()):
                    x1,y1,x2,y2=box
                    if x2>x1 and y2>y1: predictions.append({'image_id':int(target['image_id']),'category_id':label,'bbox':[x1,y1,x2-x1,y2-y1],'score':score})
    prediction_path.write_text(json.dumps(predictions),encoding='utf8')
    if not predictions: return 0.0
    evaluator=COCOeval(gt,gt.loadRes(predictions),'bbox'); evaluator.params.imgIds=[i['id'] for i in dataset.images]; evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
    return float(evaluator.stats[0])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=20); parser.add_argument('--batch',type=int,default=2); parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--lr',type=float,default=.005); parser.add_argument('--seed',type=int,default=42); parser.add_argument('--device',default='cuda')
    parser.add_argument('--limit-train',type=int); parser.add_argument('--limit-val',type=int); parser.add_argument('--output',type=Path,default=ROOT/'experiments/F1_fasterrcnn_v2')
    parser.add_argument('--resume',type=Path); parser.add_argument('--no-pretrained',action='store_true',help='Only for smoke testing; not a baseline')
    parser.add_argument('--balance-train',action='store_true',help='Sample train images using inverse class frequency; validation stays unchanged')
    args=parser.parse_args(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    if args.device.startswith('cuda') and not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
    device=torch.device(args.device)
    if args.output.exists() and not args.resume: raise SystemExit(f'Output exists: {args.output}; use a new --output or --resume checkpoint')
    args.output.mkdir(parents=True,exist_ok=True)
    train=TrafficDataset('train',args.limit_train); val=TrafficDataset('val',args.limit_val)
    weights=None if args.no_pretrained or args.resume else FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model=fasterrcnn_resnet50_fpn(weights=weights,weights_backbone=None,box_score_thresh=.001,box_detections_per_img=100,min_size=800,max_size=1333)
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,8); model.to(device)
    optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=args.lr,momentum=.9,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[12,17],gamma=.1)
    start=0; best=-1.0
    generator=torch.Generator().manual_seed(args.seed)
    if args.resume:
        ckpt=torch.load(args.resume,map_location='cpu',weights_only=False); model.load_state_dict(ckpt['model']); optimizer.load_state_dict(ckpt['optimizer']); scheduler.load_state_dict(ckpt['scheduler']); start=ckpt['epoch']; best=ckpt['best_ap']; random.setstate(ckpt['python_rng']); np.random.set_state(ckpt['numpy_rng']); torch.set_rng_state(ckpt['torch_rng']); torch.cuda.set_rng_state_all(ckpt['cuda_rng']); generator.set_state(ckpt['loader_rng'])
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}; config.update(train_images=len(train),val_images=len(val),torch=torch.__version__,torchvision=__import__('torchvision').__version__)
    (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    sampler=None
    if args.balance_train:
        counts=defaultdict(int)
        for im in train.images:
            for label in {a['category_id'] for a in train.anns[im['id']]}:
                counts[label]+=1
        weights=[max((1/counts[a['category_id']] for a in train.anns[im['id']]),default=1/len(train))
                 for im in train.images]
        sampler=WeightedRandomSampler(weights,num_samples=len(train),replacement=True,generator=generator)
        (args.output/'sampling.json').write_text(json.dumps({'image_class_counts':counts,'weights':'max inverse number of train images containing each class','seed':args.seed,'samples_per_epoch':len(train)},indent=2),encoding='utf8')
    loader=DataLoader(train,batch_size=args.batch,shuffle=sampler is None,sampler=sampler,num_workers=args.workers,collate_fn=collate,generator=generator)
    for epoch in range(start,args.epochs):
        begin=time.time(); model.train(); total=0
        for step,(images,targets) in enumerate(loader,1):
            loss_dict=model([im.to(device) for im in images],[{k:v.to(device) for k,v in t.items()} for t in targets]); loss=sum(loss_dict.values())
            if not torch.isfinite(loss): raise RuntimeError(f'Non-finite loss {loss.item()}')
            optimizer.zero_grad(); loss.backward(); optimizer.step(); total+=loss.item()
            if step%50==0 or step==len(loader): print(f'epoch {epoch+1}/{args.epochs} step {step}/{len(loader)} loss {total/step:.4f}',flush=True)
        scheduler.step(); ap=evaluate(model,val,device,args.batch,args.workers,args.output/'val_predictions.json'); improved=ap>best; best=max(best,ap)
        state={'epoch':epoch+1,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'best_ap':best,'config':config,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'loader_rng':generator.get_state()}
        torch.save(state,args.output/'last.pt')
        if improved: torch.save(state,args.output/'best.pt')
        with (args.output/'metrics.jsonl').open('a',encoding='utf8') as f: f.write(json.dumps({'epoch':epoch+1,'train_loss':total/len(loader),'val_ap50_95':ap,'seconds':time.time()-begin})+'\n')
        print(f'epoch {epoch+1}: validation AP50:95 {ap:.4f}, best {best:.4f}',flush=True)
if __name__=='__main__': main()
