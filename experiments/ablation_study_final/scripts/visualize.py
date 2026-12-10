"""Render balanced three-panel examples and class-agnostic confusion matrices."""
from pathlib import Path
from collections import defaultdict
import csv,json
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
from error_analysis import original
from evaluation import ROOT,OUT,DATA
def main():
 gt=json.loads((DATA/'annotations/test.json').read_text(encoding='utf8'));images={x['id']:x for x in gt['images']};names={x['id']:x['name'] for x in gt['categories']};anns=defaultdict(list)
 for a in gt['annotations']:anns[a['image_id']].append(a)
 preds={s:json.loads((OUT/'predictions'/f'yolo{s}.json').read_text(encoding='utf8')) for s in [640,1280]};by={}
 for s in [640,1280]:
  by[s]=defaultdict(list)
  for p in preds[s]:
   if p['score']>=.25:by[s][p['image_id']].append(p)
  # Independent class-agnostic greedy score-ordered confusion matrix: true rows, predicted columns.
  cm=np.zeros((8,8),dtype=int)
  for iid in images:
   aa=anns[iid];used=set()
   for p in sorted(by[s][iid],key=lambda x:-x['score']):
    opts=sorted([(original.iou(p['bbox'],a['bbox']),a) for a in aa if a['id'] not in used],key=lambda x:(-x[0],x[1]['id']))
    if opts and opts[0][0]>=.5:_,a=opts[0];used.add(a['id']);cm[a['category_id']-1,p['category_id']-1]+=1
    else:cm[7,p['category_id']-1]+=1
   for a in aa:
    if a['id'] not in used:cm[a['category_id']-1,7]+=1
  labels=[names[i] for i in range(1,8)]+['Nền'];fig,ax=plt.subplots(figsize=(10,8));heat=ax.imshow(cm,cmap='Blues');fig.colorbar(heat,ax=ax);ax.set_xticks(range(8),labels,rotation=40,ha='right');ax.set_yticks(range(8),labels);ax.set_xlabel('Dự đoán');ax.set_ylabel('Nhãn thật');ax.set_title(f'Ma trận nhầm lẫn YOLO {s}: ghép không xét lớp');
  for i in range(8):
   for j in range(8):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=7,color='white' if cm[i,j]>cm.max()/2 else 'black')
  fig.tight_layout();fig.savefig(OUT/'figures'/f'confusion_matrix_{s}.png',dpi=300);plt.close(fig)
 pair=list(csv.DictReader((OUT/'metrics/small_objects_pairwise.csv').open(encoding='utf-8-sig')));details=json.loads((OUT/'metrics/error_analysis_details.json').read_text(encoding='utf8'))
 try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
 except OSError:font=ImageFont.load_default()
 categories={'A':'both_detected','B':'only_640','C':'only_1280','D':'both_missed'};choices=[]
 for group,folder in categories.items():
  seen=set()
  for r in pair:
   if r['group']==group and r['image_id'] not in seen:
    choices.append((folder,int(r['image_id']),json.loads(r['bbox_xywh']),f"GT {r['gt_id']} group {group}"));seen.add(r['image_id'])
    if len(seen)>=10:break
 for kind,folder in [('wrong_class','classification_errors'),('localization','localization_errors'),('background','false_positives')]:
  seen=set()
  for s in ['640','1280']:
   for r in details[s]:
    if r['record_type']=='prediction' and r['error_type']==kind and r['image_id'] not in seen:
     choices.append((folder,r['image_id'],json.loads(r['prediction_bbox_xywh']),f'YOLO {s}: {kind}'));seen.add(r['image_id'])
     if len(seen)>=10:break
   if len(seen)>=10:break
 index=[]
 for k,(folder,iid,focus,reason) in enumerate(choices):
  path=OUT/'visual_examples'/folder;path.mkdir(parents=True,exist_ok=True);im=Image.open(DATA/'images/test'/images[iid]['file_name']).convert('RGB');x,y,w,h=focus;pad=max(80,4*max(w,h));crop=(max(0,int(x-pad)),max(0,int(y-pad)),min(im.width,int(x+w+pad)),min(im.height,int(y+h+pad)))
  def render(region,width):
   panels=[]
   for s in [0,640,1280]:
    p=im.crop(region)
    factor=min(width/p.width,1500/p.height,4.0 if region!=(0,0,im.width,im.height) else 1.0)
    p=p.resize((max(1,round(p.width*factor)),max(1,round(p.height*factor))),Image.Resampling.LANCZOS);draw=ImageDraw.Draw(p);data=anns[iid] if s==0 else by[s][iid];placed=[]
    for b in data:
     x,y,w,h=b['bbox'];x=(x-region[0])*factor;y=(y-region[1])*factor;w*=factor;h*=factor
     if x+w<0 or y+h<0 or x>=p.width or y>=p.height:continue
     color='#00db00' if s==0 else '#ff3030';draw.rectangle((x,y,x+w,y+h),outline=color,width=2);label=names[b['category_id']]+('' if s==0 else f" {b['score']:.2f}")
     textw=draw.textbbox((0,0),label,font=font)[2];tx=max(0,min(p.width-textw,x));ty=max(0,y-20)
     for oldx,oldy,oldw in placed:
      if abs(ty-oldy)<20 and tx<oldx+oldw and oldx<tx+textw:ty=min(p.height-20,oldy+20)
     placed.append((tx,ty,textw));draw.text((tx,ty),label,font=font,fill=color,stroke_width=1,stroke_fill='black')
    if s:
     x,y,w,h=focus;x=(x-region[0])*factor;y=(y-region[1])*factor;draw.rectangle((x,y,x+w*factor,y+h*factor),outline='yellow',width=2)
    panels.append(p)
   height=max(p.height for p in panels);canvas=Image.new('RGB',(width*3,height+35),'white');draw=ImageDraw.Draw(canvas)
   labels=['Ground Truth','YOLO 640','YOLO 1280']
   statuses={'both_detected':('đúng','đúng'),'only_640':('đúng','bỏ sót'),'only_1280':('bỏ sót','đúng'),'both_missed':('bỏ sót','bỏ sót')}
   if folder in statuses:
    labels[1]+=': '+statuses[folder][0];labels[2]+=': '+statuses[folder][1]
   for j,p in enumerate(panels):canvas.paste(p,(j*width,35));draw.text((j*width+5,5),labels[j],fill='black',font=font)
   return canvas
  full=path/f'{iid}_{k:03d}_full.jpg';detail=path/f'{iid}_{k:03d}_crop.jpg';render((0,0,im.width,im.height),650).save(full,quality=92);render(crop,650).save(detail,quality=92)
  index.append({'group':folder,'image_id':iid,'source':images[iid]['file_name'],'reason':reason,'full':str(full.relative_to(OUT)),'crop':str(detail.relative_to(OUT))})
 with (OUT/'visual_examples/visual_examples_index.csv').open('w',encoding='utf-8-sig',newline='') as f:
  if index:w=csv.DictWriter(f,fieldnames=list(index[0]));w.writeheader();w.writerows(index)
 print('VISUALS',len(index),'two images per example; yellow frame identifies selected area',flush=True)
if __name__=='__main__':main()
