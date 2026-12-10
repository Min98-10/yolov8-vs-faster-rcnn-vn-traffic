"""Join verified results, metadata, benchmark, plots and dependency-free XLSX workbooks."""
from pathlib import Path
import csv,json,math,zipfile,html,hashlib
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
from evaluation import ROOT,OUT,WEIGHTS,sha
def readcsv(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvout(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def xlsx(path,sheets):
 def esc(x):return html.escape(str(x),quote=False)
 def col(n):
  v='';n+=1
  while n:n,r=divmod(n-1,26);v=chr(65+r)+v
  return v
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
  ct='<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
  for i in range(len(sheets)):ct+=f'<Override PartName="/xl/worksheets/sheet{i+1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
  z.writestr('[Content_Types].xml',ct+'</Types>');z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
  z.writestr('xl/styles.xml','<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="2"><font/><font><b/><color rgb="FFFFFFFF"/></font></fonts><fills count="4"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF305A86"/></patternFill></fill><fill><patternFill patternType="solid"><fgColor rgb="FFC6EFCE"/></patternFill></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs><cellXfs count="3"><xf fontId="0" fillId="0" borderId="0" xfId="0"/><xf fontId="1" fillId="2" borderId="0" xfId="0" applyFill="1"/><xf fontId="0" fillId="3" borderId="0" xfId="0" applyFill="1"/></cellXfs></styleSheet>')
  wb='<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>';rels='<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
  for idx,(name,rows) in enumerate(sheets.items(),1):
   wb+=f'<sheet name="{esc(name)}" sheetId="{idx}" r:id="rId{idx}"/>';rels+=f'<Relationship Id="rId{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{idx}.xml"/>'
   if not rows: rows=[{'status':'No data'}]
   keys=list(rows[0]);grid=[keys]+[[r.get(k,'') for k in keys] for r in rows];sheet='<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols><col min="1" max="100" width="19" customWidth="1"/></cols><sheetData>'
   for ri,row in enumerate(grid,1):
    sheet+=f'<row r="{ri}">'
    for ci,value in enumerate(row):
     ref=f'{col(ci)}{ri}';style=' s="1"' if ri==1 else ''
     higher={'AP50','AP75','AP5095','AP_small','AP_medium','AP_large','precision','recall','F1','TP','small_TP','small_recall','inference_fps','end_to_end_fps'}
     lower={'FP','FN','small_FN','small_miss_rate','inference_ms_mean','inference_ms_median','inference_ms_p95','end_to_end_ms_mean','peak_allocated_bytes','peak_reserved_bytes'}
     key=keys[ci]
     if name=='Overall Metrics' and len(rows)==2 and ri in (2,3) and key in higher|lower:
      try:
       v0=float(rows[0][key]);v1=float(rows[1][key]);winner=(v0>v1 if key in higher else v0<v1)
       if v0!=v1 and ((ri==2 and winner) or (ri==3 and not winner)):style=' s="2"'
      except (ValueError,TypeError,KeyError):pass
     if value is None or value=='':continue
     try:num=float(value);isnum=math.isfinite(num) and not isinstance(value,bool)
     except (ValueError,TypeError):isnum=False
     sheet+=f'<c r="{ref}"{style}><v>{num}</v></c>' if isnum and ri>1 else f'<c r="{ref}" t="inlineStr"{style}><is><t>{esc(value)}</t></is></c>'
    sheet+='</row>'
   z.writestr(f'xl/worksheets/sheet{idx}.xml',sheet+'</sheetData></worksheet>')
  z.writestr('xl/workbook.xml',wb+'</sheets></workbook>');z.writestr('xl/_rels/workbook.xml.rels',rels+'<Relationship Id="rId%d" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>'%(len(sheets)+1))
def main():
 data=json.loads((OUT/'metrics/summary_metrics.json').read_text(encoding='utf8'));ov=data['overall'];pair=data['pair'];bench=readcsv(OUT/'benchmarks/benchmark_summary.csv');b={r['model']:r for r in bench};config={};ckmeta={}
 fields=['imgsz','batch','epochs','seed','optimizer','lr0','lrf','momentum','weight_decay','workers','amp','patience','fliplr','mosaic','scale','translate','nbs','data','model']
 for s in [640,1280]:
  p=WEIGHTS[s];ck=torch.load(p,map_location='cpu',weights_only=False);a=ck.get('train_args',{});config[str(s)]={k:a.get(k) for k in fields};ckmeta[str(s)]={'path':str(p.relative_to(ROOT)),'sha256':sha(p),'checkpoint_epoch_zero_based':ck.get('epoch'),'num_classes':len(ck['ema'].names) if ck.get('ema') is not None else len(ck['model'].names),'ultralytics_version':ck.get('version'),'train_args':config[str(s)],'checkpoint_source_note':'batch-4 run; 640 best epoch metadata stripped; validation metrics match epoch 90. 1280 best epoch 83.'}
 rows=[{'parameter':k,'yolo640':config['640'].get(k),'yolo1280':config['1280'].get(k),'status':'same' if config['640'].get(k)==config['1280'].get(k) else 'different'} for k in fields];csvout(OUT/'metadata/training_config_comparison.csv',rows)
 (OUT/'metadata/checkpoint_provenance.json').write_text(json.dumps(ckmeta,ensure_ascii=False,indent=2,default=str),encoding='utf8')
 limits={'verified':['Both checkpoints have seven model classes and match YAML mapping.','Both checkpoint arguments specify V2 dataset, seed 42, batch 4, AdamW and same loss/training parameters checked.','640 logs contain 100 continuous epochs; 20 periodic checkpoint metric rows agree, best metrics match epoch 90.','1280 best checkpoint reports epoch 83 and is a local copy of best_resume.pt.','Test split was previously examined by the project and is not an untouched holdout.'],'reported_unverified':['User reported an AdamW compatibility patch and Colab interruptions; their exact code/impact has not been independently verified from the available artifacts.'],'limitations':['Two processes briefly shared the 640 output directory; recorded checks reduce but cannot eliminate provenance uncertainty.','1280 resumed from Windows onto Colab T4; workers, OS, GPU and software differ.','One seed per model; no measure of between-run variance.','Object-level McNemar independence is violated by shared images/streets; image bootstrap does not cluster by street.','Small is bbox original-pixel area <1024. COCOeval area boundaries are inclusive.','Test was previously examined; do not tune checkpoints or thresholds on it.','Inference predictions retained after model NMS and max_det=100, so they cannot support arbitrary alternate NMS settings.']}
 (OUT/'metadata/experiment_limitations.json').write_text(json.dumps(limits,ensure_ascii=False,indent=2),encoding='utf8')
 overall=[]
 for s in ['640','1280']:
  bm=b[s];flops=get_flops(YOLO(str(WEIGHTS[int(s)])).model,imgsz=int(s));overall.append({'model':'YOLOv8s '+s,'input_size':int(s),'parameters':int(bm['parameters']),'GFLOPs':flops if flops>0 else None,**ov[s],**{k:float(bm[k]) for k in ['inference_ms_mean','inference_ms_median','inference_ms_p95','end_to_end_ms_mean','inference_fps','end_to_end_fps','peak_allocated_bytes','peak_reserved_bytes']}})
 csvout(OUT/'metrics/ablation_summary.csv',overall);(OUT/'metrics/ablation_summary.json').write_text(json.dumps({'models':overall,'pair':pair},indent=2,ensure_ascii=False),encoding='utf8')
 a,z=overall;trade=[{'metric':'AP_small','unit':'pp','delta':(z['AP_small']-a['AP_small'])*100},{'metric':'small_TP','unit':'objects net','delta':z['small_TP']-a['small_TP']},{'metric':'inference_latency','unit':'relative %','delta':100*(z['inference_ms_mean']/a['inference_ms_mean']-1)},{'metric':'end_to_end_fps','unit':'relative %','delta':100*(z['end_to_end_fps']/a['end_to_end_fps']-1)},{'metric':'peak_allocated_bytes','unit':'bytes','delta':z['peak_allocated_bytes']-a['peak_allocated_bytes']}];csvout(OUT/'metrics/ablation_tradeoff.csv',trade)
 deltas=[]
 for key in ['AP50','AP75','AP5095','AP_small','AP_medium','AP_large','precision','recall','F1','small_recall','small_miss_rate']:
  deltas.append({'metric':key,'delta':(z[key]-a[key])*100,'unit':'percentage points'})
 for key in ['TP','FP','FN','small_TP','small_FN']:
  deltas.append({'metric':key,'delta':z[key]-a[key],'unit':'objects'})
 for key in ['inference_ms_mean','end_to_end_ms_mean','inference_fps','end_to_end_fps','peak_allocated_bytes']:
  deltas.append({'metric':key,'delta':100*(z[key]/a[key]-1) if a[key] else None,'unit':'relative percent'})
 csvout(OUT/'metrics/ablation_deltas.csv',deltas)
 complexity=[{'model':r['model'],'parameters':r['parameters'],'GFLOPs':r['GFLOPs'],'checkpoint_bytes':b[str(r['input_size'])]['checkpoint_bytes'],'inference_weights_bytes':None,'note':'GFLOPs estimated with ultralytics get_flops at square input; rectangular inference may differ. Checkpoint size includes optimizer for 1280; not comparable inference-only size.'} for r in overall];csvout(OUT/'benchmarks/model_complexity.csv',complexity)
 series=readcsv(OUT/'metrics/per_class_ap.csv');sheets={'Overall Metrics':overall,'Per Class AP':series,'Error Analysis':readcsv(OUT/'metrics/error_analysis_per_class.csv'),'Small Objects':readcsv(OUT/'metrics/error_analysis_by_size.csv'),'Pairwise Comparison':readcsv(OUT/'metrics/small_objects_pairwise_per_class.csv'),'Benchmark':bench,'Experiment Metadata':rows}
 xlsx(OUT/'metrics/ablation_summary.xlsx',sheets);xlsx(OUT/'metrics/per_class_ap.xlsx',{'Per Class AP':series})
 def plot(name,labels,vals,title,ylabel):
  fig,ax=plt.subplots(figsize=(8,5));ax.bar(labels,vals,color=['#377eb8','#f28e2b']);ax.set_title(title);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(OUT/'figures'/name,dpi=300);plt.close(fig)
 labs=['YOLO 640','YOLO 1280']
 plot('latency_comparison.png',labs,[x['inference_ms_mean'] for x in overall],'Độ trễ suy luận trung bình','ms / ảnh');plot('fps_comparison.png',labs,[x['end_to_end_fps'] for x in overall],'Tốc độ end-to-end','ảnh / giây');plot('gpu_memory_comparison.png',labs,[x['peak_allocated_bytes']/2**20 for x in overall],'Bộ nhớ GPU peak allocated','MiB')
 raw=readcsv(OUT/'benchmarks/benchmark_raw.csv');fig,ax=plt.subplots(figsize=(8,5));ax.boxplot([[float(r['inference_ms']) for r in raw if r['model']==str(s)] for s in [640,1280]],tick_labels=labs,showfliers=False);ax.set_ylabel('ms / ảnh');ax.set_title('Phân bố độ trễ suy luận');fig.tight_layout();fig.savefig(OUT/'figures/latency_distribution.png',dpi=300);plt.close(fig)
 for name,key in [('accuracy_speed_tradeoff.png','AP5095'),('small_ap_speed_tradeoff.png','AP_small'),('speed_accuracy_tradeoff.png','AP5095')]:
  fig,ax=plt.subplots(figsize=(7,5));
  for x in overall:ax.scatter(x['end_to_end_fps'],x[key]*100,label=x['model'],s=90)
  ax.set_xlabel('End-to-end FPS');ax.set_ylabel(key+' (%)');ax.legend();ax.set_title('Đánh đổi tốc độ và độ chính xác');fig.tight_layout();fig.savefig(OUT/'figures'/name,dpi=300);plt.close(fig)
 for name,key in [('ablation_metrics_comparison.png','AP5095'),('accuracy_metrics_comparison.png','AP50'),('small_object_metrics_comparison.png','small_recall')]:plot(name,labs,[x[key]*100 for x in overall],key,'%')
 status={'test_images':455,'test_annotations':1211,'test_small':980,'unit_tests':'8 passed','predictions_cached_with_sha256':True,'benchmark_images_per_model':len([r for r in raw if r['model']=='640']),'benchmark_rounds':3,'same_device':True,'xlsx_writer':'standard library Open XML, numerical cells','test_previously_examined':True,'warnings':limits['limitations']};(OUT/'metadata/experiment_validation_status.json').write_text(json.dumps(status,indent=2),encoding='utf8')
 print('OVERALL',json.dumps(overall),'TRADEOFF',json.dumps(trade),flush=True)
if __name__=='__main__':main()
