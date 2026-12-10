"""Independent consistency checks against stored tables and provenance metadata."""
from pathlib import Path
import csv,json,math,zipfile,xml.etree.ElementTree as ET
from evaluation import ROOT,OUT,DATA,WEIGHTS,sha
def rows(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
 gt=json.loads((DATA/'annotations/test.json').read_text(encoding='utf8'));result=json.loads((OUT/'metrics/summary_metrics.json').read_text(encoding='utf8'));pair=rows(OUT/'metrics/small_objects_pairwise.csv');per=rows(OUT/'metrics/error_analysis_per_class.csv');raw=rows(OUT/'benchmarks/benchmark_raw.csv');scores=rows(OUT/'metrics/per_class_ap.csv');images={x['id'] for x in gt['images']};cats={x['id'] for x in gt['categories']};checks={}
 checks['dataset_455_1211_980']=len(images)==455 and len(gt['annotations'])==1211 and len(pair)==980
 checks['unique_pair_ids']=len({r['gt_id'] for r in pair})==980
 for s in [640,1280]:
  meta=json.loads((OUT/'metadata'/f'yolo{s}_metadata.json').read_text(encoding='utf8'));pred=json.loads((OUT/'predictions'/f'yolo{s}.json').read_text(encoding='utf8'));v=result['overall'][str(s)];by=[x for x in per if int(x['model'])==s]
  checks[f'{s}_checkpoint_and_gt_hash_match']=meta['input']['checkpoint_sha256']==sha(WEIGHTS[s]) and meta['input']['test_annotations_sha256']==sha(DATA/'annotations/test.json')
  checks[f'{s}_all_455_images_processed']=set(meta['completed_ids'])==images
  checks[f'{s}_prediction_valid']=all(p['image_id'] in images and p['category_id'] in cats and 0<=p['score']<=1 and len(p['bbox'])==4 and all(math.isfinite(float(x)) for x in p['bbox']) and p['bbox'][2]>0 and p['bbox'][3]>0 for p in pred)
  checks[f'{s}_counting_and_class_sums']=v['TP']+v['FN']==1211 and v['TP']+v['FP']==sum(p['score']>=.25 for p in pred) and all(sum(int(x[k]) for x in by)==v[k] for k in ('TP','FP','FN'))
  checks[f'{s}_precision_recall_f1']=math.isclose(v['precision'],v['TP']/(v['TP']+v['FP'])) and math.isclose(v['recall'],v['TP']/1211) and math.isclose(v['F1'],2*v['TP']/(2*v['TP']+v['FP']+v['FN']))
  checks[f'{s}_small_pair_counts']=sum(r[f'detected_{s}']=='True' for r in pair)==v['small_TP'] and v['small_TP']+v['small_FN']==980
  checks[f'{s}_benchmark_3x455']=len([x for x in raw if int(x['model'])==s])==3*455
 counts={k:sum(r['group']==k for r in pair) for k in 'ABCD'};checks['groups_sum']=sum(counts.values())==980;checks['group_equations']=counts['A']+counts['B']==result['overall']['640']['small_TP'] and counts['A']+counts['C']==result['overall']['1280']['small_TP'] and counts['C']+counts['D']==result['overall']['640']['small_FN'] and counts['B']+counts['D']==result['overall']['1280']['small_FN']
 checks['class_gt_totals']=sum(int(x['GT Count']) for x in scores)==1211 and sum(int(x['Small GT Count']) for x in scores)==980
 for f in (OUT/'metrics').glob('*.xlsx'):
  with zipfile.ZipFile(f) as z:
   assert z.testzip() is None
   for name in z.namelist():
    if name.endswith(('.xml','.rels')):ET.fromstring(z.read(name))
  checks['xlsx_xml_'+f.stem]=True
 checks['visual_index_exists']=(OUT/'visual_examples/visual_examples_index.csv').is_file();checks['crowd_is_zero']=all(x.get('iscrowd',0)==0 for x in gt['annotations'])
 payload={'passed':all(checks.values()),'checks':checks,'protocol':{'dataset':'v2 reviewed test','confidence_for_AP_export':.001,'nms_iou':.7,'max_det':100,'fixed_threshold_confidence':.25,'matching_iou':.5,'small_area':'bbox original pixels < 1024','coco_area_boundary':'pycocotools includes endpoints'},'limitations':['XLSX ZIP and XML structure checked; not visually opened in Excel.','Test set has previously been examined.','Earlier 640 concurrent writer means provenance not conclusively proved.']}
 (OUT/'metrics/validation_checks.json').write_text(json.dumps(payload,indent=2),encoding='utf8');print(json.dumps(payload,indent=2));assert payload['passed']
if __name__=='__main__':main()
