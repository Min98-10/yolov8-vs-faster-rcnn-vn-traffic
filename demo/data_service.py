"""Read-only project artifacts used by the dashboard."""
import csv,json
from pathlib import Path
from engine import ROOT
BASE=ROOT/'experiments'/'ablation_study_final'
FIGURES={'matrix640':'confusion_matrix_640.png','matrix1280':'confusion_matrix_1280.png','map':'ablation_metrics_comparison.png','small':'small_object_metrics_comparison.png','classap':'per_class_ap50_comparison.png','classdelta':'per_class_delta_ap.png','prf':'precision_recall_f1_comparison.png','tp':'tp_fp_fn_comparison.png','size':'recall_by_size_comparison.png','area':'recall_by_object_area.png','latency':'latency_comparison.png','fps':'fps_comparison.png','vram':'gpu_memory_comparison.png','tradeoff':'accuracy_speed_tradeoff.png','smallpair':'small_objects_pairwise_comparison.png','errors':'fp_error_categories_comparison.png'}
GROUPS=['both_detected','only_640','only_1280','both_missed','classification_errors','localization_errors']
def read_csv(path):
 if not path.is_file(): return []
 with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def read_json(path):
 if not path.is_file(): return {}
 return json.loads(path.read_text(encoding='utf-8'))
def dashboard():
 m=BASE/'metrics'
 return {'summary':read_csv(m/'ablation_summary.csv'),'per_class':read_csv(m/'per_class_ap.csv'),'errors':read_csv(m/'error_analysis_summary.csv'),'error_categories':read_csv(m/'fp_error_categories.csv'),'deltas':read_csv(m/'ablation_deltas.csv'),'tradeoff':read_csv(m/'ablation_tradeoff.csv'),'pairwise':read_json(m/'small_objects_pairwise_summary.json'),'pairwise_classes':read_csv(m/'small_objects_pairwise_per_class.csv'),'benchmark':read_csv(BASE/'benchmarks'/'benchmark_summary.csv'),'faster_validation':read_json(ROOT/'ket_qua_v2'/'fasterrcnn_val_metrics.json').get('metrics',{}),'examples':examples()}
def examples():
 result=[]
 for row in read_csv(BASE/'visual_examples'/'visual_examples_index.csv'):
  group=row.get('group'); file=Path(row.get('full','').replace('\\','/')).name
  if group in GROUPS and file.endswith('_full.jpg') and (BASE/'visual_examples'/group/file).is_file(): result.append({'group':group,'file':file,'reason':row.get('reason','')})
 return result
