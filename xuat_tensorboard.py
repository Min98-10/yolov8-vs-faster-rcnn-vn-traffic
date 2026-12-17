"""Export existing epoch summaries to TensorBoard; does not invent batch logs."""
import csv,json
from pathlib import Path
try:
 from torch.utils.tensorboard import SummaryWriter
except ImportError:
 raise SystemExit('Install TensorBoard: python -m pip install tensorboard')
root=Path(__file__).resolve().parent
runs=[
 ('yolo640', 'Y1_v2_yolov8s_640-2/results.csv', 'yolo640_results.csv'),
 ('yolo1280', 'Y2_v2_yolov8s_1280/results.csv', 'yolo1280_results.csv'),
 ('fasterrcnn', 'F1_fasterrcnn_v2/metrics.jsonl', 'fasterrcnn_metrics.jsonl'),
 ('fasterrcnn_balanced', 'F2_fasterrcnn_balanced/metrics.jsonl', 'mat_can_bang/fasterrcnn_balanced_metrics.jsonl'),
]
for name,live,archived in runs:
 path=root/'experiments'/live
 if not path.is_file(): path=root/'ket_qua_v2'/archived
 if not path.is_file(): print('Missing:',path); continue
 writer=SummaryWriter(log_dir=str(root/'tensorboard_logs'/name))
 if path.suffix=='.csv':
  with path.open(encoding='utf8',newline='') as f:
   for row in csv.DictReader(f,skipinitialspace=True):
    row={k.strip():v for k,v in row.items()}; epoch=int(float(row['epoch']))
    for k,v in row.items():
     if k!='epoch' and v:
      try: writer.add_scalar(k,float(v),epoch)
      except ValueError: pass
 else:
  for line in path.read_text(encoding='utf8').splitlines():
   row=json.loads(line); epoch=row['epoch']
   for key in ('train_loss','val_ap50_95','seconds'):
    if key in row: writer.add_scalar(key,row[key],epoch)
 writer.close(); print('Exported epoch summaries:',name)
print('These are reconstructed from historical metrics, not original live event logs.')
