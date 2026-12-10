import collections, hashlib, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent; data=ROOT/'datasets/vn_signs_split_v1'; out=ROOT/'bao_cao_eda'; out.mkdir(exist_ok=True)
by_hash=collections.defaultdict(list); all_anns=[]; class_counts=collections.Counter(); image_counts={}; categories={}
for split in ('train','val','test'):
 d=json.loads((data/'annotations'/f'{split}.json').read_text(encoding='utf-8')); categories={x['id']:x['name'] for x in d['categories']}; images={x['id']:x for x in d['images']}; image_counts[split]=len(images)
 for im in images.values():
  p=data/'images'/split/im['file_name']; h=hashlib.sha256()
  with p.open('rb') as f:
   for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
  by_hash[h.hexdigest()].append({'split':split,'image_id':im['id'],'file':im['file_name']})
 for a in d['annotations']:
  im=images[a['image_id']]; x,y,w,h=a['bbox']; all_anns.append((w*h,(x+w/2)/im['width'],(y+h/2)/im['height'])); class_counts[a['category_id']]+=1
duplicates=[v for v in by_hash.values() if len(v)>1]; cross=[v for v in duplicates if len({i['split'] for i in v})>1]
(out/'anh_trung_sha256.json').write_text(json.dumps({'groups':duplicates,'cross_split_groups':cross},ensure_ascii=False,indent=2),encoding='utf-8')
plt.rcParams['font.family']='DejaVu Sans'
fig,ax=plt.subplots(figsize=(10,5)); ids=sorted(categories); ax.bar([str(i) for i in ids],[class_counts[i] for i in ids]); ax.set(xlabel='ID lớp (xem bảng trong báo cáo)',ylabel='Số box',title='Số box theo lớp'); fig.tight_layout(); fig.savefig(out/'box_theo_lop.png',dpi=150); plt.close(fig)
areas=np.array([a[0] for a in all_anns]); fig,ax=plt.subplots(figsize=(9,5)); ax.hist(np.sqrt(areas),bins=np.linspace(0,200,51)); ax.axvline(32,color='orange',label='32 px'); ax.axvline(96,color='red',label='96 px'); ax.set(xlabel='Căn bậc hai diện tích box (pixel)',ylabel='Số box',title='Phân bố kích thước box (giới hạn 200 px)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'kich_thuoc_box.png',dpi=150); plt.close(fig)
fig,ax=plt.subplots(figsize=(9,5)); ax.hist2d([a[1] for a in all_anns],[a[2] for a in all_anns],bins=(30,20),range=[[0,1],[0,1]],cmap='hot'); ax.invert_yaxis(); ax.set(xlabel='Vị trí X tương đối',ylabel='Vị trí Y tương đối',title='Phân bố tâm box'); fig.tight_layout(); fig.savefig(out/'vi_tri_box.png',dpi=150); plt.close(fig)
sizes={'small':int((areas<1024).sum()),'medium':int(((areas>=1024)&(areas<9216)).sum()),'large':int((areas>=9216).sum())}
lines=['# Báo cáo EDA dữ liệu split v1','',f'- Ảnh: {sum(image_counts.values())}; train/val/test: {image_counts}.',f'- Box sau loại trùng chính xác: {len(all_anns)}; số box trung bình mỗi ảnh: {len(all_anns)/sum(image_counts.values()):.2f}.',f'- Theo diện tích: {sizes}.',f'- Nhóm ảnh trùng byte theo SHA-256: {len(duplicates)}; nhóm trùng giữa các tập: {len(cross)}.',f'- Biểu đồ kích thước giới hạn 200 pixel; số box ngoài giới hạn: {int((np.sqrt(areas)>200).sum())}.','','## Số box theo lớp','']
lines += [f'- {i}: {categories[i]} — {class_counts[i]}' for i in sorted(categories)]
lines += ['','Biểu đồ vị trí dùng tọa độ tâm box chuẩn hóa. Kiểm tra SHA-256 chỉ phát hiện ảnh có nội dung file giống hệt; không phát hiện ảnh gần trùng hoặc cùng cảnh. 50 ảnh vẽ nhãn là mẫu kiểm tra, không chứng minh toàn bộ annotation chính xác.']
(out/'bao_cao.md').write_text('\n'.join(lines)+'\n',encoding='utf-8'); print('EDA complete')

