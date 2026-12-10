import json, collections, pathlib, random
p=pathlib.Path('data/raw/traffic_train/train_traffic_sign_dataset.json')
d=json.loads(p.read_text(encoding='utf-8')); images={i['id']:i for i in d['images']}; counts=collections.Counter(); sizes=collections.Counter(); anns=collections.Counter(); invalid=outside=duplicate=0; seen=set()
for a in d['annotations']:
 im=images.get(a['image_id'])
 if not im: invalid+=1; continue
 x,y,w,h=a['bbox']; key=(a['image_id'],a['category_id'],x,y,w,h)
 if key in seen: duplicate+=1
 seen.add(key)
 if w<=0 or h<=0: invalid+=1; continue
 if x<0 or y<0 or x+w>im['width'] or y+h>im['height']: outside+=1
 counts[a['category_id']]+=1; anns[a['image_id']]+=1
 area=w*h; sizes['small' if area<1024 else 'medium' if area<9216 else 'large']+=1
missing=sum(not (p.parent/'images'/i['file_name']).is_file() for i in images.values())
lines=['# Thống kê dữ liệu gốc','',f'- Ảnh: {len(images)}',f'- Annotation: {len(d["annotations"])}',f'- Ảnh không có box hợp lệ: {sum(i not in anns for i in images)}',f'- Ảnh thiếu trên đĩa: {missing}',f'- Số street_id: {len(set(i["street_id"] for i in images.values()))}',f'- Box không hợp lệ hoặc ảnh tham chiếu không tồn tại: {invalid}',f'- Box vượt ranh giới ảnh: {outside}',f'- Box trùng chính xác (cùng ảnh, lớp và tọa độ): {duplicate}',f'- Kích thước box gốc: {dict(sizes)}','', '## Số box theo category_id','']
for c in d['categories']: lines.append(f'- {c["id"]}: {c["name"]}: {counts[c["id"]]}')
lines += ['', 'Kích thước dùng diện tích bbox gốc, chưa cắt theo biên ảnh. Đây là thống kê ban đầu, chưa kiểm tra ảnh trùng hoặc xác nhận trực quan nhãn.']
pathlib.Path('bao_cao_thong_ke.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Report created:',len(images),'images,',len(d['annotations']),'annotations; invalid',invalid,'outside',outside,'duplicates',duplicate)
