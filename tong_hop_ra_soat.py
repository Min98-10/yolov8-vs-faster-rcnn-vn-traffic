import json,pathlib,collections
root=pathlib.Path(__file__).resolve().parent; v1=root/'datasets/vn_signs_split_v1'; out=root/'bao_cao_eda'; groups=json.loads((out/'anh_trung_khac_nhan.json').read_text(encoding='utf8')); data={s:json.loads((v1/'annotations'/f'{s}.json').read_text(encoding='utf8')) for s in ('train','val','test')}; decisions=json.loads((root/'datasets/vn_signs_split_v2_proposed/decisions.json').read_text(encoding='utf8')); lines=['# Rà soát ảnh trùng và nhãn', '', 'Đây là danh sách ưu tiên kiểm tra, không phải xác nhận nhãn đúng. Tập test cần giữ kín cho lựa chọn mô hình; chỉ sửa lỗi ground truth theo quy tắc dữ liệu cố định, ghi lại trước khi đánh giá.', '', '| Nhóm | Tập | Ảnh và số box | Nhận xét tự động | Ảnh đối chiếu |', '|---|---|---|---|---|']
for n,g in enumerate(groups,1):
 summaries=[]; counts=[]; classes=[]; internal=False
 for im in g:
  aa=[a for a in data[im['split']]['annotations'] if a['image_id']==im['image_id']]; counts.append(len(aa)); classes.append(set(a['category_id'] for a in aa)); summaries.append(f"{im['file']} ({len(aa)})")
  def iou(a,b):
   x,y,w,h=a['bbox']; X,Y,W,H=b['bbox']; inter=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y)); return inter/(w*h+W*H-inter) if inter else 0
  internal |= any(iou(a,b)>.5 for k,a in enumerate(aa) for b in aa[k+1:])
 notes=[]
 if len(set(counts))>1: notes.append('số box khác nhau')
 if any(c!=classes[0] for c in classes[1:]): notes.append('tập lớp khác nhau')
 if internal: notes.append('có box chồng lấn IoU > 0,5')
 if not notes: notes.append('cùng số box và tập lớp; tọa độ khác')
 lines.append(f"| {n:02} | {g[0]['split']} | {', '.join(summaries)} | {', '.join(notes)} | [Xem](nhom_anh_trung/nhom_{n:02}.jpg) |")
lines += ['', '## Nhận xét đã xem trực quan', '', '- Nhóm 08: ảnh 7426.png có ba biển giới hạn tốc độ được gán lớp 4; ảnh 10799.png còn gán các biển này thêm lớp 5. Bản 7426 là lựa chọn hợp lý hơn, nhưng vẫn cần kiểm tra đầy đủ.', '- Nhóm 07: hai bản có thêm biển phía phải mà 7288.png không có; 8248.png và 10718.png cũng có mâu thuẫn lớp. Chưa tự gộp hoặc chọn nhãn.', '- Nhóm 11: nhiều box lớp 6 chồng lên cùng vị trí biển nhỏ; cần kiểm tra tọa độ box và giữ một nhãn phù hợp.', '', 'Bản v2_proposed chọn ảnh ít box hơn theo quy tắc cơ học, không phải xác nhận đầy đủ. Không dùng để báo cáo chính trước khi rà soát.']
(out/'ra_soat_anh_trung.md').write_text('\n'.join(lines)+'\n',encoding='utf8'); print('Wrote review report; groups:',len(groups))
