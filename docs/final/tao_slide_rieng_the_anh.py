"""Tạo slide trình bày riêng phần việc Thế Anh từ kết quả epoch 6."""
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/final/Slide_rieng_The_Anh.pptx'
NAVY='101D31'; PANEL='1D3049'; TEAL='48D5CA'; WHITE='F5F8FC'; MUTED='AEBED0'; GOLD='F7BD62'; RED='F28D82'
prs=Presentation(); prs.slide_width=Inches(13.333); prs.slide_height=Inches(7.5)

def color(s): return RGBColor.from_string(s)
def rect(slide,x,y,w,h,fill,rounding=False):
    sh=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounding else MSO_SHAPE.RECTANGLE, Inches(x),Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb=color(fill); sh.line.fill.background()
    if rounding: sh.adjustments[0]=0.13
    return sh
def text(slide,x,y,w,h,content,size=20,fill=WHITE,bold=False,align=None):
    shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h)); tf=shape.text_frame
    tf.clear(); tf.word_wrap=True; tf.margin_left=tf.margin_right=Inches(.02); tf.margin_top=Inches(.01)
    p=tf.paragraphs[0]; p.text=content; p.font.name='Arial'; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=color(fill)
    if align is not None: p.alignment=align
    return shape
def base(title,kicker='PHẦN TRÌNH BÀY • VŨ THẾ ANH'):
    s=prs.slides.add_slide(prs.slide_layouts[6]); s.background.fill.solid(); s.background.fill.fore_color.rgb=color(NAVY)
    text(s,.65,.35,12,.32,kicker,10,TEAL,True); text(s,.65,.85,12, .65,title,30,WHITE,True)
    rect(s,.65,1.62,12.0,.02,TEAL)
    text(s,.65,7.1,11.5,.20,'Kết quả epoch 6 mang tính tạm thời • Validation v2',9,MUTED)
    text(s,12.22,7.08,.4,.23,f'{len(prs.slides):02d}',10,MUTED,align=PP_ALIGN.RIGHT)
    return s
def card(s,x,y,w,h,title,body):
    rect(s,x,y,w,h,PANEL,True); text(s,x+.22,y+.18,w-.44,.5,title,18,TEAL,True); text(s,x+.22,y+.78,w-.44,h-.9,body,17)

s=base('PHÁT HIỆN BIỂN BÁO GIAO THÔNG','BÁO CÁO CÁ NHÂN • VŨ THẾ ANH')
text(s,.7,2.02,7.0,.9,'Thí nghiệm tiling\nvà demo video',31,WHITE,True)
text(s,.72,3.5,6.9,1.05,'Môi trường • đánh giá mô hình • trình diễn',20,MUTED)
rect(s,.72,5.1,5.65,.7,PANEL,True); text(s,.95,5.29,5.2,.3,'Checkpoint epoch 6 • Kết quả tạm thời',15,TEAL,True)
s.shapes.add_picture(str(ROOT/'experiments/theanh_epoch6/video/frame_120.jpg'), Inches(7.65), Inches(2.05), width=Inches(5.0),height=Inches(2.82))
text(s,7.68,5.03,4.9,.75,'Khung hình từ video demo Hà Nội\nNguồn: Poiana11 / Wikimedia Commons • CC0',11,MUTED)

s=base('Phần việc được giao')
card(s,.7,2.0,3.83,2.0,'01  MÔI TRƯỜNG','Chuẩn bị GPU, thư viện, dữ liệu và checkpoint để chạy trên máy demo.')
card(s,4.75,2.0,3.83,2.0,'02  TILING','Thử chia lát ảnh; so sánh AP biển nhỏ và thời gian trên validation.')
card(s,8.8,2.0,3.83,2.0,'03  VIDEO','Chạy nhận diện, xuất video có box và đo tốc độ xử lý.')
text(s,.85,4.55,11.8,1.1,'Bàn giao: mã, cấu hình, checkpoint, số liệu, video, slide và log.\nSố liệu trong bài trình bày lấy từ thí nghiệm mới tại epoch 6.',19,MUTED)

s=base('Thiết lập trên máy demo')
card(s,.7,1.95,5.85,2.0,'PHẦN CỨNG & MÔI TRƯỜNG','RTX 4050 Laptop GPU • PyTorch 2.11 + CUDA 12.8\nUltralytics 8.4.220')
card(s,6.78,1.95,5.85,2.0,'DỮ LIỆU & CHECKPOINT','441 ảnh validation • 7 lớp biển báo\nYOLOv8s mới huấn luyện đến epoch 6')
text(s,.9,4.5,11.8,1.3,'Cả hai phép đo dùng cùng checkpoint, kích thước đầu vào 1280,\nconfidence 0,001 và NMS IoU 0,7; tối đa 100 dự đoán mỗi ảnh.',20,WHITE)
text(s,.9,6.15,11.8,.42,'Checkpoint mới khác checkpoint lịch sử của nhóm.',15,GOLD,True)

s=base('Tiling: chia ảnh để khảo sát biển nhỏ')
steps=[('1','CHIA ẢNH','Mảnh 640 × 640\nChồng lấn 20%'),('2','DỰ ĐOÁN','YOLO xử lý\ntừng mảnh'),('3','GHÉP BOX','Đưa về ảnh gốc\nvà NMS theo lớp'),('4','ĐÁNH GIÁ','COCOeval và\nso sánh thời gian')]
for i,(n,title,body) in enumerate(steps):
    x=.7+i*3.15; rect(s,x,2.2,2.94,2.35,PANEL,True); text(s,x+.2,2.37,.5,.5,n,24,TEAL,True); text(s,x+.2,3.0,2.6,.45,title,16,WHITE,True); text(s,x+.2,3.58,2.55,.7,body,15,MUTED)
text(s,.85,5.15,11.7,.8,'Mục đích: tăng mức chi tiết của biển nhỏ khi mô hình xử lý từng mảnh.\nChi phí: nhiều lần suy luận và có thể phát sinh lỗi ở biên mảnh.',18,WHITE)

s=base('Kết quả tiling trên validation')
text(s,.82,1.97,5.7,.42,'AP BIỂN NHỎ',17,MUTED,True)
for y,label,value,c in [(2.6,'Toàn ảnh',32.10,MUTED),(3.45,'Tiling',33.77,TEAL)]:
    text(s,.85,y,1.65,.42,label,17,WHITE); rect(s,2.55,y+.08,value*.11,.28,c,True); text(s,6.65,y-.02,1.1,.5,f'{value:.2f}%'.replace('.',','),18,WHITE,True)
rect(s,8.35,2.05,4.15,2.3,PANEL,True); text(s,8.6,2.3,3.7,.4,'THỜI GIAN / ẢNH',15,MUTED,True); text(s,8.6,2.95,3.7,.5,'42,21 → 136,78 ms',20,GOLD,True); text(s,8.6,3.58,3.5,.4,'Tiling chậm khoảng 3,24 lần',13,MUTED)
text(s,.85,4.85,11.8,.9,'AP nhỏ tăng 1,67 điểm; AP tổng thể giảm 37,71% → 34,70%.\nGPU đang huấn luyện đồng thời: số đo thời gian chỉ để tham khảo.',18,WHITE)
text(s,.85,6.22,11.7,.35,'Một checkpoint, một cấu hình tiling; chưa khái quát cho mọi trường hợp.',13,GOLD)

s=base('Demo video trên máy Thế Anh')
s.shapes.add_picture(str(ROOT/'experiments/theanh_epoch6/video/frame_120.jpg'), Inches(.75), Inches(2.0), width=Inches(7.2),height=Inches(4.05))
text(s,8.3,2.05,4.0,.55,'600 KHUNG HÌNH',21,TEAL,True)
text(s,8.3,2.74,4.1,.75,'Khoảng 20 giây\nCó box, lớp và độ tin cậy',17,WHITE)
text(s,8.3,3.78,4.0,.42,'14,51 khung hình/giây',18,GOLD,True)
text(s,8.3,4.32,4.15,1.3,'Tính suy luận, vẽ và ghi; không gồm đọc. GPU đồng thời huấn luyện.',15,MUTED)
text(s,.8,6.28,11.8,.48,'Nguồn video: Poiana11, Wikimedia Commons, CC0. Chưa xác minh là camera hành trình ô tô.',11,MUTED)

s=base('Kết luận và các bước bàn giao')
card(s,.7,2.0,5.8,2.55,'ĐÃ CÓ','Môi trường GPU, mã tiling, bảng kết quả, checkpoint tạm thời, video demo và log.')
card(s,6.75,2.0,5.85,2.55,'CẦN HOÀN TẤT','Chốt checkpoint; đo lại khi GPU rảnh; xác nhận quyền chia sẻ và diễn tập trình chiếu.')
text(s,.9,5.15,11.7,.9,'Kết quả video chưa có ground truth; validation đã dùng chọn checkpoint.\nKhông gán số liệu của checkpoint mới cho mô hình lịch sử.',17,GOLD)

OUT.parent.mkdir(parents=True,exist_ok=True); prs.save(OUT); print(OUT, 'slides:',len(prs.slides))
