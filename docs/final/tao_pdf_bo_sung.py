"""Append a clearly marked interim-results page to existing report and slides."""
from io import BytesIO
from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
pdfmetrics.registerFont(TTFont('ArialVN', r'C:\Windows\Fonts\arial.ttf'))

def page(width, height, slide=False):
    buf=BytesIO(); c=canvas.Canvas(buf,pagesize=(width,height))
    if slide:
        c.scale(width/960, height/540)
        height=540
    x=40; y=height-48
    c.setFont('ArialVN', 20 if slide else 17)
    c.drawString(x,y,'Bổ sung: tiling và demo video — kết quả tạm thời')
    y-=38
    lines=[
        'Checkpoint YOLOv8s huấn luyện lại epoch 6; 441 ảnh validation.',
        'Khác checkpoint lịch sử; huấn luyện vẫn tiếp tục.',
        '',
        'Chỉ số                             Toàn ảnh                Tiling',
        'AP nhỏ                              32,10%                  33,77%',
        'AP@0.5:0.95                    37,71%                  34,70%',
        'Thời gian/ảnh                    42,21 ms                136,78 ms',
        '',
        'Tiling: mảnh 640, chồng lấn 20%, imgsz 1280, NMS IoU 0,7.',
        'RTX 4050 đang huấn luyện đồng thời; thời gian chỉ tham khảo.',
        'Đo sau đọc ảnh, gồm lần đầu; không so trực tiếp số liệu RTX 3060.',
        '',
        'Video 600 khung hình: 14,51 khung hình/giây xử lý; gồm vẽ/ghi,',
        'không gồm đọc; GPU đồng thời huấn luyện; không có nhãn video.',
        'Nguồn video: Poiana11, Wikimedia Commons, Hanoi2.webm, CC0.',
        '',
        'Chi tiết: docs/ket_qua_tiling_video_the_anh.md',
        'Bổ sung này cập nhật các chỗ trước đó ghi tiling là hướng tương lai.',
    ]
    c.setFont('ArialVN', 16 if slide else 11)
    spacing=23 if slide else 21
    for line in lines:
        c.drawString(x,y,line); y-=spacing
    c.save(); buf.seek(0); return PdfReader(buf).pages[0]

def main():
    for name in ('bao_cao','slide'):
        src=PdfReader(OUT/f'{name}.pdf'); writer=PdfWriter()
        for p in src.pages: writer.add_page(p)
        size=src.pages[0].mediabox
        writer.add_page(page(float(size.width),float(size.height),name=='slide'))
        target=OUT/f'{name}_cap_nhat.pdf'
        with target.open('wb') as f: writer.write(f)
        print(target, 'pages:',len(writer.pages))

if __name__=='__main__': main()
