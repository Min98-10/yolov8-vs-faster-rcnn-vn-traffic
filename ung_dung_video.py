"""Giao diện nhận diện biển báo trong video trên máy tính."""
import os
import queue
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'experiments' / 'theanh_epoch6' / 'checkpoint.pt'
if not WEIGHTS.is_file():  # A fresh clone only has the downloaded demo weights.
    WEIGHTS = ROOT / 'demo' / 'checkpoints' / 'yolov8s_1280.pt'
OUTPUT = ROOT / 'video_ket_qua'


class App:
    def __init__(self, root):
        self.root = root
        self.source = tk.StringVar()
        self.confidence = tk.DoubleVar(value=0.25)
        self.quality = tk.StringVar(value='Nhanh (640)')
        self.status = tk.StringVar(value='Chọn video để bắt đầu.')
        self.progress_text = tk.StringVar(value='')
        self.messages = queue.Queue()
        self.output = None
        self.running = False
        root.title('Nhận diện biển báo')
        root.geometry('1000x760')
        root.minsize(850, 680)
        root.configure(bg='#0b1626')
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TButton', font=('Segoe UI', 11, 'bold'), padding=(20, 12),
                        background='#263a4f', foreground='#f4f8ff', borderwidth=0)
        style.map('TButton', background=[('active', '#36536a'), ('disabled', '#243343')],
                  foreground=[('disabled', '#788899')])
        style.configure('Accent.TButton', background='#27c9ae', foreground='#082b30')
        style.map('Accent.TButton', background=[('active', '#61e4cf'), ('disabled', '#40726d')],
                  foreground=[('disabled', '#b7d2cf')])
        style.configure('TProgressbar', thickness=8, background='#27c9ae', troughcolor='#273a4c', borderwidth=0)

        header = tk.Frame(root, bg='#0b1626', padx=38, pady=20)
        header.pack(fill='x')
        tk.Label(header, text='◉', font=('Segoe UI', 24, 'bold'), fg='#29d3b6', bg='#0b1626').pack(side='left')
        title = tk.Frame(header, bg='#0b1626')
        title.pack(side='left', padx=12)
        tk.Label(title, text='TRAFFIC VISION', font=('Segoe UI', 15, 'bold'), fg='#f4f8ff', bg='#0b1626').pack(anchor='w')
        tk.Label(title, text='NHẬN DIỆN BIỂN BÁO', font=('Segoe UI', 8, 'bold'), fg='#829bad', bg='#0b1626').pack(anchor='w')
        badge = tk.Label(header, text='  ●  TRAFFIC VISION  ', font=('Segoe UI', 9, 'bold'),
                         fg='#67e7cb', bg='#173e3f', padx=9, pady=7)
        badge.pack(side='right')

        body = tk.Frame(root, bg='#0b1626', padx=38)
        body.pack(fill='both', expand=True)
        heading = tk.Frame(body, bg='#0b1626')
        heading.pack(fill='x')
        tk.Label(heading, text='Video của bạn', font=('Segoe UI', 22, 'bold'), fg='white', bg='#0b1626').pack(side='left')
        tk.Label(heading, text='  VIDEO AI  ', font=('Segoe UI', 9, 'bold'), fg='#62e6d0', bg='#173d42',
                 padx=8, pady=4).pack(side='right')
        tk.Label(body, text='Chọn video  →  Bắt đầu nhận diện  →  Xem kết quả', font=('Segoe UI', 10), fg='#88a1b1', bg='#0b1626').pack(anchor='w', pady=(0, 14))
        self.preview = tk.Canvas(body, bg='#172b3e', height=260, highlightbackground='#2b4353', highlightthickness=1)
        self.preview.pack(fill='both', expand=True)
        self.preview_image = None
        self.preview.bind('<Configure>', self.draw_preview)
        self.preview.bind('<Button-1>', lambda event: self.choose_video() if not self.running else None)

        controls = tk.Frame(body, bg='#0b1626')
        controls.pack(fill='x', pady=(15, 0))
        self.choose = ttk.Button(controls, text='＋  Chọn video', command=self.choose_video)
        self.choose.pack(side='left')
        self.start_button = ttk.Button(controls, text='▶  Bắt đầu nhận diện', style='Accent.TButton', command=self.start)
        self.start_button.pack(side='left', padx=12)
        self.open_button = ttk.Button(controls, text='▶  Xem kết quả', command=self.open_video, state='disabled')
        self.open_button.pack(side='left')
        ttk.Button(controls, text='Thư mục', command=self.open_folder).pack(side='right')

        settings = tk.Frame(body, bg='#0b1626')
        settings.pack(fill='x', pady=(18, 0))
        tk.Label(settings, text='CHẾ ĐỘ', font=('Segoe UI', 9, 'bold'), fg='#8fa7b6', bg='#0b1626').pack(side='left')
        self.quality_input = ttk.Combobox(settings, textvariable=self.quality, state='readonly', width=17,
                                          values=('Nhanh (640)', 'Chi tiết (1280)'))
        self.quality_input.pack(side='left', padx=(10, 25))
        tk.Label(settings, text='ĐỘ TIN CẬY', font=('Segoe UI', 9, 'bold'), fg='#8fa7b6', bg='#0b1626').pack(side='left')
        self.conf_input = ttk.Spinbox(settings, from_=0.05, to=0.95, increment=0.05, width=6,
                                      textvariable=self.confidence, format='%.2f')
        self.conf_input.pack(side='left', padx=10)

        footer = tk.Frame(body, bg='#172b3e', padx=20, pady=14)
        footer.pack(fill='x', pady=(20, 20))
        line = tk.Frame(footer, bg='#172b3e')
        line.pack(fill='x')
        tk.Label(line, textvariable=self.status, font=('Segoe UI', 10, 'bold'), fg='#e9f5f7', bg='#172b3e',
                 wraplength=580, justify='left').pack(side='left')
        tk.Label(line, textvariable=self.progress_text, font=('Segoe UI', 9), fg='#93b0ba', bg='#172b3e').pack(side='right')
        self.progress = ttk.Progressbar(footer, mode='determinate', maximum=100)
        self.progress.pack(fill='x', pady=(12, 0))
        root.after(100, self.poll)

    def choose_video(self):
        path = filedialog.askopenfilename(title='Chọn video', filetypes=[
            ('Video', '*.mp4 *.avi *.mov *.mkv *.webm *.m4v'), ('Tất cả tệp', '*.*')])
        if path:
            self.source.set(path)
            self.load_preview(path)
            self.status.set('Đã chọn video. Nhấn Bắt đầu nhận diện.')

    def load_preview(self, path):
        try:
            import cv2
            from PIL import Image
            cap = cv2.VideoCapture(path)
            ok, frame = cap.read()
            cap.release()
            self.preview_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) if ok else None
        except Exception:
            self.preview_image = None
        self.draw_preview()

    def draw_preview(self, event=None):
        self.preview.delete('all')
        width, height = self.preview.winfo_width(), self.preview.winfo_height()
        if self.preview_image is not None:
            from PIL import ImageTk
            picture = self.preview_image.copy()
            picture.thumbnail((max(width, 1), max(height, 1)))
            self.preview_photo = ImageTk.PhotoImage(picture)
            self.preview.create_image(width // 2, height // 2, image=self.preview_photo)
        else:
            self.preview.create_rectangle(0, 0, width, height, fill='#14283a', outline='')
            for x in range(0, width, 52):
                self.preview.create_line(x, 0, x, height, fill='#193246')
            for y in range(0, height, 52):
                self.preview.create_line(0, y, width, y, fill='#193246')
            cx, cy = width // 2, height // 2
            self.preview.create_oval(cx-45, cy-70, cx+45, cy+20, fill='#204b50', outline='#3bd8bf', width=2)
            self.preview.create_polygon(cx-11, cy-46, cx-11, cy-5, cx+23, cy-25, fill='#71ead6', outline='')
            self.preview.create_text(cx, cy+52, text='Chọn video để bắt đầu', fill='#e5f4f5', font=('Segoe UI', 13, 'bold'))
            self.preview.create_text(cx, cy+78, text='MP4  •  MOV  •  AVI  •  WEBM', fill='#83a6b5', font=('Segoe UI', 9))
            if width > 550:
                self.preview.create_polygon(70, cy-35, 105, cy-92, 140, cy-35, fill='#f9bd5c', outline='#ffe5a0', width=3)
                self.preview.create_text(105, cy-53, text='!', fill='#223044', font=('Segoe UI', 23, 'bold'))
                self.preview.create_oval(width-145, cy-105, width-65, cy-25, fill='#f4f8f8', outline='#ff7272', width=7)
                self.preview.create_text(width-105, cy-65, text='50', fill='#18364b', font=('Segoe UI', 21, 'bold'))

    def start(self):
        if self.running:
            return
        source = Path(self.source.get()) if self.source.get() else None
        if not source or not source.is_file():
            messagebox.showwarning('Chưa chọn video', 'Hãy chọn một video trên máy.')
            return
        if not WEIGHTS.is_file():
            messagebox.showerror('Thiếu mô hình', f'Không tìm thấy checkpoint:\n{WEIGHTS}')
            return
        try:
            confidence = float(self.confidence.get())
            if not 0.05 <= confidence <= 0.95:
                raise ValueError()
        except (ValueError, tk.TclError):
            messagebox.showwarning('Độ tin cậy', 'Nhập giá trị từ 0,05 đến 0,95.')
            return
        self.running = True
        self.output = None
        self.progress['value'] = 0
        self.progress_text.set('')
        self.start_button['state'] = self.choose['state'] = self.conf_input['state'] = 'disabled'
        self.quality_input['state'] = 'disabled'
        self.open_button['state'] = 'disabled'
        self.status.set('Đang tải mô hình và chuẩn bị video...')
        imgsz = 640 if self.quality.get() == 'Nhanh (640)' else 1280
        threading.Thread(target=self.process, args=(source, confidence, imgsz), daemon=True).start()

    def process(self, source, confidence, imgsz=1280):
        cap = writer = None
        output = None
        success = False
        try:
            import cv2
            import torch
            from ultralytics import YOLO
            from demo_the_anh import predict
            from types import SimpleNamespace

            cap = cv2.VideoCapture(str(source))
            if not cap.isOpened():
                raise RuntimeError('Không thể mở video. Hãy thử một tệp video khác.')
            fps = cap.get(cv2.CAP_PROP_FPS)
            width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            if fps <= 0 or width <= 0 or height <= 0:
                raise RuntimeError('Không đọc được kích thước hoặc tốc độ của video.')
            model = YOLO(str(WEIGHTS))
            device = '0' if torch.cuda.is_available() else 'cpu'
            args = SimpleNamespace(tile=0, overlap=0.2, imgsz=imgsz, conf=confidence,
                                   iou=0.7, max_det=100, device=device)
            OUTPUT.mkdir(exist_ok=True)
            # Exclusive creation prevents accidental replacement of earlier results.
            for number in range(1, 10000):
                output = OUTPUT / f'{source.stem}_nhan_dien_{number:03d}.mp4'
                try:
                    with output.open('xb'):
                        pass
                    break
                except FileExistsError:
                    continue
            else:
                raise RuntimeError('Không tạo được tên tệp kết quả mới.')
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError('Không thể tạo video kết quả trên máy này.')
            count = 0
            start = time.perf_counter()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                for x1, y1, x2, y2, score, cls in predict(model, frame, args):
                    p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                    cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
                    cv2.putText(frame, f'{model.names[cls]} {score:.2f}', (p1[0], max(15, p1[1]-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
                writer.write(frame)
                count += 1
                if count == 1 or count % 5 == 0:
                    self.messages.put(('progress', count, total, device))
            if not count:
                raise RuntimeError('Video không có khung hình đọc được.')
            writer.release()
            writer = None
            success = True
            self.messages.put(('done', output, count, time.perf_counter() - start))
        except Exception as exc:
            self.messages.put(('error', str(exc)))
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
            if output is not None and not success:
                try:
                    output.unlink(missing_ok=True)
                except OSError:
                    pass

    def poll(self):
        try:
            while True:
                msg = self.messages.get_nowait()
                if msg[0] == 'progress':
                    _, count, total, device = msg
                    if total:
                        self.progress['value'] = min(100, count * 100 / total)
                    self.status.set('Đang nhận diện...')
                    self.progress_text.set(f'Đã xử lý {count}' + (f' / {total}' if total else '') + f' khung hình • {"GPU" if device == "0" else "CPU"}')
                elif msg[0] in ('done', 'error'):
                    self.running = False
                    self.start_button['state'] = self.choose['state'] = self.conf_input['state'] = 'normal'
                    self.quality_input['state'] = 'readonly'
                    if msg[0] == 'done':
                        _, self.output, count, elapsed = msg
                        self.progress['value'] = 100
                        self.status.set(f'Hoàn tất! Đã lưu: {self.output.name}')
                        self.progress_text.set(f'{count} khung hình • {count / elapsed:.2f} khung hình/giây')
                        self.open_button['state'] = 'normal'
                    else:
                        self.status.set('Không thể xử lý video.')
                        messagebox.showerror('Lỗi xử lý', msg[1])
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def open_video(self):
        if self.output and self.output.is_file():
            os.startfile(self.output)

    def open_folder(self):
        OUTPUT.mkdir(exist_ok=True)
        os.startfile(OUTPUT)


if __name__ == '__main__':
    root = tk.Tk()
    App(root)
    root.mainloop()
