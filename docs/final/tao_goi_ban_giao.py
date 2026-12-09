"""Package a fixed checkpoint, demo, result files and a training-log snapshot."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'experiments/theanh_epoch6'
TRAIN=ROOT/'experiments/Y2_v2_yolov8s_1280-2'
OUT=ROOT/'experiments/ban_giao_the_anh_epoch6.zip'

def main():
    files={
      ROOT/'docs/final/bao_cao_cap_nhat.pdf':'bao_cao_cap_nhat.pdf',
      ROOT/'docs/final/slide_cap_nhat.pdf':'slide_cap_nhat.pdf',
      ROOT/'docs/final/huong_dan_ban_giao_the_anh.md':'huong_dan_ban_giao_the_anh.md',
      ROOT/'docs/ket_qua_tiling_video_the_anh.md':'ket_qua_tiling_video_the_anh.md',
      ROOT/'demo_the_anh.py':'code/demo_the_anh.py',
      ROOT/'danh_gia_coco.py':'code/danh_gia_coco.py',
      ROOT/'requirements-demo.txt':'code/requirements-demo.txt',
      RUN/'checkpoint.pt':'checkpoint_epoch6.pt',
      RUN/'video/demo.mp4':'video/demo.mp4',
      RUN/'video/frame_120.jpg':'video/frame_120.jpg',
      RUN/'video/settings.json':'video/settings.json',
      RUN/'video/timing.json':'video/timing.json',
      TRAIN/'args.yaml':'training/args.yaml',
      TRAIN/'results.csv':'training/results_snapshot.csv',
    }
    for split in ('baseline','tiling'):
        for name in ('predictions.json','settings.json','timing.json','coco_metrics.json'):
            files[RUN/split/name]=f'{split}/{name}'
    for path in files:
        if not path.is_file(): raise SystemExit(f'Missing required file: {path}')
    if OUT.exists(): raise SystemExit(f'Output already exists: {OUT}')
    with ZipFile(OUT,'x',allowZip64=True) as z:
        for path,name in files.items():
            z.write(path,name,compress_type=ZIP_STORED if path.suffix in ('.pt','.mp4','.jpg','.pdf') else ZIP_DEFLATED)
        z.writestr('training/NOTE.txt','results_snapshot.csv is a snapshot while training was running, not the final log. Validation images and video source are not bundled.\n')
    with ZipFile(OUT) as z:
        bad=z.testzip()
        if bad: raise SystemExit(f'ZIP verification failed: {bad}')
        print(f'Created {OUT}; {len(z.namelist())} files; verified CRC')

if __name__=='__main__': main()
