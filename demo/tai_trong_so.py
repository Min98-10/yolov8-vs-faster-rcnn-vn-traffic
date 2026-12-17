"""Download the demo weights from Hugging Face and verify their SHA-256."""
import hashlib, json, os, sys, urllib.request
from pathlib import Path

# Hugging Face model repository, for example 'ten-tai-khoan/vn-traffic-sign-weights'. Must be public.
HF_REPO = 'Min98-100/vn-traffic-sign-weights'
BASE_URL = os.environ.get('DEMO_WEIGHTS_URL') or (f'https://huggingface.co/{HF_REPO}/resolve/main' if HF_REPO else '')
FOLDER = Path(__file__).resolve().parent / 'checkpoints'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(name, expected):
    target, part = FOLDER / name, FOLDER / (name + '.part')
    try:
        with urllib.request.urlopen(f'{BASE_URL}/{name}', timeout=60) as r, part.open('wb') as f:
            total, done, shown = int(r.headers.get('Content-Length') or 0), 0, -1
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                percent = done * 100 // total if total else 0
                if percent // 10 != shown:
                    shown = percent // 10
                    print(f'  {name}: {done / 1e6:.0f} MB ({percent}%)', flush=True)
        if digest(part) != expected:
            raise ValueError('SHA-256 does not match sha256.json')
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def main():
    hashes = json.loads((FOLDER / 'sha256.json').read_text(encoding='utf-8'))
    missing = [n for n, h in hashes.items() if not (FOLDER / n).is_file() or digest(FOLDER / n) != h]
    if not missing:
        print('Demo weights: OK')
        return 0
    if not BASE_URL:
        print('Missing weights: ' + ', '.join(missing) + '. Set HF_REPO in demo/tai_trong_so.py.')
        return 1
    for name in missing:
        print(f'Downloading {name} ...', flush=True)
        try:
            download(name, hashes[name])
        except (OSError, ValueError) as e:
            print(f'Could not download {name}: {e}')
            return 1
    print('Demo weights: OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
