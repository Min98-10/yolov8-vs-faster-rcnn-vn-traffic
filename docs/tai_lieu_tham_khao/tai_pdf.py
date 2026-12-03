"""Download the three cited arXiv PDFs without overwriting existing files."""
from pathlib import Path
from urllib.request import Request, urlopen
import os
import ssl


HERE = Path(__file__).resolve().parent
PAPERS = {
    'YOLO_Redmon_arxiv_1506.02640.pdf': 'https://arxiv.org/pdf/1506.02640',
    'Faster_RCNN_Ren_arxiv_1506.01497.pdf': 'https://arxiv.org/pdf/1506.01497',
    'SAHI_Akyon_arxiv_2202.06934.pdf': 'https://arxiv.org/pdf/2202.06934',
}

def build_ssl_context():
    """Verify TLS using the system trust store plus the certifi CA bundle when available."""
    context = ssl.create_default_context()
    try:
        import certifi
        context.load_verify_locations(cafile=certifi.where())
        print("Using system trust store and certifi CA bundle.")
    except ImportError:
        print("certifi unavailable; using the system trust store.")
    return context


def main():
    context = build_ssl_context()
    failures = []
    for name, url in PAPERS.items():
        destination = HERE / name
        temporary = HERE / (name + '.part')
        if destination.exists():
            print('Already exists, not overwritten:', destination)
            continue
        if temporary.exists():
            print('Partial file exists; inspect it before retrying:', temporary)
            failures.append(name)
            continue
        try:
            request = Request(url, headers={'User-Agent': 'TrafficSignResearch/1.0'})
            with urlopen(request, timeout=60, context=context) as source, temporary.open('xb') as target:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    target.write(chunk)
            with temporary.open('rb') as check:
                if check.read(5) != b'%PDF-':
                    raise ValueError('Downloaded response is not a PDF')
            os.replace(temporary, destination)
            print('Downloaded:', destination)
        except Exception as exc:
            print('Failed:', name, '-', exc)
            failures.append(name)
    if failures:
        raise SystemExit('Some PDFs were not downloaded; inspect any .part files before retrying.')

if __name__ == '__main__':
    main()
