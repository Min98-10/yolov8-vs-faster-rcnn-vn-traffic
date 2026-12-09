import json
import sys


# Windows PowerShell may expose a legacy code page.  Keep diagnostics readable
# when category names contain Vietnamese characters.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

with open("data/raw/traffic_train/train_traffic_sign_dataset.json", encoding="utf-8") as f:
    data = json.load(f)

print("Kieu du lieu:", type(data))
if isinstance(data, dict):
    for key, value in data.items():
        print(f"\n--- Key: {key} | kieu: {type(value).__name__} | so luong: {len(value) if hasattr(value, '__len__') else value}")
        if isinstance(value, list) and value:
            print("Phan tu dau tien:", value[0])
else:
    print("So phan tu:", len(data))
    print("Phan tu dau tien:", data[0])
