"""Скачивает датасет с Kaggle и проверяет контрольную сумму.

    python scripts/00_download_data.py

Если сеть закрыта, скачайте архив вручную со страницы
https://www.kaggle.com/datasets/edumagalhaes/quality-prediction-in-a-mining-process
и положите MiningProcess_Flotation_Plant_Database.csv в data/raw/.
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/edumagalhaes/quality-prediction-in-a-mining-process"
NAME = "MiningProcess_Flotation_Plant_Database.csv"
SHA256 = "ae0231a0bd2e14aac39cf978d81db6c71907a42aade19327816692c4e30cb956"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    target = DEST / NAME
    if not target.exists():
        print("Скачиваю архив (~53 МБ)...")
        with urllib.request.urlopen(URL, timeout=300) as r:
            data = r.read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extract(NAME, DEST)
    digest = sha256(target)
    if digest != SHA256:
        print(f"ВНИМАНИЕ: контрольная сумма не совпала\n  ожидалась {SHA256}\n  получена  {digest}")
        return 1
    print(f"OK: {target} ({target.stat().st_size / 1e6:.0f} МБ), sha256 совпал")
    return 0


if __name__ == "__main__":
    sys.exit(main())
