from pathlib import Path
from urllib.request import urlretrieve
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "housing.csv"
URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists():
        print(f"Raw file already exists; preserving it: {RAW_FILE}")
        df = pd.read_csv(RAW_FILE)
    else:
        print(f"Downloading dataset from: {URL}")
        urlretrieve(URL, RAW_FILE)
        df = pd.read_csv(RAW_FILE)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("SHA256:", sha256(RAW_FILE))
    if df.shape != (20640, 10):
        print("WARNING: dataset shape differs from the commonly documented mirror; inspect source/version.")
    print("Saved raw dataset:", RAW_FILE)

if __name__ == "__main__":
    main()
