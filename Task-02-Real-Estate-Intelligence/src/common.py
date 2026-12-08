from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "housing.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "housing_cleaned.csv"
TARGET = "median_house_value"

def load_raw():
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"{RAW_CSV} not found. Run: python src/download_data.py")
    return pd.read_csv(RAW_CSV)

def load_clean():
    if not CLEAN_CSV.exists():
        raise FileNotFoundError(f"{CLEAN_CSV} not found. Run notebook 03 first.")
    return pd.read_csv(CLEAN_CSV)
