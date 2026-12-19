from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'01_Dataset/raw/Telco-Customer-Churn.csv'
CLEAN=ROOT/'01_Dataset/processed/cleaned_data.csv'
MODELS=ROOT/'07_Trained_Models'
