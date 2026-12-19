from pathlib import Path
import argparse, urllib.request
import pandas as pd
from config import RAW
URL="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
REQUIRED={"customerID","tenure","MonthlyCharges","TotalCharges","Churn"}
def download_dataset(force=False):
    RAW.parent.mkdir(parents=True,exist_ok=True)
    if RAW.exists() and not force: return RAW
    req=urllib.request.Request(URL,headers={"User-Agent":"Datheon-Churn/1.0"})
    with urllib.request.urlopen(req,timeout=60) as r: RAW.write_bytes(r.read())
    validate_dataset()
    return RAW
def validate_dataset():
    df=pd.read_csv(RAW)
    missing=REQUIRED-set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.shape != (7043,21): raise ValueError(f"Expected (7043,21), got {df.shape}")
    if df.customerID.duplicated().any(): raise ValueError("Duplicate customerID detected")
    return df
def load_dataset(download=False):
    if not RAW.exists():
        if not download: raise FileNotFoundError("Dataset missing; run python 05_Python_Source/data_loader.py --download")
        download_dataset()
    return validate_dataset()
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--download",action="store_true"); p.add_argument("--force",action="store_true"); a=p.parse_args()
    if a.download: download_dataset(a.force)
    d=load_dataset(); print("Validated dataset:",d.shape); print(d.head())
