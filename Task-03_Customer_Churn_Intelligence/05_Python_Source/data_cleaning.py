import pandas as pd
from config import CLEAN
def clean_dataset(df):
    x=df.copy()
    x.columns=x.columns.str.strip()
    x['TotalCharges']=pd.to_numeric(x['TotalCharges'].astype(str).str.strip(),errors='coerce')
    zero_blank=x['TotalCharges'].isna() & x['tenure'].eq(0)
    x.loc[zero_blank,'TotalCharges']=0.0
    x['Churn']=x['Churn'].astype(str).str.strip()
    x['churn_flag']=x['Churn'].map({'No':0,'Yes':1})
    if x['churn_flag'].isna().any(): raise ValueError('Unexpected Churn labels')
    if x['TotalCharges'].isna().any(): raise ValueError('Unresolved TotalCharges missing values')
    return x
def save_clean(df):
    CLEAN.parent.mkdir(parents=True,exist_ok=True); df.to_csv(CLEAN,index=False); return CLEAN
