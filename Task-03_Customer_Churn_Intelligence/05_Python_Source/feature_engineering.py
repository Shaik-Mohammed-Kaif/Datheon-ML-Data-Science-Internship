import pandas as pd
def add_features(df):
    x=df.copy()
    cols=['PhoneService','MultipleLines','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
    x['service_count']=x[cols].eq('Yes').sum(axis=1)
    x['tenure_band']=pd.cut(x.tenure,[-1,6,12,24,48,72],labels=['0-6','7-12','13-24','25-48','49-72'])
    return x
