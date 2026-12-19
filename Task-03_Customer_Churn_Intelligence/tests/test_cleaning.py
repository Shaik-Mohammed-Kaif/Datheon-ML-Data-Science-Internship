import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'05_Python_Source'))
from data_cleaning import clean_dataset
def test_zero_tenure_blank_totalcharges():
    sample=pd.DataFrame({'customerID':['x'],'tenure':[0],'TotalCharges':[' '],'Churn':['No']})
    result=clean_dataset(sample)
    assert result.loc[0,'TotalCharges']==0
    assert result.loc[0,'churn_flag']==0
