import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'05_Python_Source'))
from data_loader import load_dataset
from data_cleaning import clean_dataset
from config import CLEAN
df=clean_dataset(load_dataset()); CLEAN.parent.mkdir(parents=True,exist_ok=True); df.to_csv(CLEAN,index=False)
print('Cleaned data saved:',CLEAN,df.shape)
