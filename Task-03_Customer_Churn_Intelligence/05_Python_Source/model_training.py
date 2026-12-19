import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joblib,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score,f1_score
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from data_loader import load_dataset
from data_cleaning import clean_dataset
from preprocessing import build_preprocessor,DROP
from config import MODELS
def run():
    d=clean_dataset(load_dataset()); X=d.drop(columns=DROP); y=d.churn_flag.astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    pos=int(ytr.sum()); neg=len(ytr)-pos
    specs={
      'logistic_regression_class_weight':(LogisticRegression(max_iter=2000,class_weight='balanced'),False),
      'decision_tree_class_weight':(DecisionTreeClassifier(max_depth=5,class_weight='balanced',random_state=42),False),
      'random_forest_class_weight':(RandomForestClassifier(n_estimators=250,class_weight='balanced',n_jobs=-1,random_state=42),False),
      'random_forest_smote':(RandomForestClassifier(n_estimators=250,n_jobs=-1,random_state=42),True),
      'xgboost_class_weight':(XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.05,scale_pos_weight=neg/pos,eval_metric='logloss',random_state=42),False),
      'xgboost_smote':(XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.05,eval_metric='logloss',random_state=42),True)}
    MODELS.mkdir(exist_ok=True,parents=True); rows=[]
    for name,(est,smote) in specs.items():
        steps=[('prep',build_preprocessor(Xtr))]
        if smote: steps.append(('smote',SMOTE(random_state=42)))
        steps.append(('model',est)); pipe=Pipeline(steps); pipe.fit(Xtr,ytr)
        prob=pipe.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
        rows.append({'model':name,'roc_auc':roc_auc_score(yte,prob),'pr_auc':average_precision_score(yte,prob),
          'precision':precision_score(yte,pred),'recall':recall_score(yte,pred),'f1':f1_score(yte,pred)})
        joblib.dump(pipe,MODELS/f'{name}.joblib')
    result=pd.DataFrame(rows).sort_values('roc_auc',ascending=False); result.to_csv(MODELS/'model_comparison.csv',index=False); return result
if __name__=='__main__': print(run().to_string(index=False))
