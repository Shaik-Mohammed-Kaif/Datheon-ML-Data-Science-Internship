import joblib,pandas as pd
from config import MODELS
def predict(payload,model_file):
    model=joblib.load(MODELS/model_file); prob=float(model.predict_proba(pd.DataFrame([payload]))[0,1])
    return {'probability':prob,'class':'Yes' if prob>=.5 else 'No','risk':'High' if prob>=.7 else 'Medium' if prob>=.4 else 'Low'}
