from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
DROP=['customerID','Churn','churn_flag']
def build_preprocessor(X):
    nums=X.select_dtypes(include='number').columns.tolist()
    cats=X.select_dtypes(exclude='number').columns.tolist()
    return ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),
      ('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore'))]),cats)])
