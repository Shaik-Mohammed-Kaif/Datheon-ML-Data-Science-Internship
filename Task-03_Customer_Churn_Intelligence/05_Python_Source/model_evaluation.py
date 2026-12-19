from sklearn.metrics import classification_report,confusion_matrix,roc_auc_score,average_precision_score
def evaluate(model,X,y,threshold=.5):
    p=model.predict_proba(X)[:,1]; pred=(p>=threshold).astype(int)
    return {'roc_auc':roc_auc_score(y,p),'pr_auc':average_precision_score(y,p),
      'confusion_matrix':confusion_matrix(y,pred).tolist(),'report':classification_report(y,pred,output_dict=True)}
