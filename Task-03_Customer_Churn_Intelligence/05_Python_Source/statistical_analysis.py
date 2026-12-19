import numpy as np, pandas as pd
from scipy.stats import ttest_ind,mannwhitneyu,chi2_contingency
from statsmodels.stats.multitest import multipletests
def tenure_tests(df):
    a=df.loc[df.Churn.eq('Yes'),'tenure']; b=df.loc[df.Churn.eq('No'),'tenure']
    t=ttest_ind(a,b,equal_var=False); m=mannwhitneyu(a,b,alternative='two-sided')
    pooled=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    return {'welch_p':t.pvalue,'mann_whitney_p':m.pvalue,'cohens_d':(a.mean()-b.mean())/pooled}
def categorical_tests(df,cols):
    rows=[]
    for col in cols:
        tab=pd.crosstab(df[col],df.Churn); chi,p,dof,_=chi2_contingency(tab)
        den=tab.to_numpy().sum()*min(tab.shape[0]-1,tab.shape[1]-1)
        rows.append({'feature':col,'chi2':chi,'p_value':p,'cramers_v':np.sqrt(chi/den) if den else np.nan})
    out=pd.DataFrame(rows); out['p_adjusted_BH']=multipletests(out.p_value,method='fdr_bh')[1]; return out
