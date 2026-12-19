def kpis(df):
    n=len(df); c=int(df.churn_flag.sum())
    return {'customers':n,'churned':c,'retained':n-c,'churn_rate':c/n,'retention_rate':1-c/n,
      'avg_monthly_charges':df.MonthlyCharges.mean(),'avg_tenure':df.tenure.mean(),
      'churned_monthly_charge_exposure':df.loc[df.churn_flag.eq(1),'MonthlyCharges'].sum()}
def segment_summary(df,col):
    return (df.groupby(col,dropna=False).agg(customers=('customerID','nunique'),churned=('churn_flag','sum'),
      avg_monthly_charges=('MonthlyCharges','mean'),avg_tenure=('tenure','mean'))
      .assign(churn_rate=lambda x:x.churned/x.customers).sort_values('churn_rate',ascending=False).reset_index())
