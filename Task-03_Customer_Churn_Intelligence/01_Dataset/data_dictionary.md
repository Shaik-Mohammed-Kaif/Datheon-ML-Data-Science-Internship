# Data dictionary
Original fields: customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn.
customerID is an identifier and must be excluded from model features. SeniorCitizen is a 0/1 indicator. tenure is months. MonthlyCharges is the monthly billed amount. TotalCharges is accumulated charges and may contain whitespace-only blanks. Churn is the Yes/No target.
