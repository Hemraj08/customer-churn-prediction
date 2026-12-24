import pandas as pd
NUM = ["tenure","MonthlyCharges","TotalCharges"]
CAT = ["gender","SeniorCitizen","Partner","Dependents","PhoneService","MultipleLines",
 "InternetService","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport",
 "StreamingTV","StreamingMovies","Contract","PaperlessBilling","PaymentMethod"]

def tenure_band(s):
    return pd.cut(s, [-1,12,24,48,1000], labels=["0-12 m","13-24 m","25-48 m","49+ m"]).astype(str)
