import joblib, pandas as pd
from config import MODEL, HIGH, MEDIUM
from src.data_preprocessing import clean
from src.feature_engineering import NUM, CAT, tenure_band
from src.recommendations import recommend

def load_bundle():
    if not MODEL.exists(): raise FileNotFoundError("Run: python -m src.model_training")
    return joblib.load(MODEL)

def predict(df, b):
    if df.empty: raise ValueError("The file has no rows.")
    X = clean(df)[NUM+CAT]; p = b["model"].predict_proba(X)[:,1]
    out = df.copy()
    out["churn_probability"] = p.round(4)
    out["predicted_churn"] = ["Yes" if v>=b["threshold"] else "No" for v in p]
    out["risk"] = ["High" if v>=HIGH else "Medium" if v>=MEDIUM else "Low" for v in p]
    out["segment"] = tenure_band(X.tenure) + " / " + out.risk + " risk"
    out["recommendation"] = [recommend(r,k) for (_,r),k in zip(X.iterrows(),out.risk)]
    return out

def explain(row, b):
    """Change in probability versus swapping each value for a typical one."""
    X = clean(row)[NUM+CAT]; base = b["model"].predict_proba(X)[0,1]; eff = {}
    for c in X.columns:
        alt = X.copy(); alt[c] = b["typical"][c]
        eff[f"{c} = {X[c].iloc[0]}"] = base - b["model"].predict_proba(alt)[0,1]
    s = pd.Series(eff); return s[s.abs().sort_values(ascending=False).index[:6]]
