import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import DATA
from src.feature_engineering import NUM, CAT

def clean(df):
    """Type fixes only (nothing learned from data, so no leakage)."""
    missing = set(NUM+CAT) - set(df.columns)
    if missing: raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    df = df.copy()
    for c in NUM: df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CAT: df[c] = df[c].astype(str).str.strip()
    return df

def load(path=DATA):
    df = pd.read_csv(path)
    return clean(df.drop_duplicates("customerID")).reset_index(drop=True)

def preprocessor():
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])

def quality(df):
    q = df[NUM].quantile([.25,.75]); iqr = q.loc[.75]-q.loc[.25]
    out = ((df[NUM] < q.loc[.25]-1.5*iqr) | (df[NUM] > q.loc[.75]+1.5*iqr)).sum()
    return pd.DataFrame({"missing": df.isna().sum(), "iqr_outliers": out}).fillna(0).astype(int)
