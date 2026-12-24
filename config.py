from pathlib import Path
ROOT = Path(__file__).parent
DATA = ROOT/"data/customer_churn.csv"
MODEL = ROOT/"models/best_model.joblib"
REPORTS = ROOT/"reports"
SEED = 42
HIGH, MEDIUM = 0.60, 0.30
