# Customer Churn Prediction System

## Introduction and problem
Telecom firms lose revenue when customers leave. This project predicts who is likely to churn and suggests retention actions.

**Objectives:** analyse churn, compare classifiers, score single and batch customers, explain predictions.

## Technologies
Python, Pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Plotly, Streamlit, Joblib.

## Dataset
IBM Telco Customer Churn sample dataset: 7,043 customers, 21 columns, 26.5% churn. Published by IBM as sample data (mirrored on Kaggle as `blastchar/telco-customer-churn`). It describes a fictional telecom company, so results are not real-world business evidence.

## Architecture and methodology
CSV → type cleaning → EDA → pipeline (median imputation, scaling, one-hot encoding, ANOVA feature selection, model) → saved bundle → Streamlit app.

- Stratified 80/20 split, 5-fold CV, randomized search (ROC-AUC).
- Customer ID is excluded. All learned preprocessing is fitted inside each fold.
- Imbalance is handled by choosing an F1-best decision threshold from out-of-fold training predictions.
- Risk bands: High ≥ 60%, Medium 30–60%, Low < 30% (editable in `config.py`). These are separate from the churn threshold.
- Explanations show the probability change when one value is replaced by a typical one. They are not causal.

## Algorithms and evaluation
Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost. See `reports/`.

Gradient Boosting was selected by CV ROC-AUC (0.8499). Held-out test: ROC-AUC 0.846, accuracy 77.5%, precision 55.8%, recall 73.3%, F1 0.633. Its lead over XGBoost, Random Forest and Logistic Regression is very small and should not be read as clearly better. Shallow boosted trees can capture nonlinear effects and interactions, which is a plausible reason for the slight edge. Tenure and contract type are by far the strongest factors.

## Run on Windows 11
Install Python 3.12 (tick "Add to PATH"), extract the ZIP, then in PowerShell:

    cd customer_churn_prediction
    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m streamlit run app.py

To rebuild: `.venv\Scripts\python -m src.eda` and `.venv\Scripts\python -m src.model_training`.
To test: `.venv\Scripts\python -m pytest`.

## GitHub and Streamlit Community Cloud
1. Create an empty GitHub repository.
2. Run `git init`, `git add .`, `git commit -m "Churn system"`, `git branch -M main`, `git remote add origin <repo-url>`, `git push -u origin main`.
3. At share.streamlit.io choose Create app, select the repository, branch `main`, file `app.py`.
4. In Advanced settings choose Python 3.12, then deploy. No secrets are needed.

Model files are Joblib pickles: keep the pinned versions, and load only files you trust.

## Screenshots
Add your own captures to `assets/dashboard_images/`.

## Future enhancements
Probability calibration checks, cost-based thresholds, SHAP explanations, drift monitoring.
