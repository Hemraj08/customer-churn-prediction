import joblib, numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve
from config import MODEL, SEED
from src.data_preprocessing import load, preprocessor
from src.feature_engineering import NUM, CAT
from src.model_evaluation import evaluate

def candidates():
    c = {"Logistic Regression": (LogisticRegression(max_iter=3000), {"C":[.03,.1,.3,1,3,10]}),
     "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth":[3,4,5,7],"min_samples_leaf":[10,30,60]}),
     "Random Forest": (RandomForestClassifier(random_state=SEED), {"n_estimators":[200,400],"max_depth":[6,10,None],"min_samples_leaf":[3,10,20]}),
     "Gradient Boosting": (GradientBoostingClassifier(random_state=SEED), {"n_estimators":[100,200],"learning_rate":[.03,.05,.1],"max_depth":[2,3]})}
    try:
        from xgboost import XGBClassifier
        c["XGBoost"] = (XGBClassifier(random_state=SEED, n_jobs=1), {"n_estimators":[100,200,300],"learning_rate":[.02,.05,.1],"max_depth":[2,3,4],"subsample":[.8,1]})
    except Exception as e: print("XGBoost skipped:", e)
    return c

def train():
    df = load(); X, y = df[NUM+CAT], df.Churn.map({"No":0,"Yes":1})
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED); fitted = {}
    for name,(model,grid) in candidates().items():
        pipe = Pipeline([("prep",preprocessor()),("select",SelectPercentile(f_classif)),("model",model)])
        grid = {f"model__{k}":v for k,v in grid.items()} | {"select__percentile":[60,80,100]}
        s = RandomizedSearchCV(pipe,grid,n_iter=12,scoring="roc_auc",cv=cv,random_state=SEED,n_jobs=-1).fit(Xtr,ytr)
        # Imbalance: pick the F1-best threshold from out-of-fold training predictions.
        p = cross_val_predict(s.best_estimator_,Xtr,ytr,cv=cv,method="predict_proba")[:,1]
        pr,rc,th = precision_recall_curve(ytr,p)
        t = float(th[np.argmax(2*pr[:-1]*rc[:-1]/(pr[:-1]+rc[:-1]+1e-12))])
        fitted[name] = dict(model=s.best_estimator_, threshold=t, cv_auc=s.best_score_, params=s.best_params_)
        print(f"{name}: CV AUC {s.best_score_:.4f}")
    best = max(fitted, key=lambda k: fitted[k]["cv_auc"])   # test set is not used to choose
    b = fitted[best]
    imp = permutation_importance(b["model"],Xte,yte,scoring="roc_auc",n_repeats=8,random_state=SEED)
    importance = dict(sorted(zip(X.columns,imp.importances_mean.tolist()),key=lambda kv:-kv[1]))
    typical = {c: (float(Xtr[c].median()) if c in NUM else Xtr[c].mode()[0]) for c in X.columns}
    results = evaluate(fitted,best,Xte,yte)
    MODEL.parent.mkdir(exist_ok=True)
    for n,f in fitted.items(): joblib.dump(f["model"], MODEL.parent/f"{n.lower().replace(' ','_')}.joblib", compress=3)
    joblib.dump(dict(model=b["model"],name=best,threshold=b["threshold"],typical=typical,importance=importance,**results),MODEL,compress=3)
    print("Best:",best)

if __name__ == "__main__": train()
