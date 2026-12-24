import matplotlib; matplotlib.use("Agg")
import pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,
    roc_curve,confusion_matrix,classification_report,ConfusionMatrixDisplay)
from config import REPORTS

def evaluate(fitted, best, X, y):
    REPORTS.mkdir(exist_ok=True); rows, rocs = [], {}
    for name,f in fitted.items():
        p = f["model"].predict_proba(X)[:,1]; pred = (p>=f["threshold"]).astype(int)
        rows.append({"Model":name,"CV ROC-AUC":f["cv_auc"],"ROC-AUC":roc_auc_score(y,p),"Accuracy":accuracy_score(y,pred),
          "Precision":precision_score(y,pred),"Recall":recall_score(y,pred),"F1":f1_score(y,pred),"Threshold":f["threshold"]})
        fpr,tpr,_ = roc_curve(y,p); rocs[name] = (fpr.tolist(),tpr.tolist())
        if name==best: best_pred = pred
    table = pd.DataFrame(rows).sort_values("CV ROC-AUC",ascending=False).round(4)
    table.to_csv(REPORTS/"model_comparison.csv",index=False)
    (REPORTS/"classification_report.txt").write_text(f"{best} (held-out test set)\n\n"+classification_report(y,best_pred,target_names=["Stay","Churn"]))
    cm = confusion_matrix(y,best_pred)
    ConfusionMatrixDisplay(cm,display_labels=["Stay","Churn"]).plot(cmap="Blues"); plt.title(best); plt.savefig(REPORTS/"confusion_matrix.png",dpi=120); plt.close()
    table.set_index("Model").drop(columns="Threshold").plot.bar(figsize=(10,5),rot=10); plt.ylim(0,1); plt.legend(ncol=3); plt.tight_layout(); plt.savefig(REPORTS/"model_comparison.png"); plt.close()
    return dict(table=table.to_dict("records"), rocs=rocs, cm=cm.tolist())
