import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from config import REPORTS
from src.data_preprocessing import load, quality
from src.feature_engineering import tenure_band

def run():
    df = load(); y = df.Churn.eq("Yes").astype(int); out = REPORTS/"eda"; out.mkdir(parents=True, exist_ok=True)
    notes = ["# EDA observations", "These are associations, not proof of cause."]
    def save(name, note):
        plt.tight_layout(); plt.savefig(out/f"{name}.png", dpi=110); plt.close()
        notes.append(f"\n## {name}\n![{name}]({name}.png)\n\n{note}")
    n = df.Churn.value_counts()
    sns.barplot(x=n.index, y=n.values); save("churn_distribution", f"{n['Yes']} churned and {n['No']} stayed, so classes are imbalanced.")
    plt.pie(n, labels=n.index, autopct="%.1f%%"); save("churn_percentage", f"Churn is {y.mean():.1%}; retention is {1-y.mean():.1%}.")
    groups = {"gender":df.gender,"contract":df.Contract,"payment":df.PaymentMethod,"internet":df.InternetService,
      "tenure":tenure_band(df.tenure),"monthly_charges":(df.MonthlyCharges//20*20).astype(int),"retention_by_services":df[["OnlineSecurity","TechSupport"]].eq("Yes").sum(axis=1)}
    for name, g in groups.items():
        r = y.groupby(g).mean(); v = 1-r if name.startswith("retention") else r
        plt.figure(figsize=(8,4)); sns.barplot(x=v.index.astype(str), y=v.values); plt.xticks(rotation=15)
        plt.ylabel("retention rate" if name.startswith("retention") else "churn rate")
        save(name, f"Churn is highest for **{r.idxmax()}** ({r.max():.1%}) and lowest for **{r.idxmin()}** ({r.min():.1%}).")
    corr = df[["tenure","MonthlyCharges","TotalCharges"]].assign(Churn=y).corr()
    sns.heatmap(corr, annot=True, cmap="vlag", center=0); save("correlation", f"Tenure vs churn: {corr.loc['tenure','Churn']:.2f}; monthly charges vs churn: {corr.loc['MonthlyCharges','Churn']:.2f}.")
    notes.append("\n## Data quality\n```\n"+quality(df).query("missing>0 or iqr_outliers>0").to_string()+"\n```\nNo rows with issues are dropped; missing values are median-imputed inside the pipeline.")
    (out/"observations.md").write_text("\n".join(notes))

if __name__ == "__main__": run()
