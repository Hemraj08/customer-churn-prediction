import pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from src.data_preprocessing import load
from src.feature_engineering import NUM, CAT, tenure_band
from src.prediction import load_bundle, predict, explain

st.set_page_config(page_title="Churn Intelligence", layout="wide")
st.markdown("<style>[data-testid=stMetric]{border-left:4px solid #0F766E;padding:8px 14px}</style>", unsafe_allow_html=True)
px.defaults.color_discrete_sequence = ["#0F766E","#C2410C","#64748B","#1D4ED8"]
COL = {"color":"Churn","color_discrete_map":{"No":"#0F766E","Yes":"#C2410C"}}

@st.cache_resource
def resources():
    b = load_bundle(); return b, predict(load(), b)
try: b, df = resources()
except Exception as e: st.error(f"Could not start: {e}"); st.stop()

def show(fig): st.plotly_chart(fig, width="stretch")
def rate(col):
    r = df.groupby(col).Churn.apply(lambda s:s.eq("Yes").mean()).reset_index(name="Churn rate")
    f = px.bar(r,x=col,y="Churn rate",title=f"Churn rate by {col}"); f.update_yaxes(tickformat=".0%"); return f

def executive():
    st.title("Executive dashboard"); lost = df.Churn.eq("Yes").sum(); n = len(df)
    vals = [("Total customers",f"{n:,}"),("Churned",f"{lost:,}"),("Retained",f"{n-lost:,}"),("Churn rate",f"{lost/n:.1%}"),("Retention",f"{1-lost/n:.1%}"),("Avg monthly charge",f"{df.MonthlyCharges.mean():.2f}")]
    for i in range(0,6,3):
        for c,(k,v) in zip(st.columns(3),vals[i:i+3]): c.metric(k,v)
    a,c = st.columns(2)
    with a: show(px.pie(df,names="Churn",hole=.6,title="Churn distribution",**COL))
    with c: show(rate("Contract"))

def analytics():
    st.title("Customer analytics")
    pick = st.multiselect("Contract",sorted(df.Contract.unique()),default=sorted(df.Contract.unique()))
    d = df[df.Contract.isin(pick)]
    if d.empty: st.info("Select at least one contract type."); return
    tabs = st.tabs(["Demographics","Contract","Payment","Tenure and charges","Services"])
    for tab,cols in zip(tabs,[["gender","SeniorCitizen","Partner","Dependents"],["Contract"],["PaymentMethod","PaperlessBilling"],["tenure","MonthlyCharges"],["InternetService","TechSupport"]]):
        with tab:
            for c in cols: show(px.histogram(d,x=c,barmode="group",title=f"Churn by {c}",**COL))

def single():
    st.title("Churn prediction"); vals = {}; grid = st.columns(3)
    for i,c in enumerate(NUM+CAT):
        with grid[i%3]:
            if c in NUM: vals[c] = st.number_input(c,0.0,float(df[c].max()*2),float(b["typical"][c]))
            else:
                opts = sorted(df[c].unique()); vals[c] = st.selectbox(c,opts,index=opts.index(b["typical"][c]))
    st.caption("Keep service fields consistent, for example no internet means internet add-ons read “No internet service”.")
    if st.button("Predict churn",type="primary"):
        row = pd.DataFrame([vals]); r = predict(row,b).iloc[0]
        for c,(k,v) in zip(st.columns(3),[("Churn probability",f"{r.churn_probability:.1%}"),("Predicted to churn",r.predicted_churn),("Risk",r.risk)]): c.metric(k,v)
        st.success(r.recommendation)
        e = explain(row,b)[::-1]
        show(px.bar(x=e.values,y=e.index,orientation="h",title="What moves this prediction (vs a typical value)",labels={"x":"Probability change","y":""}))

def batch():
    st.title("Batch prediction")
    st.write("Upload a CSV with these columns: "+", ".join(NUM+CAT))
    f = st.file_uploader("Customer CSV",type="csv")
    if f:
        try: out = predict(pd.read_csv(f),b)
        except Exception as e: st.error(f"Could not score this file. {e}"); return
        st.dataframe(out,hide_index=True)
        st.download_button("Download results",out.to_csv(index=False),"churn_predictions.csv","text/csv")

def performance():
    st.title("Model performance"); t = pd.DataFrame(b["table"])
    st.write(f"**{b['name']}** was selected for the highest cross-validated ROC-AUC. Metrics other than CV come from the untouched 20% test set.")
    st.dataframe(t,hide_index=True)
    show(px.bar(t.melt("Model",["ROC-AUC","Accuracy","Precision","Recall","F1"]),x="variable",y="value",color="Model",barmode="group"))
    a,c = st.columns(2)
    with a:
        f = go.Figure([go.Scatter(x=x,y=y,name=n) for n,(x,y) in b["rocs"].items()]); f.update_layout(title="ROC curves",xaxis_title="False positive rate",yaxis_title="True positive rate"); show(f)
    with c: show(px.imshow(b["cm"],text_auto=True,x=["Stay","Churn"],y=["Stay","Churn"],labels={"x":"Predicted","y":"Actual"},title="Confusion matrix",color_continuous_scale="Teal"))

def business():
    st.title("Business recommendations")
    st.caption("Scores cover the historical dataset, mostly seen in training. Use them to illustrate, not to measure accuracy.")
    risk = df[(df.risk=="High")&(df.Churn=="No")].sort_values("churn_probability",ascending=False)
    a,c = st.columns(2); a.metric("High-risk current customers",len(risk)); c.metric("Their monthly revenue",f"{risk.MonthlyCharges.sum():,.0f}")
    st.dataframe(risk[["customerID","churn_probability","tenure","Contract","MonthlyCharges","recommendation"]],hide_index=True)
    st.download_button("Download high-risk list",risk.to_csv(index=False),"high_risk.csv","text/csv")
    low = df[df.risk=="Low"]; st.write(f"{len(low):,} customers are low risk.")
    imp = pd.Series(b["importance"]).head(8)[::-1]
    show(px.bar(x=imp.values,y=imp.index,orientation="h",title="Important churn factors",labels={"x":"ROC-AUC drop when shuffled","y":""}))
    show(px.histogram(df,x="segment",title="Customer segments"))
    a,c = st.columns(2)
    with a: show(rate("PaymentMethod"))
    with c: show(rate("InternetService"))
    st.markdown("- Focus first on high-risk customers with high monthly charges.\n- Test contract and onboarding offers against a control group before rolling out.")

pages = [(executive,"Executive dashboard"),(analytics,"Customer analytics"),(single,"Churn prediction"),(batch,"Batch prediction"),(performance,"Model performance"),(business,"Recommendations")]
st.navigation([st.Page(f,title=t,url_path=f.__name__) for f,t in pages]).run()
