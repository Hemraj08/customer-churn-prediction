RULES = [
 ("Contract","Month-to-month","Offer a discounted one- or two-year contract"),
 ("PaymentMethod","Electronic check","Incentivise automatic bank or card payment"),
 ("TechSupport","No","Offer a tech support trial"),
 ("OnlineSecurity","No","Bundle online security"),
 ("InternetService","Fiber optic","Check fibre service quality and price fit")]

def recommend(row, risk):
    if risk=="Low": return "Maintain service; consider loyalty rewards"
    tips = [t for c,v,t in RULES if row[c]==v]
    if row["tenure"]<=12: tips.insert(0,"Schedule an onboarding check-in")
    return "; ".join(tips[:3]) or "Contact the customer to understand concerns"
