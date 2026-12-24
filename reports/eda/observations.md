# EDA observations
These are associations, not proof of cause.

## churn_distribution
![churn_distribution](churn_distribution.png)

1869 churned and 5174 stayed, so classes are imbalanced.

## churn_percentage
![churn_percentage](churn_percentage.png)

Churn is 26.5%; retention is 73.5%.

## gender
![gender](gender.png)

Churn is highest for **Female** (26.9%) and lowest for **Male** (26.2%).

## contract
![contract](contract.png)

Churn is highest for **Month-to-month** (42.7%) and lowest for **Two year** (2.8%).

## payment
![payment](payment.png)

Churn is highest for **Electronic check** (45.3%) and lowest for **Credit card (automatic)** (15.2%).

## internet
![internet](internet.png)

Churn is highest for **Fiber optic** (41.9%) and lowest for **No** (7.4%).

## tenure
![tenure](tenure.png)

Churn is highest for **0-12 m** (47.4%) and lowest for **49+ m** (9.5%).

## monthly_charges
![monthly_charges](monthly_charges.png)

Churn is highest for **80** (36.9%) and lowest for **0** (9.0%).

## retention_by_services
![retention_by_services](retention_by_services.png)

Churn is highest for **0** (33.4%) and lowest for **2** (9.0%).

## correlation
![correlation](correlation.png)

Tenure vs churn: -0.35; monthly charges vs churn: 0.19.

## Data quality
```
              missing  iqr_outliers
TotalCharges       11             0
```
No rows with issues are dropped; missing values are median-imputed inside the pipeline.