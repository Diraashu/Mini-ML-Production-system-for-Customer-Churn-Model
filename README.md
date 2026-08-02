Business Problem
Telecommunication companies experience significant revenue loss due to customer churn. Since acquiring a new customer cost substantially more than retaining an existing one, proactively identifying customers who are likely to leave enables targeted retention campaigns and improves customer lifetime value.
Machine Learning Objective
Develop a production-ready binary classification model that predicts the probability of customer churn using customer demographic, account, and service usage information.
Prediction
The model predicts the probability that a customer will churn in the near future.
Consumers of Prediction
•	Customer Retention Team 
•	CRM Dashboard 
•	Customer Service Agents 
•	Marketing Team 
Business Actions
•	Prioritize high-risk customers 
•	Offer discounts 
•	Upgrade plans 
•	Improve customer experience
Evaluation Metrics
Primary Metric
•	ROC-AUC- Measures how well the model ranks customers from low to high churn risk. This matters because the retention team has limited budget and will act on the top-N riskiest customers, so ranking quality matters more than raw correctness.
Secondary metric: 
Accuracy — an easy-to-communicate sanity check. However, only ~27% of customers in this dataset churn, so accuracy alone is misleading: a useless model that predicts "no one churns" would still score ~73% accuracy. This class imbalance is why ROC-AUC is primary.

## Feature Design

| Feature | Type | Offline or Online? | Why |
|---|---|---|---|
| tenure_bucket | binning | Online | derived instantly from tenure in the request |
| num_services | aggregation | Online | counted from service fields in the request |
| avg_monthly_spend | ratio | Offline | needs TotalCharges from billing history, so it is batch-computed nightly into a feature table and looked up at serving time |
| is_new_customer | flag | Online | simple threshold on tenure |
| auto_payment | flag | Online | derived from payment method in the request |
| spend_per_service | ratio | Online | ratio of request fields |

### Avoiding training-serving skew

Both the training pipeline and the serving API call the same `clean()` and
`build_features()` functions from `src/ml/`, so features are computed by one
shared code path and never re-implemented. Remaining transformations
(one-hot encoding, scaling) live inside the saved sklearn pipeline, so they
travel with the model artifact.

## Serving & Inference Pattern

We use a hybrid pattern. A nightly batch job could score all customers for
the retention team's weekly call list (no human waiting, so latency is not
critical). But customer service agents need a risk score during a live call,
so the model is also exposed as an online FastAPI service. The API returns a
prediction and model_version in ~X ms avg / ~Y ms p95 (200-request test),
well within the sub-second budget for an agent-facing tool. The model loads
once at startup, and requests reuse the in-memory pipeline.

## Monitoring Plan

| Layer | Metrics | Alert example | Who sees it |
|---|---|---|---|
| Infra | API latency (avg, p95), error rate, uptime | p95 > 500ms for 5 min, or error rate > 1% | ML/platform engineer |
| Data / features | daily row count, missing values, mean/std shift vs training stats, new categories | ingested rows < 50% of daily average; feature mean shifts > 3 std errors | Data engineer |
| Model / business | prediction rate (share flagged as churners), AUC on delayed labels, retention-offer acceptance | churn-flag rate doubles day-over-day; AUC on feedback < 0.78 | ML engineer + retention manager |

Dashboards: an engineering dashboard (infra + data layers) and a business
dashboard (churn-flag rate, campaign outcomes). Alerts go to the on-call
engineer; business-metric alerts also go to the retention manager, since a
sudden spike in flagged customers may mean a real problem OR a data bug.

## Retraining Strategy

Retraining reuses the existing pipeline end-to-end:
ingest new data -> drift check -> retrain challenger -> champion-vs-challenger
comparison -> promote only if the guardrail passes. Three trigger signals:

````
# Trigger 1: schedule (baseline hygiene)
if days_since_last_training >= 30:
    trigger_retraining("scheduled")

# Trigger 2: data drift (leading indicator)
if drift_report.status == "ALERT" for 2 consecutive daily checks:
    notify_ml_engineer()          # rule out a data bug first!
    if confirmed_real_shift:
        trigger_retraining("drift")

# Trigger 3: performance drop (lagging but definitive)
# labels arrive ~30 days later; compute AUC on labeled feedback
if rolling_auc_on_feedback < 0.78:      # 0.08 below offline baseline
    trigger_retraining("performance")
````

Every retrained model is a challenger: it must beat the current champion
under the promotion rule (AUC >= 0.80 and within 0.01 of champion) before
models/model_current.joblib is replaced. A bad retrain cannot reach users.

## Incident Scenario: upstream price change shifts the data

**What happens:** The company raises prices 30%. MonthlyCharges in incoming
data no longer matches the training distribution.

**Detection:** The nightly drift check fires
(`DRIFT: MonthlyCharges mean moved 64.8 -> 83.2, z=24.0` — reproduced in
artifacts/demo/). Within days, the business dashboard also shows the
churn-flag rate rising, since the model maps higher charges to higher risk.

**Response:**
1. On-call engineer checks the ingestion log and raw files: is it a data bug
   (e.g. currency in cents) or a real-world change? Here: real price change.
2. Short term: retention manager is warned that churn scores are inflated
   and should not drive automatic offers until recalibrated.
3. Retraining is triggered once enough post-change data is ingested; the
   challenger is promoted only after passing the guardrail.
4. Post-incident: add a schema/range validation on MonthlyCharges at
   ingestion so unit-change bugs are caught before reaching the model.
````
## Architecture

![Architecture](docs/architecture MLME.png)
