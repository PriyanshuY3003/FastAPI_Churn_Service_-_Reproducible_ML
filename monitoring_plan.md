# Monitoring Plan & Responsible Use
## Churn Scoring API — Post-Deployment

---

## Overview

This document describes what must be tracked after the Churn Scoring API is deployed
to the internal CRM team. It covers five monitoring dimensions and closes with explicit
guidance on responsible use of the API output.

---

## 1. Data Drift Monitoring

**Goal:** Detect when the distribution of incoming feature values diverges from the
training baseline, which would erode model reliability without any visible error.

**What to track**

| Feature | Why it can drift |
|---|---|
| `recency_days` | Seasonal promotions change purchase cadence |
| `monetary` | Price changes or category mix shifts affect spend |
| `ticket_count` | Support volume spikes after product or logistics issues |
| `return_rate` | Quality changes or policy updates drive returns up/down |
| `recent_sessions` | App redesigns or notification changes alter engagement |

**How to track it**

Log every `/predict` and `/batch_predict` request payload to a append-only data
store (database table or cloud object storage). On a weekly schedule, compute the
Population Stability Index (PSI) for each numeric feature against the training
distribution baseline saved at training time.

**Alert thresholds**

- PSI > 0.10 for any feature → investigate within 48 hours
- PSI > 0.20 for any feature → treat as model reliability risk; escalate to DS team
- Mean `recency_days` shifts by more than 20 % week-over-week → alert immediately

**Recommended tools:** `evidently` library, `great_expectations`, or custom pandas
scripts with weekly cron job.

---

## 2. Prediction Distribution Monitoring

**Goal:** Confirm the model is still producing a sensible spread of churn-probability
scores and risk levels over time. A collapsed distribution (everyone "high" or everyone
"low") indicates a data pipeline or model issue.

**What to track**

- Daily distribution of `churn_probability` (histogram)
- Daily counts of `risk_level` buckets: `low`, `medium`, `high`
- 7-day rolling average churn probability

**Alert thresholds**

| Condition | Action |
|---|---|
| `high` risk predictions exceed 35 % of daily volume | Check data pipeline for stale or corrupted features |
| `high` risk predictions fall below 3 % of daily volume | Model may have stopped discriminating; review features |
| Mean `churn_probability` shifts by > 15 pp vs prior 4-week average | Trigger immediate investigation |

**Dashboard:** A weekly bar chart showing the `risk_level` distribution over rolling
4-week windows should be reviewed by the data science team every Monday.

---

## 3. Business Outcome Tracking

**Goal:** Verify that the model's predictions translate to real-world churn behaviour
by comparing predictions to ground-truth outcomes once the 60-day window closes.

**How to track it**

1. Store each prediction with `customer_id`, `churn_probability`, `predicted_class`,
   and `prediction_date`.
2. 60 days after each prediction batch, join records to actual order data to derive
   the ground-truth `churn_next_60d` label.
3. Recompute classification metrics on this labelled set.

**Metrics to recompute monthly**

| Metric | Production target | Retraining trigger |
|---|---|---|
| ROC-AUC | ≥ 0.75 | Drops below 0.70 |
| F1-Score (churn class) | ≥ 0.70 | Drops below 0.65 |
| False Negative Rate | ≤ 25 % | Exceeds 30 % |
| Precision (churn class) | ≥ 0.70 | Drops below 0.65 |

**Why False Negative Rate matters:** Missing a customer who will churn (false negative)
is more costly than incorrectly flagging a loyal customer. The threshold (0.45) was
deliberately set below 0.50 in Part 3 to prioritise recall.

---

## 4. API Error Monitoring

**Goal:** Detect API health issues before they affect the CRM team's operations.

**What to track**

| Error type | Log level | Meaning |
|---|---|---|
| HTTP 422 | WARNING | Invalid input from CRM pipeline — field missing or out-of-range |
| HTTP 503 | CRITICAL | Model not loaded — restart required |
| HTTP 500 | ERROR | Unexpected server error |
| Latency > 500 ms (single predict) | WARNING | Infrastructure bottleneck |

**Alert thresholds**

- 5XX error rate exceeds 0.5 % of requests in any 5-minute window → page on-call engineer
- 422 error rate exceeds 5 % of requests → check CRM data pipeline feeding the API
- API latency p95 exceeds 1 second → investigate infrastructure

**How to track it**

The application already logs every request method, path, status code, and latency
(see `log_requests` middleware in `app/main.py`). Pipe these structured logs to a
monitoring platform.

**Recommended tools:** Grafana + Prometheus for self-hosted; AWS CloudWatch or
Google Cloud Monitoring for managed deployments.

---

## 5. Retraining Triggers

Retrain the churn model when **any** of the following conditions is met:

| Trigger | Threshold |
|---|---|
| ROC-AUC on monthly ground-truth evaluation | Falls below 0.70 |
| PSI for 2 or more features simultaneously | Both exceed 0.20 |
| Actual churn rate (from ground truth) | Changes by > 10 percentage points vs training base rate (47 %) |
| Major business event | New product category launched, pricing overhaul, significant campaign, or logistics disruption |
| Scheduled retraining | Every 3 months regardless of performance |

**Retraining process**

1. Collect all new orders and support tickets since the last snapshot date.
2. Re-run `train_model.py` with the extended dataset.
3. Evaluate new model on a held-out recent window before promoting to production.
4. Update `model.pkl` and restart the API.
5. Archive the previous model artefact with its metrics for rollback capability.

---

## 6. Responsible Use Guidelines

### The retention team SHOULD ✅

- Use `churn_probability` to **prioritise** the order in which customers are contacted
- Read the `risk_explanation` field to **personalise** outreach messaging
  (e.g., a customer flagged for "no recent web/app activity" might respond better to
  an app re-engagement notification than a discount email)
- Apply human judgement for borderline cases with `churn_probability` between 0.40
  and 0.55 — check the customer's account history before deciding on an intervention
- Review predictions that conflict with known customer context
  (e.g., model shows high risk but customer recently contacted support to place a
  large order — CRM note overrides the model)
- Document which intervention was applied to each high-risk customer so that
  business outcomes can be linked back to predictions

### The retention team SHOULD NOT ❌

- Automatically send discounts to every customer with `predicted_class = 1` without
  human review — this wastes budget and can devalue the brand
- Use the score to **deny** any service, benefit, or promotion to a customer
- Share `churn_probability` scores externally or with teams outside CRM and Data Science
- Apply the model to customers with fewer than 2 lifetime orders — the model has
  insufficient history to be reliable for new customers
- Treat the score as a guarantee — it is a probability, not a certainty; the model
  has a ~23 % false negative rate (churners it misses) and a ~24 % false positive
  rate (loyal customers flagged incorrectly) at the 0.45 threshold
- Use the API output during atypical business periods (major sale events, supply
  disruptions, app outages) without flagging predictions as potentially unreliable
- Use an older cached prediction; always request a fresh score before an outreach
  decision if more than 7 days have elapsed since the last prediction

### Escalation process

If a customer has `churn_probability ≥ 0.85` **AND** lifetime monetary value > ₹10,000:

- Flag the account for personal outreach from a senior CX agent (not an automated email)
- Do not send a generic discount — first investigate the reason via support history
  and order patterns
- Log the escalation outcome for model feedback
