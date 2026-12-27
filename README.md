# Customer Churn Predictor API

**Not a churn-probability toy — a decision-support system for retention teams.**

Predicts which telecom customers are about to churn, explains *why* in plain English, quantifies the ROI of specific retention interventions before anyone picks up the phone, and scores up to 100 customers in a single vectorized API call.

Live Swagger Docs: [https://customer-churn-predictor-hju5.onrender.com/docs](https://customer-churn-predictor-hju5.onrender.com/docs)

Built by **Om Sanjaysingh Bais**

---

## The Business Problem

Subscription businesses lose recurring revenue quietly. A customer rarely announces they are about to leave — they gradually drop usage, run into call-quality friction, or call retention once before canceling. By the time churn shows up in a monthly report, the revenue is already gone.

Most churn projects stop at a raw probability score. A retention agent doesn't just need "77.8% churn probability" — they need to know **who to prioritize by expected revenue at risk, why they are leaving, and whether a specific offer (like a handset upgrade) will actually move the needle before spending retention budget.**

This API answers all three.

---

## Why This Isn't "Just Another Churn Predictor"

Most portfolio churn projects stop at a 7K-row notebook with SMOTE, default `0.50` thresholds, and a confusion matrix. This project upgrades to the **51,047-row Cell2Cell** behavioral telecom dataset and ships as a production-tested, calibrated FastAPI service:

| Typical churn project | This project |
|---|---|
| Notebook only | Deployed FastAPI REST service on Render |
| "77.8% probability" | "77.8% probability (`HIGH`), driven by `PercChangeMinutes` + `MonthlyMinutes` + `RetentionCalls`, `$397/year` at risk, offer handset upgrade/credit within 48h" |
| Black-box prediction | Exact `TreeExplainer` SHAP attributions per customer |
| No plain-English layer | Groq LLM translates SHAP drivers into a concise brief for a retention agent |
| SMOTE distorting probabilities | Leak-free OOF threshold tuning on the real class distribution — calibrated out of the box |
| 57+ noisy raw columns | SHAP pruning ablation cut 71 encoded features $\rightarrow$ **30 features** (28 raw API inputs) with zero AUC loss |
| No "what to do about it" | **What-If ROI Simulator** — tests a retention intervention *before* offering it |
| Single-customer only | Vectorized `/predict/batch` scores 100 customers in **53.5 ms** locally (**1.03 s** live on Render) with an executive summary |
| Silent failure if LLM is down | Graceful fallback — core ML + SHAP predictions still return if Groq is unavailable |

---

## Dataset

**Cell2Cell Telecom Churn** — **51,047 customers** (`40,837` train / `10,210` untouched test), **28.8% churn rate**, and 57 raw behavioral, billing, and equipment columns (usage minutes, month-over-month usage changes, dropped/blocked calls, overage minutes, equipment age, retention calls, credit tier, and household attributes).

After feature engineering and a 5-fold out-of-fold SHAP pruning ablation, the production pipeline retains **30 features** (**28 raw API inputs**), capturing **88.3% of cumulative SHAP importance** while cutting encoded dimensionality by **58%** and eliminating high-cardinality noise like `ServiceArea`.

---

## Architecture

```
Raw CSV (Cell2Cell — 51,047 × 57)
      │
      ▼
src/preprocess.py ──► Cleaning (CreditRating regex, disguised 0/Unknown nulls, MaritalStatus_missing)
      │                + FeatureEngineer (4 behavioral ratios: equipment_age_ratio, overage_ratio,
      │                  dropped_blocked_rate, active_sub_ratio)
      │                + ColumnTransformer (SimpleImputer + StandardScaler, remainder="drop")
      ▼
      30 synced features ──► models/preprocessor.pkl
      │
      ▼
src/train.py ──► Regularized XGBoost (unweighted)
      │           + Leak-free 5-fold OOF Precision-Recall threshold tuning (0.2487)
      │           + Calibrated 3-tier risk boundaries (0.25 / 0.45)
      ▼
      models/churn_model.pkl + models/model_metadata.json
      │
      ▼
src/predict.py ──► @lru_cache startup caching (preprocessor, model, SHAP TreeExplainer, metadata)
      │             + Vectorized batch matrix inference + $ expected revenue-at-risk framing
      ▼
api/main.py (FastAPI) ──► Lifespan warmup, 4 endpoints, Pydantic v2 validation, optional Groq LLM
      │
      ▼
Render (deployed, public HTTPS) + Offline pytest suite (12 end-to-end tests)
```

---

## Model Selection, Pruning & Calibration

### 1. Fair 3-Model Comparison & Selection
Three unweighted models were compared on the real 28.8% churn distribution with leak-free 5-fold OOF threshold tuning:
* **Logistic Regression:** Collapsed to the majority baseline at `0.50` (`0.615` ROC-AUC, `0.380` PR-AUC; `0.1986` Brier at OOF $t=0.231$).
* **LightGBM (Tuned):** `0.679` ROC-AUC, `0.460` PR-AUC, `0.1878` Brier (`num_leaves=100`, `max_depth=-1`).
* **XGBoost (Tuned — Selected):** Statistically tied with LightGBM while achieving the same accuracy with shallower, cleaner trees (`max_depth=4`), making it better suited for low-latency FastAPI + `TreeExplainer` serving.

### 2. Feature Pruning Ablation (`71` $\rightarrow$ `30` Features)
Running 5-fold OOF CV across `71, 40, 30, 25, 20, 15, 10` SHAP-ranked features peaked at **$k = 30$** (`0.6841` OOF ROC-AUC vs. `0.6838` full; `0.1869` OOF Brier vs. `0.1870` full), with noticeable degradation below $k = 25$. Four of five engineered ratios (`equipment_age_ratio`, `overage_ratio`, `dropped_blocked_rate`, `active_sub_ratio`) and `MaritalStatus_missing` landed in the Top 24.

### 3. Final Production Metrics (Untouched `X_test`, 10,210 Rows)

| Metric | Value | Business Meaning |
|---|---|---|
| **ROC-AUC** | **0.6801** | Consistent ranking separation on noisy real-world behavioral telecom data |
| **PR-AUC** | **0.4601** *(vs. 0.288 random)* | Strong minority-class lift over the 28.8% base churn rate |
| **Brier Score** | **0.1876** *(vs. 0.2051 dummy)* | Well-calibrated probabilities without extra calibration wrappers |
| **Recall @ OOF threshold** | **76.7%** *(up from 13.2% @ 0.50)* | Catches **2,256 of 2,942** churners (vs. 387 at default `0.50`) |
| **Precision @ OOF threshold** | **37.1%** | Broad automated-outreach net; top-decile targeting reaches **56.1% precision** (**1.95× lift**) |
| **F1 Score** | **50.0%** | Balanced operating point at OOF-tuned threshold **`0.2487`** |

**Retention Targeting Lift (`X_test`):**
* **Top 10% riskiest customers:** `56.1%` precision (**1.95× lift**), capturing `19.5%` of all churners.
* **Top 20% riskiest customers:** Captures `34.2%` of all churners (**1.71× lift**).

**Probability Calibration Across Risk Tiers (`X_test`):**
* **LOW (`< 25%`):** `16.9%` predicted vs. `16.4%` actual churn
* **MEDIUM (`25% – 45%`):** `33.4%` predicted vs. `33.3%` actual churn
* **HIGH (`>= 45%`):** `53.9%` predicted vs. `55.5%` actual churn

**Hyperparameters (`XGBClassifier`):**
```python
n_estimators = 400
max_depth = 4
learning_rate = 0.05
subsample = 0.9
colsample_bytree = 0.8
min_child_weight = 3
```

---

## Benchmark Evaluation & Latency Optimization

To validate production readiness beyond offline accuracy, the FastAPI service was benchmarked end-to-end with `explain=false` (preprocessing + 30-feature XGBoost + exact `TreeExplainer` SHAP, warm server) on both localhost and the live Render Free Tier deployment.

### Key Serving Optimizations
* **In-Memory Caching + Startup Warmup:** `@lru_cache(maxsize=1)` inside `load_artifacts()` pre-loads `preprocessor.pkl`, `churn_model.pkl`, `model_metadata.json`, and initializes `shap.TreeExplainer(model)` once during FastAPI's `lifespan` startup hook.
* **Vectorized Matrix Inference:** `run_batch_prediction()` runs a single batched `DataFrame` $\rightarrow$ `ColumnTransformer` $\rightarrow$ `predict_proba` $\rightarrow$ `TreeExplainer.shap_values` pass; single predictions reuse the same path as a 1-row batch.
* **Non-Blocking Sync Routes & Decoupled LLM:** Prediction routes run as synchronous `def` endpoints (offloaded to FastAPI's threadpool) with optional `explain: bool = True` on `/predict` and `include_explanations: bool = False` by default on `/predict/batch`.

### Verified Latency Results (30-Feature Cell2Cell Model, Warm Server)

| Workload (`explain=false`) | Localhost (Median / p95) | Render Live HTTPS (Median / p95) | Render Amortized / Customer |
|---|---|---|---|
| **Single `POST /predict`** | **29.0 ms / 40.2 ms** | **397.3 ms / 435.2 ms** *(incl. cross-region RTT)* | 397.3 ms |
| **Batch `POST /predict/batch` (100 profiles)** | **53.5 ms / 63.3 ms** | **1,032.9 ms / 1,284.6 ms** | **10.3 ms** (**38.5× faster** than sequential) |

---

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Liveness check + Groq availability status |
| `/predict` | `POST` | Single customer — probability, calibrated risk tier, top 3 SHAP drivers, `$` revenue at risk, recommended action, and optional Groq explanation (`?explain=true/false`) |
| `/predict/whatif` | `POST` | ROI simulator — validates proposed feature changes, runs before/after scoring in one batch, and quantifies churn reduction + protected annual revenue |
| `/predict/batch` | `POST` | Vectorized bulk scoring for 1–100 customers with an executive summary (tier counts, average churn probability, annual revenue at risk, and top aggregate drivers) |

### `POST /predict` — Sample Response (High-Risk Cell2Cell Profile)
```json
{
  "churn_probability": 0.7782,
  "risk_level": "HIGH",
  "top_factors": [
    {
      "feature_names": "PercChangeMinutes",
      "impact": "+0.5913",
      "direction": "increases churn risk"
    },
    {
      "feature_names": "MonthlyMinutes",
      "impact": "+0.5759",
      "direction": "increases churn risk"
    },
    {
      "feature_names": "RetentionCalls",
      "impact": "+0.5040",
      "direction": "increases churn risk"
    }
  ],
  "business_impact": "Expected revenue at risk: $397/year ($42/month × 12 × 78% churn probability)",
  "recommended_action": "Immediate retention outreach — offer handset upgrade or loyalty credit within 48 hours",
  "explanation": "This customer is at HIGH risk of churning after a sharp drop in monthly call minutes and multiple calls to the retention team, alongside an aging handset. Prioritize proactive outreach with a handset upgrade or loyalty credit."
}
```

### `POST /predict/whatif` — The Core Differentiator

Instead of stopping at a risk score, `/predict/whatif` answers: **"If we offer this customer a handset upgrade (`CurrentEquipmentDays: 30`) and resolve their usage drop (`PercChangeMinutes: 50.0`), how much does churn risk fall and how much annual revenue do we protect?"**

The endpoint validates every key in `proposed_change` against the `CustomerInput` Pydantic schema (rejecting unknown or out-of-range fields with `422`), scores the baseline and proposed states in a single batched pass, and returns the exact probability delta and projected revenue protected per customer and at scale (100 similar customers).

---

## Engineering Challenges & How They Were Solved

1. **Removing SMOTE for Calibrated Probabilities:** Because Cell2Cell has a 28.8% churn rate, SMOTE distorted predicted probabilities and broke expected-revenue-at-risk math. Removing SMOTE and tuning the decision threshold via leak-free 5-fold OOF `cross_val_predict` kept probabilities calibrated (`0.1876` Brier) while lifting recall from `13.2%` to `76.7%`.
2. **Syncing Training & Serving After Feature Pruning (`71` $\rightarrow$ `30`):** Rather than keeping a bloated 71-column preprocessor and slicing indices at inference, the 30-feature cut was baked directly into `src/preprocess.py`. Only the 28 required raw fields enter the API, and `pytest` asserts exact feature parity across `preprocessor.pkl`, `churn_model.pkl`, `model_metadata.json`, and `CustomerInput`.
3. **`__main__.FeatureEngineer` Pickle Trap:** Running `src/preprocess.py` directly pickled the custom `FeatureEngineer` transformer under `__main__`, causing `AttributeError` when loaded by `src.predict` or `uvicorn`. Fixed by ensuring `FeatureEngineer` is serialized under its real module path (`src.*`) and guarded by an automated unit test.
4. **Render Deployment & `scikit-learn` Artifact Compatibility:** Unpinned `requirements.txt` installed `scikit-learn 1.10.0` on Render while `preprocessor.pkl` was serialized with `1.5.0`, breaking `ColumnTransformer` unpickling (`_RemainderColsList`). Pinning exact runtime ML versions and upgrading `pip` in the Render build command resolved both Rust/`maturin` wheel fallbacks and artifact version drift.

---

## Tech Stack

Python 3.12 · FastAPI · Pydantic v2 · XGBoost · scikit-learn · SHAP · Groq API · pytest · Render

---

## Known Limitations

* Render's free tier spins down after ~15 minutes of inactivity; the first cold request takes ~30–50 seconds before returning to warm latency (~397 ms over public HTTPS).
* Features are specific to telecom behavioral data (minutes of use, dropped/blocked calls, handset age, retention calls) and would require domain-specific feature engineering for other subscription verticals.
* At the F1-optimal threshold (`0.2487`), precision is `37.1%` — appropriate for low-cost automated outreach, while high-touch retention discounts should target the calibrated `HIGH` tier (`>= 45%`) or Top 10–20% lift buckets ranked by expected revenue at risk.

---

## Run Locally & Test

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Re-run preprocessing & training on Cell2Cell data
python -m src.preprocess
python -m src.train

# 3. Run the offline end-to-end test suite (12 tests)
python -m pytest -v

# 4. Start the FastAPI server
uvicorn api.main:app --reload
```

Interactive Swagger docs: `http://localhost:8000/docs`

## Live Demo

* **API:** [https://customer-churn-predictor-hju5.onrender.com/docs](https://customer-churn-predictor-hju5.onrender.com)
* **GitHub:** [https://github.com/OmsinghThakur09/Customer-churn-predictor-api](https://github.com/OmsinghThakur09/Customer-churn-predictor-api)