# Credit Card Default Risk Prediction

An end-to-end machine learning project that estimates the probability of a customer defaulting on their next monthly credit card payment using the UCI Credit Card Default dataset (`30,000` records, `23` predictors, `22.12%` default rate).

---

## 1. Business Problem & Framing

### The Business Problem
A financial institution wants to identify customers who are likely to default on their next credit card payment so it can intervene proactively and reduce financial losses.

### Target Users
- **Risk & Credit Decision Makers:** To adjust credit limits, set risk policies, and manage portfolio exposure.
- **Customer Service & Collections Teams:** To prioritize proactive outreach, payment reminders, and repayment plan offers for high-risk accounts.
- **Card Issuance & Underwriting Departments:** To inform credit approval and limit-setting decisions.

### Decisions & Interventions Supported
- Triggering automated or personalized payment reminders before the statement due date.
- Offering flexible repayment plans or temporary hardship assistance to at-risk cardholders.
- Freezing or reducing credit limits to prevent further balance accumulation on high-risk accounts.
- Prioritizing accounts for manual credit risk review.

### Information Available at Prediction Time
Predictions rely strictly on `23` historical and demographic features collected prior to the target billing cycle (excluding post-outcome data to prevent leakage):
- **Account & Demographics:** Credit limit balance (`LIMIT_BAL`), gender (`SEX`), education (`EDUCATION`), marital status (`MARRIAGE`), and age (`AGE`).
- **6-Month Repayment Status (`PAY_0`–`PAY_6`):** Monthly payment status from April to September (`-2`: no consumption, `-1`: paid in full, `0`: revolving credit, `1+`: months delayed).
- **6-Month Bill Statements (`BILL_AMT1`–`BILL_AMT6`):** Monthly statement balances across the prior six months.
- **6-Month Payment Amounts (`PAY_AMT1`–`PAY_AMT6`):** Actual amounts paid toward previous statements across the prior six months.

### Definition of Default
- **`1` (Default):** The customer fails to make the required minimum payment on their next monthly statement.
- **`0` (No Default):** The customer makes at least the required minimum payment on time (paying in full or revolving the remaining balance).

### Cost of Prediction Errors
- **False Negative (Missed Default):** Predicting `0` when a customer defaults (`1`) results in no preventive intervention and direct financial loss from unpaid debt and collection costs (typically the costlier error).
- **False Positive (False Alarm):** Predicting `1` when a customer would pay on time (`0`) creates unnecessary review overhead and potential customer friction from restrictive credit actions.

### Intended Output, Assumptions & Evaluation Metrics
- **Output:** A probability score between `0` and `1` representing estimated default risk, paired with a configurable decision threshold.
- **Key Assumptions:** Model outputs represent probabilistic risk rather than certainty; historical repayment patterns remain representative at deployment; early alerts provide sufficient lead time to act before the due date.
- **Metrics:** **Precision**, **Recall**, and **PR-AUC** (supported by **F1-Score** and **ROC-AUC**) to evaluate minority-class detection without falling into the accuracy trap on imbalanced data.

---

## 2. Repository Structure

```text
├── 1-problem.md                         # Detailed problem framing notes (optional reference)
├── 2-credit_card_clients.csv            # UCI Credit Card Default dataset (30,000 rows)
├── 3-Credit_Default.ipynb               # Full EDA, preprocessing, cross-validation & evaluation notebook
├── 5-credit_default_pipeline.joblib     # Serialized scikit-learn preprocessing + Random Forest pipeline
└── README.md                            # Project overview, problem framing, results & usage guide
```

---

## 3. Methodology & Workflow

1. **Exploratory Data Analysis:** Verified zero missing values across all `24` columns and analyzed target class balance (`77.88%` non-default vs. `22.12%` default), feature skewness, and default rates across repayment statuses (`PAY_0`–`PAY_6`).
2. **Stratified Train-Test Split:** Performed an 80/20 stratified split (`24,000` train / `6,000` test), reducing minority-class sampling error from `-4.61%` (random split) to `-0.02%`.
3. **Leak-Free Preprocessing Pipeline:**
   - Consolidated undocumented categorical codes (`CategoryCleaner` grouping `EDUCATION` `{0, 5, 6} -> 4`).
   - One-hot encoded nominal features (`SEX`, `EDUCATION`, `MARRIAGE`) via `OneHotEncoder(handle_unknown='ignore')`.
   - Scaled ordinal payment statuses (`PAY_0`–`PAY_6`) with `RobustScaler` and transformed skewed monetary/age features (`LIMIT_BAL`, `AGE`, `BILL_AMT*`, `PAY_AMT*`) with Yeo-Johnson `PowerTransformer`.
4. **Model Benchmarking (Stratified 5-Fold CV):** Evaluated a majority-class `DummyClassifier` baseline against `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` using `class_weight='balanced'`.
5. **Threshold & Error Analysis:** Inspected out-of-fold confusion matrices and Precision-Recall curves to identify the F1-optimal probability threshold (`0.53`).

---

## 4. Key Findings & Results

### Exploratory & Modeling Insights
- **Behavioral Signals Outweigh Demographics:** Recent repayment status (`PAY_0`–`PAY_6`) and credit limit (`LIMIT_BAL`) are far stronger predictors of default than demographic features like age (`AGE`). Default rates remain low for customers who pay in full or revolve credit (`PAY_0` in `{-2, -1, 0}`), but jump sharply once payments are delayed by **2 or more months** (`PAY_0 >= 2`).
- **Stratified 5-Fold Cross-Validation Comparison:**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dummy Classifier (Majority-Class Baseline)** | 0.7788 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| **Logistic Regression (Default)** | 0.8057 | 0.6721 | 0.2373 | 0.3505 | 0.7473 |
| **Logistic Regression (Balanced)** | 0.7238 | 0.4189 | 0.6419 | 0.5070 | 0.7495 |
| **Random Forest (Balanced — Selected Model)** | **0.7789** | **0.5003** | **0.5943** | **0.5432** | **0.7780** |
| **Histogram Gradient Boosting (Balanced)** | 0.7603 | 0.4686 | 0.6237 | 0.5351 | 0.7781 |

- **Precision-Recall Performance:** Out-of-fold evaluation of the Balanced Random Forest (`1,000` trees, `max_depth=10`) achieved a **PR-AUC (Average Precision) of `0.55`** (`> 2.4x` the `0.221` dummy baseline). At the default `0.50` threshold, it caught `3,155` of `5,309` defaulters (`59.4%` recall) with `3,151` false positives, while tuning the cutoff to **`0.53`** increases peak **F1-Score to `0.546`**.

---

## 5. Quickstart & Inference Usage

### Installation
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib ucimlrepo
```

### Running Inference With the Saved Pipeline
```python
import joblib
import pandas as pd

artifact = joblib.load("5-credit_default_pipeline.joblib")
model = artifact["model"]
expected_cols = artifact["expected_columns"]
threshold = artifact.get("threshold", 0.53)

# Example customer record (23 predictor features)
sample_df = pd.DataFrame([customer_record])[expected_cols]
default_prob = float(model.predict_proba(sample_df)[0, 1])

print({
    "default_probability": round(default_prob, 4),
    "predicted_default": int(default_prob >= threshold),
    "threshold_used": threshold
})
```

---

## 6. Limitations & Future Improvements

- **Domain Feature Engineering:** Engineer behavioral ratios—such as credit utilization (`BILL_AMT1 / LIMIT_BAL`), payment-to-bill ratios (`PAY_AMT1 / BILL_AMT2`), and total months delayed—to strengthen repayment trend signals.
- **Cost-Based Threshold Calibration:** Calibrate the probability threshold to the institution's specific cost ratio between missed defaults (false negatives) and customer outreach overhead (false positives).
- **API Deployment & Drift Monitoring:** Serve the serialized pipeline behind a lightweight REST API (e.g., FastAPI) and track incoming repayment statuses and statement distributions for data drift over time.
